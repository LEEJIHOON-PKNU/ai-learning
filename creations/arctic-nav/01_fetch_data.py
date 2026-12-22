"""01_fetch_data.py - Acquire NOAA OISST v2.1 High-Res (0.25 deg) Arctic & Busan data.

Hybrid THREDDS strategy engineered for speed and stability against NOAA's public
THREDDS server (avoiding NCSS JVM heap pressure):
  1. lsmask.oisst.nc       -> Static HTTP FileServer (4.1 MB)
  2. icec_ml_YYYY.nc       -> Static HTTP FileServer (~65 MB/yr, 4 workers)
                              streamed & immediately sliced locally to Arctic ML grid
                              (lat 58.125..81.875N, lon 12.125..195.875E), temp deleted.
  3. sst_busan_YYYY.nc     -> NCSS tiny box (lat 34.0..37.0N, lon 128.0..131.0E, ~110 KB/yr)
                              for Busan Strait vs Arctic SST comparative warming analysis.
  4. sst_ml_YYYY.nc        -> NCSS half-year chunks (H1 Jan-Jun, H2 Jul-Dec, ~13 MB/chunk,
                              2 workers polite to THREDDS JVM), stitched locally to exact
                              ML grid, with automatic static HTTP FileServer fallback.

Usage:
    python 01_fetch_data.py [--start-year 2001] [--end-year 2026]
"""

from __future__ import annotations

import argparse
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Tuple

import netCDF4
import numpy as np
import requests

import config

BUSAN_FETCH_LAT_MIN = 34.0
BUSAN_FETCH_LAT_MAX = 37.0
BUSAN_FETCH_LON_MIN = 128.0
BUSAN_FETCH_LON_MAX = 131.0


def _write_subset_nc(
    out_path: Path,
    var_name: str,
    t_vals: np.ndarray,
    t_units: str,
    lat: np.ndarray,
    lon: np.ndarray,
    data: np.ndarray,
    attrs: dict,
) -> None:
    """Write a compact compressed NetCDF4 subset file."""
    with netCDF4.Dataset(out_path, "w", format="NETCDF4") as dst:
        dst.createDimension("time", len(t_vals))
        dst.createDimension("lat", len(lat))
        dst.createDimension("lon", len(lon))

        dt = dst.createVariable("time", "f8", ("time",))
        dt.units = t_units
        dt[:] = t_vals

        dla = dst.createVariable("lat", "f4", ("lat",))
        dla.units = "degrees_north"
        dla[:] = lat.astype(np.float32)

        dlo = dst.createVariable("lon", "f4", ("lon",))
        dlo.units = "degrees_east"
        dlo[:] = lon.astype(np.float32)

        dv = dst.createVariable(
            var_name,
            "f4",
            ("time", "lat", "lon"),
            zlib=True,
            complevel=4,
            fill_value=np.float32(np.nan),
        )
        for k, v in attrs.items():
            try:
                setattr(dv, k, v)
            except Exception:
                pass
        dv[:] = data.astype(np.float32)


def validate_nc_file(
    path: Path,
    var_name: str,
    year: int,
    lat_min: float,
    lat_max: float,
    lon_min: float,
    lon_max: float,
    expected_h: int,
    expected_w: int,
    min_bytes: int = 20_000,
) -> Tuple[bool, str]:
    """Verify a downloaded subset NetCDF4 file is complete, aligned, and non-trivial."""
    if not path.exists() or path.stat().st_size < min_bytes:
        return False, "missing or too small"
    try:
        with netCDF4.Dataset(path, "r") as ds:
            for req in ("time", "lat", "lon", var_name):
                if req not in ds.variables:
                    return False, f"missing variable {req}"
            lat = np.asarray(ds.variables["lat"][:], dtype=np.float32)
            lon = np.asarray(ds.variables["lon"][:], dtype=np.float32)
            t = np.asarray(ds.variables["time"][:], dtype=np.float64)

            lat_sel = (lat >= lat_min) & (lat <= lat_max)
            lon_sel = (lon >= lon_min) & (lon <= lon_max)
            if int(lat_sel.sum()) != expected_h:
                return False, f"lat count {int(lat_sel.sum())} != {expected_h}"
            if int(lon_sel.sum()) != expected_w:
                return False, f"lon count {int(lon_sel.sum())} != {expected_w}"

            min_days = 300 if year == config.END_YEAR else 365
            if len(t) < min_days:
                return False, f"days {len(t)} < {min_days}"

            s0 = np.ma.filled(ds.variables[var_name][0, lat_sel, lon_sel], np.nan).astype(np.float32)
            sm = np.ma.filled(ds.variables[var_name][len(t) // 2, lat_sel, lon_sel], np.nan).astype(np.float32)
            v0 = s0[np.isfinite(s0) & (np.abs(s0) < 1e10)]
            vm = sm[np.isfinite(sm) & (np.abs(sm) < 1e10)]
            min_valid = 20 if expected_h * expected_w < 500 else 1000
            if v0.size < min_valid or vm.size < min_valid:
                return False, f"too few valid ({v0.size}, {vm.size})"
            if float(np.std(v0)) <= 0.0:
                return False, "zero variance"
            return True, f"ok ({len(t)}d, {path.stat().st_size / 1e6:.2f} MB)"
    except Exception as exc:
        return False, f"read error: {exc}"


def fetch_lsmask(force: bool = False) -> Path:
    """Download NOAA OISST 0.25 deg land-sea mask if missing or invalid."""
    config.RAW_DIR.mkdir(parents=True, exist_ok=True)
    target = config.LSMASK_PATH
    if not force and target.exists() and target.stat().st_size > 1_000_000:
        try:
            with netCDF4.Dataset(target, "r") as ds:
                if "lsmask" in ds.variables and ds.variables["lsmask"].shape[-2:] == (720, 1440):
                    print(f"[CACHE] {target.name} valid ({target.stat().st_size / 1e6:.2f} MB)", flush=True)
                    return target
        except Exception:
            pass

    url = config.FILESERVER_BASE_URL + "lsmask.oisst.nc"
    tmp = target.with_suffix(".nc.tmp")
    for attempt in range(1, 5):
        try:
            t0 = time.time()
            resp = requests.get(url, timeout=90)
            resp.raise_for_status()
            tmp.write_bytes(resp.content)
            with netCDF4.Dataset(tmp, "r") as ds:
                assert ds.variables["lsmask"].shape[-2:] == (720, 1440)
            tmp.replace(target)
            print(f"[FETCH] {target.name} ({target.stat().st_size / 1e6:.2f} MB) in {time.time()-t0:.1f}s", flush=True)
            return target
        except Exception as exc:
            print(f"[WARN] lsmask attempt {attempt} failed: {exc}", flush=True)
            time.sleep(2.0 * attempt)
    raise RuntimeError("Failed to download lsmask.oisst.nc")


def _stream_download(url: str, dst: Path, timeout: Tuple[int, int] = (30, 300)) -> None:
    """Stream an HTTP response cleanly to dst."""
    with requests.get(url, stream=True, timeout=timeout) as resp:
        resp.raise_for_status()
        with dst.open("wb") as fh:
            for chunk in resp.iter_content(chunk_size=1024 * 512):
                if chunk:
                    fh.write(chunk)


def _fetch_from_fileserver_and_slice(
    var_name: str, year: int, also_slice_busan: bool = False
) -> Tuple[Path, Path | None]:
    """Download global yearly file from static FileServer, slice locally, delete global temp."""
    fname = f"{var_name}.day.mean.{year}.nc"
    url = config.FILESERVER_BASE_URL + fname
    global_tmp = config.RAW_DIR / f".global_{var_name}_{year}.nc.tmp"
    ml_target = config.RAW_DIR / f"{var_name}_ml_{year}.nc"
    ml_tmp = config.RAW_DIR / f".{var_name}_ml_{year}.nc.tmp"
    busan_target = config.RAW_DIR / f"sst_busan_{year}.nc" if also_slice_busan else None
    busan_tmp = config.RAW_DIR / f".sst_busan_{year}.nc.tmp" if also_slice_busan else None

    try:
        _stream_download(url, global_tmp, timeout=(30, 360))
        with netCDF4.Dataset(global_tmp, "r") as src:
            lat_all = np.asarray(src.variables["lat"][:], dtype=np.float32)
            lon_all = np.asarray(src.variables["lon"][:], dtype=np.float32)
            t_var = src.variables["time"]
            t_vals = np.asarray(t_var[:], dtype=np.float64)
            t_units = str(t_var.units)
            v = src.variables[var_name]
            attrs = {
                a: getattr(v, a)
                for a in ("long_name", "units", "valid_range", "dataset")
                if hasattr(v, a)
            }

            # Slice Arctic ML grid
            li = np.where((lat_all >= config.ML_LAT_MIN) & (lat_all <= config.ML_LAT_MAX))[0]
            lj = np.where((lon_all >= config.ML_LON_MIN) & (lon_all <= config.ML_LON_MAX))[0]
            arr_ml = np.ma.filled(
                v[:, li[0] : li[-1] + 1, lj[0] : lj[-1] + 1], np.nan
            ).astype(np.float32)
            _write_subset_nc(ml_tmp, var_name, t_vals, t_units, lat_all[li], lon_all[lj], arr_ml, attrs)

            # Optionally slice Busan Strait box from the same file
            if also_slice_busan and busan_tmp is not None:
                bi = np.where((lat_all >= BUSAN_FETCH_LAT_MIN) & (lat_all <= BUSAN_FETCH_LAT_MAX))[0]
                bj = np.where((lon_all >= BUSAN_FETCH_LON_MIN) & (lon_all <= BUSAN_FETCH_LON_MAX))[0]
                arr_b = np.ma.filled(
                    v[:, bi[0] : bi[-1] + 1, bj[0] : bj[-1] + 1], np.nan
                ).astype(np.float32)
                _write_subset_nc(busan_tmp, var_name, t_vals, t_units, lat_all[bi], lon_all[bj], arr_b, attrs)

        ok, msg = validate_nc_file(
            ml_tmp,
            var_name,
            year,
            config.ML_LAT_MIN,
            config.ML_LAT_MAX,
            config.ML_LON_MIN,
            config.ML_LON_MAX,
            config.ML_H,
            config.ML_W,
        )
        if not ok:
            raise ValueError(f"FileServer slice invalid: {msg}")
        ml_tmp.replace(ml_target)

        if also_slice_busan and busan_tmp is not None and busan_target is not None:
            ok_b, msg_b = validate_nc_file(
                busan_tmp,
                "sst",
                year,
                BUSAN_FETCH_LAT_MIN,
                BUSAN_FETCH_LAT_MAX,
                BUSAN_FETCH_LON_MIN,
                BUSAN_FETCH_LON_MAX,
                12,
                12,
                min_bytes=10_000,
            )
            if ok_b:
                busan_tmp.replace(busan_target)
            elif busan_tmp.exists():
                busan_tmp.unlink()

        return ml_target, busan_target
    finally:
        for p in (global_tmp, ml_tmp):
            if p.exists():
                try:
                    p.unlink()
                except OSError:
                    pass


def fetch_icec_year(year: int, force: bool = False) -> Tuple[str, int, str, float]:
    """Fetch icec_ml_{year}.nc via static FileServer (fast, zero THREDDS JVM OOM)."""
    target = config.RAW_DIR / f"icec_ml_{year}.nc"
    if not force:
        ok, msg = validate_nc_file(
            target, "icec", year,
            config.ML_LAT_MIN, config.ML_LAT_MAX,
            config.ML_LON_MIN, config.ML_LON_MAX,
            config.ML_H, config.ML_W,
        )
        if ok:
            return "icec_ml", year, f"CACHE {msg}", 0.0

    t0 = time.time()
    last_err = ""
    for attempt in range(1, 5):
        try:
            _fetch_from_fileserver_and_slice("icec", year, also_slice_busan=False)
            ok, msg = validate_nc_file(
                target, "icec", year,
                config.ML_LAT_MIN, config.ML_LAT_MAX,
                config.ML_LON_MIN, config.ML_LON_MAX,
                config.ML_H, config.ML_W,
            )
            assert ok, msg
            return "icec_ml", year, f"FileServer {msg}", time.time() - t0
        except Exception as exc:
            last_err = str(exc)
            print(f"[RETRY] icec {year} attempt {attempt} failed: {last_err}", flush=True)
            time.sleep(3.0 * attempt)
    raise RuntimeError(f"Failed icec {year}: {last_err}")


def fetch_sst_busan_year(year: int, force: bool = False) -> Tuple[str, int, str, float]:
    """Fetch tiny Busan Strait SST subset (lat 34..37N, lon 128..131E) via NCSS."""
    target = config.RAW_DIR / f"sst_busan_{year}.nc"
    if not force:
        ok, msg = validate_nc_file(
            target, "sst", year,
            BUSAN_FETCH_LAT_MIN, BUSAN_FETCH_LAT_MAX,
            BUSAN_FETCH_LON_MIN, BUSAN_FETCH_LON_MAX,
            12, 12, min_bytes=10_000,
        )
        if ok:
            return "sst_busan", year, f"CACHE {msg}", 0.0

    t0 = time.time()
    tmp = config.RAW_DIR / f".sst_busan_{year}.nc.tmp"
    fname = f"sst.day.mean.{year}.nc"
    url = (
        f"{config.NCSS_BASE_URL}{fname}?var=sst"
        f"&north=37.0&south=34.0&west=128.0&east=131.0"
        f"&time=all&horizStride=1&accept=netcdf4"
    )
    last_err = ""
    for attempt in range(1, 5):
        try:
            if tmp.exists():
                tmp.unlink()
            _stream_download(url, tmp, timeout=(30, 120))
            with netCDF4.Dataset(tmp, "r") as src:
                lat = np.asarray(src.variables["lat"][:], dtype=np.float32)
                lon = np.asarray(src.variables["lon"][:], dtype=np.float32)
                li = np.where((lat >= BUSAN_FETCH_LAT_MIN) & (lat <= BUSAN_FETCH_LAT_MAX))[0]
                lj = np.where((lon >= BUSAN_FETCH_LON_MIN) & (lon <= BUSAN_FETCH_LON_MAX))[0]
                t_var = src.variables["time"]
                t_vals = np.asarray(t_var[:], dtype=np.float64)
                t_units = str(t_var.units)
                arr = np.ma.filled(
                    src.variables["sst"][:, li[0] : li[-1] + 1, lj[0] : lj[-1] + 1], np.nan
                ).astype(np.float32)
                attrs = {"long_name": "Daily Sea Surface Temperature", "units": "degC"}
            clean_tmp = config.RAW_DIR / f".sst_busan_{year}.clean.tmp"
            _write_subset_nc(clean_tmp, "sst", t_vals, t_units, lat[li], lon[lj], arr, attrs)
            tmp.unlink()
            ok, msg = validate_nc_file(
                clean_tmp, "sst", year,
                BUSAN_FETCH_LAT_MIN, BUSAN_FETCH_LAT_MAX,
                BUSAN_FETCH_LON_MIN, BUSAN_FETCH_LON_MAX,
                12, 12, min_bytes=10_000,
            )
            if not ok:
                clean_tmp.unlink()
                raise ValueError(msg)
            clean_tmp.replace(target)
            return "sst_busan", year, f"NCSS {msg}", time.time() - t0
        except Exception as exc:
            last_err = str(exc)
            if tmp.exists():
                tmp.unlink()
            print(f"[RETRY] sst_busan {year} attempt {attempt} failed: {last_err}", flush=True)
            time.sleep(3.0 * attempt)
    raise RuntimeError(f"Failed sst_busan {year}: {last_err}")


def _fetch_sst_ml_via_ncss_halves(year: int, target: Path) -> None:
    """Download Arctic ML SST in two half-year NCSS chunks (low THREDDS heap) & stitch."""
    fname = f"sst.day.mean.{year}.nc"
    chunks = [
        (f"{year}-01-01T00:00:00Z", f"{year}-06-30T23:59:59Z", config.RAW_DIR / f".sst_h1_{year}.nc.tmp"),
        (f"{year}-07-01T00:00:00Z", f"{year}-12-31T23:59:59Z", config.RAW_DIR / f".sst_h2_{year}.nc.tmp"),
    ]
    merged_tmp = config.RAW_DIR / f".sst_ml_{year}.merged.tmp"
    try:
        t_parts, data_parts = [], []
        lat_ref = lon_ref = None
        t_units_ref = None
        for ts, te, ptmp in chunks:
            url = (
                f"{config.NCSS_BASE_URL}{fname}?var=sst"
                f"&north=81.9&south=58.1&west=12.1&east=195.9"
                f"&time_start={ts}&time_end={te}&horizStride=1&accept=netcdf4"
            )
            _stream_download(url, ptmp, timeout=(30, 180))
            with netCDF4.Dataset(ptmp, "r") as ds:
                lat = np.asarray(ds.variables["lat"][:], dtype=np.float32)
                lon = np.asarray(ds.variables["lon"][:], dtype=np.float32)
                li = np.where((lat >= config.ML_LAT_MIN) & (lat <= config.ML_LAT_MAX))[0]
                lj = np.where((lon >= config.ML_LON_MIN) & (lon <= config.ML_LON_MAX))[0]
                assert len(li) == config.ML_H and len(lj) == config.ML_W
                if lat_ref is None:
                    lat_ref, lon_ref = lat[li], lon[lj]
                    t_units_ref = str(ds.variables["time"].units)
                t_parts.append(np.asarray(ds.variables["time"][:], dtype=np.float64))
                arr = np.ma.filled(
                    ds.variables["sst"][:, li[0] : li[-1] + 1, lj[0] : lj[-1] + 1], np.nan
                ).astype(np.float32)
                data_parts.append(arr)

        t_all = np.concatenate(t_parts)
        d_all = np.concatenate(data_parts, axis=0)
        # Deduplicate any overlapping boundary timestamp just in case
        _, uniq_idx = np.unique(t_all, return_index=True)
        t_all = t_all[uniq_idx]
        d_all = d_all[uniq_idx]

        _write_subset_nc(
            merged_tmp,
            "sst",
            t_all,
            t_units_ref or "days since 1800-01-01 00:00:00",
            lat_ref,
            lon_ref,
            d_all,
            {"long_name": "Daily Sea Surface Temperature", "units": "degC"},
        )
        ok, msg = validate_nc_file(
            merged_tmp, "sst", year,
            config.ML_LAT_MIN, config.ML_LAT_MAX,
            config.ML_LON_MIN, config.ML_LON_MAX,
            config.ML_H, config.ML_W,
        )
        if not ok:
            raise ValueError(f"NCSS half-year merge invalid: {msg}")
        merged_tmp.replace(target)
    finally:
        for _, _, ptmp in chunks:
            if ptmp.exists():
                try:
                    ptmp.unlink()
                except OSError:
                    pass
        if merged_tmp.exists():
            try:
                merged_tmp.unlink()
            except OSError:
                pass


def fetch_sst_ml_year(year: int, force: bool = False) -> Tuple[str, int, str, float]:
    """Fetch sst_ml_{year}.nc via NCSS half-year chunks, falling back to static FileServer."""
    target = config.RAW_DIR / f"sst_ml_{year}.nc"
    if not force:
        ok, msg = validate_nc_file(
            target, "sst", year,
            config.ML_LAT_MIN, config.ML_LAT_MAX,
            config.ML_LON_MIN, config.ML_LON_MAX,
            config.ML_H, config.ML_W,
        )
        if ok:
            return "sst_ml", year, f"CACHE {msg}", 0.0

    t0 = time.time()
    last_err = ""
    for attempt in range(1, 5):
        try:
            if attempt <= 2:
                _fetch_sst_ml_via_ncss_halves(year, target)
                method = "NCSS-2H"
            else:
                _fetch_from_fileserver_and_slice("sst", year, also_slice_busan=True)
                method = "FileServer"
            ok, msg = validate_nc_file(
                target, "sst", year,
                config.ML_LAT_MIN, config.ML_LAT_MAX,
                config.ML_LON_MIN, config.ML_LON_MAX,
                config.ML_H, config.ML_W,
            )
            assert ok, msg
            return "sst_ml", year, f"{method} {msg}", time.time() - t0
        except Exception as exc:
            last_err = str(exc)
            print(f"[RETRY] sst_ml {year} attempt {attempt} failed: {last_err}", flush=True)
            time.sleep(3.0 * attempt)
    raise RuntimeError(f"Failed sst_ml {year}: {last_err}")


def main() -> int:
    parser = argparse.ArgumentParser(description="Fetch NOAA OISST v2.1 Arctic + Busan daily data.")
    parser.add_argument("--start-year", type=int, default=config.START_YEAR)
    parser.add_argument("--end-year", type=int, default=config.END_YEAR)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    config.RAW_DIR.mkdir(parents=True, exist_ok=True)
    years = list(range(args.start_year, args.end_year + 1))
    t_all = time.time()
    failures = []

    print(f"=== NOAA OISST v2.1 Fetch ({args.start_year}..{args.end_year}) ===", flush=True)
    fetch_lsmask(force=args.force)

    # Phase 1: icec via static FileServer (4 workers, zero THREDDS JVM OOM)
    print(f"\n--- Phase 1/3: Fetching icec ({len(years)} years via FileServer, 4 workers) ---", flush=True)
    with ThreadPoolExecutor(max_workers=4) as pool:
        futs = {pool.submit(fetch_icec_year, y, args.force): y for y in years}
        for i, fut in enumerate(as_completed(futs), 1):
            y = futs[fut]
            try:
                tag, yr, st, dt = fut.result()
                print(f"  [{i:02d}/{len(years)}] {tag:9s} {yr}: {st} ({dt:.1f}s)", flush=True)
            except Exception as exc:
                print(f"  [{i:02d}/{len(years)}] ERROR icec {y}: {exc}", flush=True)
                failures.append(("icec", y, str(exc)))

    # Phase 2: sst_ml via NCSS half-year chunks (2 workers polite to JVM) + FileServer fallback
    print(f"\n--- Phase 2/3: Fetching sst_ml ({len(years)} years via NCSS-2H / FileServer fallback, 2 workers) ---", flush=True)
    with ThreadPoolExecutor(max_workers=2) as pool:
        futs = {pool.submit(fetch_sst_ml_year, y, args.force): y for y in years}
        for i, fut in enumerate(as_completed(futs), 1):
            y = futs[fut]
            try:
                tag, yr, st, dt = fut.result()
                print(f"  [{i:02d}/{len(years)}] {tag:9s} {yr}: {st} ({dt:.1f}s)", flush=True)
            except Exception as exc:
                print(f"  [{i:02d}/{len(years)}] ERROR sst_ml {y}: {exc}", flush=True)
                failures.append(("sst_ml", y, str(exc)))

    # Phase 3: sst_busan (tiny box, ~110 KB/yr, 2 workers; skips years already extracted by FileServer)
    print(f"\n--- Phase 3/3: Fetching sst_busan ({len(years)} years via NCSS, 2 workers) ---", flush=True)
    with ThreadPoolExecutor(max_workers=2) as pool:
        futs = {pool.submit(fetch_sst_busan_year, y, args.force): y for y in years}
        for i, fut in enumerate(as_completed(futs), 1):
            y = futs[fut]
            try:
                tag, yr, st, dt = fut.result()
                print(f"  [{i:02d}/{len(years)}] {tag:9s} {yr}: {st} ({dt:.1f}s)", flush=True)
            except Exception as exc:
                print(f"  [{i:02d}/{len(years)}] ERROR sst_busan {y}: {exc}", flush=True)
                failures.append(("sst_busan", y, str(exc)))

    elapsed = time.time() - t_all
    total_mb = sum(p.stat().st_size for p in config.RAW_DIR.glob("*.nc")) / 1e6
    print(f"\nFetch finished in {elapsed:.1f}s | failures={len(failures)} | raw cache={total_mb:.1f} MB", flush=True)
    if failures:
        for f in failures:
            print("  FAILURE:", f, flush=True)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
