"""Stage 1: Extract WNP daily SST datacube (2023-2025) and IBTrACS v04r01 WP typhoons.

Usage:
    uv run --with h5py --with numpy --with pandas scripts/01_extract_data.py

Inputs (read-only):
    C:\\ocean-ai\\work\\data\\sst.day.mean.{2023,2024,2025}.nc
    data/raw/ibtracs.WP.list.v04r01.csv (downloaded automatically if missing)
    data/raw/ibtracs.last3years.list.v04r01.csv (checked only if WP lacks 2025 storms)

Outputs:
    data/processed/wnp_sst_2023_2025.npy
    data/processed/wnp_ocean_mask.npy
    data/processed/wnp_meta.json
    data/processed/wnp_typhoons_2023_2025.json
    data/processed/wnp_typhoons_summary.csv
"""

from __future__ import annotations

import json
import math
import re
import urllib.request
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

import h5py
import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_DIR = SCRIPT_DIR.parent
RAW_DIR = PROJECT_DIR / "data" / "raw"
PROCESSED_DIR = PROJECT_DIR / "data" / "processed"
OUTPUTS_DIR = PROJECT_DIR / "outputs"

OISST_DIR = Path(r"C:\ocean-ai\work\data")
YEARS = [2023, 2024, 2025]

# Western North Pacific domain (inclusive bounds)
LAT_MIN, LAT_MAX = 0.0, 50.0
LON_MIN, LON_MAX = 105.0, 175.0

# Reference points for Korea-impact and seasonal SST spot-checks
BUSAN_LAT, BUSAN_LON = 35.18, 129.07
JEJU_LAT, JEJU_LON = 33.50, 126.53
PHIL_SEA_LAT, PHIL_SEA_LON = 18.0, 135.0
KOREA_BOX = (30.0, 40.0, 122.0, 134.0)  # lat_min, lat_max, lon_min, lon_max
KOREA_DIST_KM = 400.0

IBTRACS_WP_URL = (
    "https://www.ncei.noaa.gov/data/"
    "international-best-track-archive-for-climate-stewardship-ibtracs/"
    "v04r01/access/csv/ibtracs.WP.list.v04r01.csv"
)
IBTRACS_LAST3_URL = (
    "https://www.ncei.noaa.gov/data/"
    "international-best-track-archive-for-climate-stewardship-ibtracs/"
    "v04r01/access/csv/ibtracs.last3years.list.v04r01.csv"
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def _decode_attr(val: Any) -> Any:
    if isinstance(val, (bytes, np.bytes_)):
        return val.decode("utf-8", errors="replace")
    if isinstance(val, np.ndarray) and val.size == 1:
        return val.item()
    return val


def parse_cf_time_units(units_str: str) -> datetime:
    """Parse CF 'days since YYYY-MM-DD[ HH:MM:SS]' into a datetime origin."""
    m = re.match(r"^\s*days\s+since\s+(\d{4}-\d{2}-\d{2})(?:[ T](\d{2}:\d{2}:\d{2}))?", units_str)
    if not m:
        raise ValueError(f"Unsupported CF time units: {units_str!r}")
    date_part = m.group(1)
    time_part = m.group(2) or "00:00:00"
    return datetime.strptime(f"{date_part} {time_part}", "%Y-%m-%d %H:%M:%S")


def haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Great-circle distance in kilometers."""
    r = 6371.0
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp = math.radians(lat2 - lat1)
    dl = math.radians(lon2 - lon1)
    a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2 * r * math.asin(math.sqrt(min(1.0, a)))


def nearest_valid_ocean_cell(
    target_lat: float,
    target_lon: float,
    lat: np.ndarray,
    lon: np.ndarray,
    mask: np.ndarray,
) -> tuple[int, int, float]:
    """Find nearest grid cell where mask is True. Returns (iy, ix, dist_km)."""
    iy_all, ix_all = np.where(mask)
    dlat = lat[iy_all] - target_lat
    dlon = (lon[ix_all] - target_lon) * math.cos(math.radians(target_lat))
    dist2 = dlat**2 + dlon**2
    best = int(np.argmin(dist2))
    iy, ix = int(iy_all[best]), int(ix_all[best])
    dist_km = haversine_km(target_lat, target_lon, float(lat[iy]), float(lon[ix]))
    return iy, ix, dist_km


def classify_category_1min(wind_kt: float | None) -> str:
    """Classify intensity from 1-min sustained wind (knots)."""
    if wind_kt is None or math.isnan(wind_kt):
        return "UNKNOWN"
    if wind_kt < 34:
        return "TD"
    if wind_kt < 48:
        return "TS"
    if wind_kt < 64:
        return "STS"
    if wind_kt < 130:
        return "TY"
    return "STY"


def to_float_or_none(val: Any) -> float | None:
    if val is None:
        return None
    s = str(val).strip()
    if s == "" or s.lower() in {"nan", "null", "none"}:
        return None
    try:
        v = float(s)
        return None if math.isnan(v) else v
    except ValueError:
        return None


def download_file(url: str, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    print(f"Downloading {url} -> {dest}")
    urllib.request.urlretrieve(url, dest)
    print(f"  Downloaded {dest.stat().st_size:,} bytes")


# ---------------------------------------------------------------------------
# Part 1: Extract OISST v2.1 WNP daily SST datacube
# ---------------------------------------------------------------------------
def extract_sst() -> dict[str, Any]:
    print("=== Part 1: Extracting WNP Daily SST (2023-2025) ===")
    all_cubes: list[np.ndarray] = []
    all_dates: list[str] = []
    year_slices: dict[str, list[int]] = {}
    ref_lat: np.ndarray | None = None
    ref_lon: np.ndarray | None = None
    attr_summary: dict[str, Any] = {}

    cursor = 0
    for yr in YEARS:
        nc_path = OISST_DIR / f"sst.day.mean.{yr}.nc"
        if not nc_path.exists():
            raise FileNotFoundError(f"Missing NetCDF file: {nc_path}")

        with h5py.File(nc_path, "r") as f:
            time_ds = f["time"]
            lat_ds = f["lat"]
            lon_ds = f["lon"]
            sst_ds = f["sst"]

            time_units = str(_decode_attr(time_ds.attrs["units"]))
            origin = parse_cf_time_units(time_units)
            times = time_ds[:]
            dates = [
                (origin + timedelta(days=float(t))).strftime("%Y-%m-%d")
                for t in times
            ]

            lat_full = lat_ds[:].astype(np.float64)
            lon_full = lon_ds[:].astype(np.float64)

            lat_idx = np.where((lat_full >= LAT_MIN) & (lat_full <= LAT_MAX))[0]
            lon_idx = np.where((lon_full >= LON_MIN) & (lon_full <= LON_MAX))[0]
            lat_sub = lat_full[lat_idx].astype(np.float32)
            lon_sub = lon_full[lon_idx].astype(np.float32)

            assert np.all(np.diff(lat_sub) > 0), f"lat not ascending in {yr}"
            assert np.all(np.diff(lon_sub) > 0), f"lon not ascending in {yr}"

            if ref_lat is None:
                ref_lat = lat_sub
                ref_lon = lon_sub
            else:
                assert np.array_equal(ref_lat, lat_sub), f"lat grid mismatch in {yr}"
                assert np.array_equal(ref_lon, lon_sub), f"lon grid mismatch in {yr}"

            # Decode attributes
            fill_val = _decode_attr(sst_ds.attrs.get("_FillValue"))
            missing_val = _decode_attr(sst_ds.attrs.get("missing_value"))
            scale_factor = _decode_attr(sst_ds.attrs.get("scale_factor"))
            add_offset = _decode_attr(sst_ds.attrs.get("add_offset"))
            valid_range = sst_ds.attrs.get("valid_range")
            sst_units = str(_decode_attr(sst_ds.attrs.get("units", "unknown")))

            if yr == YEARS[0]:
                attr_summary = {
                    "time_units": time_units,
                    "sst_units": sst_units,
                    "fill_value": float(fill_val) if fill_val is not None else None,
                    "missing_value": float(missing_val) if missing_val is not None else None,
                    "scale_factor": float(scale_factor) if scale_factor is not None else None,
                    "add_offset": float(add_offset) if add_offset is not None else None,
                    "valid_range": [float(x) for x in valid_range] if valid_range is not None else None,
                }

            # Read contiguous slice for speed
            i0, i1 = int(lat_idx[0]), int(lat_idx[-1]) + 1
            j0, j1 = int(lon_idx[0]), int(lon_idx[-1]) + 1
            raw = sst_ds[:, i0:i1, j0:j1].astype(np.float32)

            bad = ~np.isfinite(raw)
            if fill_val is not None:
                bad |= np.isclose(raw, float(fill_val), rtol=1e-5, atol=0.0)
            if missing_val is not None:
                bad |= np.isclose(raw, float(missing_val), rtol=1e-5, atol=0.0)
            # Also catch generic huge NetCDF fill values
            bad |= np.abs(raw) > 1e10

            data = raw.copy()
            if scale_factor is not None:
                data = data * np.float32(scale_factor)
            if add_offset is not None:
                data = data + np.float32(add_offset)
            if valid_range is not None:
                vmin, vmax = float(valid_range[0]), float(valid_range[1])
                bad |= (data < vmin) | (data > vmax)
            data[bad] = np.nan

            n_t = data.shape[0]
            year_slices[str(yr)] = [cursor, cursor + n_t]
            cursor += n_t
            all_cubes.append(data)
            all_dates.extend(dates)
            print(
                f"  {yr}: shape={data.shape}, dates={dates[0]}..{dates[-1]}, "
                f"min={np.nanmin(data):.2f}C, max={np.nanmax(data):.2f}C, "
                f"mean={np.nanmean(data):.2f}C"
            )

    cube = np.concatenate(all_cubes, axis=0).astype(np.float32, copy=False)
    assert ref_lat is not None and ref_lon is not None

    # Verify exact date continuity from 2023-01-01 to 2025-12-31
    expected_dates = pd.date_range("2023-01-01", "2025-12-31", freq="D").strftime("%Y-%m-%d").tolist()
    assert all_dates == expected_dates, (
        f"Date continuity failed: got {len(all_dates)} dates "
        f"({all_dates[0]}..{all_dates[-1]}), expected {len(expected_dates)}"
    )

    ocean_mask = np.all(np.isfinite(cube), axis=0)
    ever_ocean_mask = np.any(np.isfinite(cube), axis=0)
    partial_nan_cells = int(np.sum(ever_ocean_mask & ~ocean_mask))

    ocean_cells = int(np.sum(ocean_mask))
    land_cells = int(ocean_mask.size - ocean_cells)

    # Save arrays
    sst_path = PROCESSED_DIR / "wnp_sst_2023_2025.npy"
    mask_path = PROCESSED_DIR / "wnp_ocean_mask.npy"
    np.save(sst_path, cube)
    np.save(mask_path, ocean_mask)

    # Per-year WNP stats (computed over consistent ocean_mask)
    per_year_stats: dict[str, dict[str, float]] = {}
    for yr_str, (s0, s1) in year_slices.items():
        sub = cube[s0:s1][:, ocean_mask]
        per_year_stats[yr_str] = {
            "min_c": round(float(np.min(sub)), 3),
            "max_c": round(float(np.max(sub)), 3),
            "mean_c": round(float(np.mean(sub)), 3),
            "std_c": round(float(np.std(sub)), 3),
            "p05_c": round(float(np.percentile(sub, 5)), 3),
            "p95_c": round(float(np.percentile(sub, 95)), 3),
        }

    # Spot-check seasonal SST values (Feb vs Aug) snapped to nearest valid ocean cell
    date_months = np.array([int(d[5:7]) for d in all_dates])
    date_years = np.array([int(d[:4]) for d in all_dates])
    spot_targets = {
        "busan": (BUSAN_LAT, BUSAN_LON),
        "jeju": (JEJU_LAT, JEJU_LON),
        "philippine_sea": (PHIL_SEA_LAT, PHIL_SEA_LON),
    }
    spot_checks: dict[str, Any] = {}
    for label, (tlat, tlon) in spot_targets.items():
        iy, ix, snap_km = nearest_valid_ocean_cell(tlat, tlon, ref_lat, ref_lon, ocean_mask)
        series = cube[:, iy, ix]
        entry: dict[str, Any] = {
            "target_lat": tlat,
            "target_lon": tlon,
            "grid_lat": float(ref_lat[iy]),
            "grid_lon": float(ref_lon[ix]),
            "snap_distance_km": round(snap_km, 2),
            "feb_mean_2023_2025_c": round(float(np.mean(series[date_months == 2])), 2),
            "aug_mean_2023_2025_c": round(float(np.mean(series[date_months == 8])), 2),
            "by_year": {},
        }
        for yr in YEARS:
            entry["by_year"][str(yr)] = {
                "feb_mean_c": round(float(np.mean(series[(date_years == yr) & (date_months == 2)])), 2),
                "aug_mean_c": round(float(np.mean(series[(date_years == yr) & (date_months == 8)])), 2),
            }
        spot_checks[label] = entry

    meta = {
        "dataset": "NOAA/NCEI Daily OISST v2.1 (1/4 deg AVHRR+VIIRS)",
        "domain": {
            "lat_min": float(ref_lat[0]),
            "lat_max": float(ref_lat[-1]),
            "lon_min": float(ref_lon[0]),
            "lon_max": float(ref_lon[-1]),
            "resolution_deg": 0.25,
        },
        "source_attributes": attr_summary,
        "shape": list(cube.shape),
        "dtype": str(cube.dtype),
        "dates": all_dates,
        "lat": [round(float(x), 4) for x in ref_lat],
        "lon": [round(float(x), 4) for x in ref_lon],
        "year_slices": year_slices,
        "ocean_cells": ocean_cells,
        "land_cells": land_cells,
        "ever_ocean_cells": int(np.sum(ever_ocean_mask)),
        "partial_nan_cells": partial_nan_cells,
        "per_year_stats": per_year_stats,
        "spot_checks": spot_checks,
    }

    meta_path = PROCESSED_DIR / "wnp_meta.json"
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")

    print(f"  Saved {sst_path} ({sst_path.stat().st_size:,} bytes), shape={cube.shape}")
    print(
        f"  Saved {mask_path} ({mask_path.stat().st_size:,} bytes), "
        f"ocean={ocean_cells}, land={land_cells}, partial_nan={partial_nan_cells}"
    )
    print(f"  Saved {meta_path} ({meta_path.stat().st_size:,} bytes)")
    return meta


# ---------------------------------------------------------------------------
# Part 2: Download & Parse IBTrACS v04r01 WP Best Track CSV
# ---------------------------------------------------------------------------
def load_ibtracs_df(csv_path: Path) -> pd.DataFrame:
    cols = [
        "SID",
        "SEASON",
        "NUMBER",
        "BASIN",
        "SUBBASIN",
        "NAME",
        "ISO_TIME",
        "NATURE",
        "LAT",
        "LON",
        "WMO_WIND",
        "WMO_PRES",
        "USA_WIND",
        "USA_PRES",
        "TOKYO_WIND",
        "TOKYO_PRES",
        "TRACK_TYPE",
    ]
    # Read header row + skip row 1 (units row)
    df = pd.read_csv(
        csv_path,
        usecols=lambda c: c in cols,
        skiprows=[1],
        dtype=str,
        keep_default_na=False,
        low_memory=False,
    )
    for c in df.columns:
        df[c] = df[c].str.strip()
    return df


def pick_metric(
    row: dict[str, str],
    usa_col: str,
    wmo_col: str,
    tokyo_col: str,
) -> tuple[float | None, str]:
    for col in (usa_col, wmo_col, tokyo_col):
        val = to_float_or_none(row.get(col))
        if val is not None:
            return val, col
    return None, "missing"


def parse_typhoons(csv_path: Path) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    print(f"  Parsing {csv_path} ...")
    df = load_ibtracs_df(csv_path)

    # Filter to BASIN == 'WP' and ISO_TIME within 2023-01-01 .. 2025-12-31
    wp = df[df["BASIN"] == "WP"].copy()
    wp["dt"] = pd.to_datetime(wp["ISO_TIME"], errors="coerce")
    wp = wp[(wp["dt"] >= "2023-01-01") & (wp["dt"] <= "2025-12-31 23:59:59")].copy()
    wp = wp.sort_values(["SID", "dt"])

    print(f"  Filtered WP rows in 2023-2025: {len(wp):,} across {wp['SID'].nunique()} unique SIDs")

    storms: list[dict[str, Any]] = []
    dropped_weak: list[dict[str, Any]] = []

    for sid, grp in wp.groupby("SID", sort=True):
        rows = grp.to_dict("records")
        names = [r["NAME"].upper() for r in rows if r["NAME"] and r["NAME"].upper() not in {"", "UNNAMED", "NOT_NAMED"}]
        name = names[0] if names else "UNNAMED"
        named = name != "UNNAMED"

        # Build full 3-hourly intensity records first so true peak is preserved
        full_points: list[dict[str, Any]] = []
        for r in rows:
            lat = to_float_or_none(r.get("LAT"))
            lon = to_float_or_none(r.get("LON"))
            if lat is None or lon is None:
                continue
            dt: pd.Timestamp = r["dt"]
            wind_kt, wind_src = pick_metric(r, "USA_WIND", "WMO_WIND", "TOKYO_WIND")
            pres_hpa, pres_src = pick_metric(r, "USA_PRES", "WMO_PRES", "TOKYO_PRES")
            wmo_wind = to_float_or_none(r.get("WMO_WIND"))
            tokyo_wind = to_float_or_none(r.get("TOKYO_WIND"))
            full_points.append(
                {
                    "time": dt.strftime("%Y-%m-%d %H:%M:%S"),
                    "date": dt.strftime("%Y-%m-%d"),
                    "hour": int(dt.hour),
                    "lat": round(lat, 2),
                    "lon": round(lon, 2),
                    "wind_kt": round(wind_kt, 1) if wind_kt is not None else None,
                    "pres_hpa": round(pres_hpa, 1) if pres_hpa is not None else None,
                    "wind_source": wind_src,
                    "pres_source": pres_src,
                    "wmo_wind_kt": round(wmo_wind, 1) if wmo_wind is not None else None,
                    "tokyo_wind_kt": round(tokyo_wind, 1) if tokyo_wind is not None else None,
                    "nature": r.get("NATURE", ""),
                }
            )

        if not full_points:
            continue

        # Prefer standard 6-hourly synoptic points (00, 06, 12, 18 UTC)
        synoptic = [p for p in full_points if p["hour"] in (0, 6, 12, 18)]
        track_pts = synoptic if synoptic else full_points

        # Determine true peak wind / min pressure across ALL available 3-hourly points
        winds_all = [p["wind_kt"] for p in full_points if p["wind_kt"] is not None]
        press_all = [p["pres_hpa"] for p in full_points if p["pres_hpa"] is not None]
        max_wind_kt = max(winds_all) if winds_all else None
        min_pres_hpa = min(press_all) if press_all else None

        # Explicit filter rule: keep all named storms and all TD+ (max_wind_kt >= 25 kt);
        # drop only unnamed weak disturbances with max_wind_kt < 25 kt or completely missing wind.
        if (not named) and (max_wind_kt is None or max_wind_kt < 25.0):
            dropped_weak.append(
                {
                    "sid": sid,
                    "season": int(rows[0]["SEASON"]) if rows[0]["SEASON"].isdigit() else int(full_points[0]["date"][:4]),
                    "name": name,
                    "max_wind_kt": max_wind_kt,
                    "num_points": len(track_pts),
                }
            )
            continue

        # Peak point (highest wind_kt, tie-break lowest pres_hpa)
        if winds_all:
            peak_pt = max(
                (p for p in full_points if p["wind_kt"] is not None),
                key=lambda p: (p["wind_kt"], -(p["pres_hpa"] if p["pres_hpa"] is not None else 9999.0)),
            )
        elif press_all:
            peak_pt = min(
                (p for p in full_points if p["pres_hpa"] is not None),
                key=lambda p: p["pres_hpa"],
            )
        else:
            peak_pt = track_pts[0]

        # Dominant wind / pressure sources
        wind_sources = sorted({p["wind_source"] for p in track_pts if p["wind_source"] != "missing"})
        pres_sources = sorted({p["pres_source"] for p in track_pts if p["pres_source"] != "missing"})

        # Distances to Busan and Jeju across track points
        dists_busan = [haversine_km(p["lat"], p["lon"], BUSAN_LAT, BUSAN_LON) for p in track_pts]
        dists_jeju = [haversine_km(p["lat"], p["lon"], JEJU_LAT, JEJU_LON) for p in track_pts]
        min_dist_busan = min(dists_busan)
        min_dist_jeju = min(dists_jeju)

        lat0, lat1, lon0, lon1 = KOREA_BOX
        in_korea_box = any(lat0 <= p["lat"] <= lat1 and lon0 <= p["lon"] <= lon1 for p in track_pts)
        korea_impact = bool(in_korea_box or min_dist_busan <= KOREA_DIST_KM or min_dist_jeju <= KOREA_DIST_KM)

        # Daily representative position: daily max-wind point (tie-break closest to 12Z)
        daily_positions: dict[str, dict[str, Any]] = {}
        by_date: dict[str, list[dict[str, Any]]] = {}
        for p in track_pts:
            by_date.setdefault(p["date"], []).append(p)
        for d_str, d_pts in sorted(by_date.items()):
            best = max(
                d_pts,
                key=lambda p: (
                    p["wind_kt"] if p["wind_kt"] is not None else -1.0,
                    -abs(p["hour"] - 12),
                ),
            )
            daily_positions[d_str] = {
                "lat": best["lat"],
                "lon": best["lon"],
                "wind_kt": best["wind_kt"],
                "pres_hpa": best["pres_hpa"],
                "time": best["time"],
            }

        start_date = track_pts[0]["date"]
        end_date = track_pts[-1]["date"]
        duration_days = (
            datetime.strptime(end_date, "%Y-%m-%d") - datetime.strptime(start_date, "%Y-%m-%d")
        ).days + 1
        season_int = int(rows[0]["SEASON"]) if str(rows[0].get("SEASON", "")).isdigit() else int(start_date[:4])

        # Clean track records (remove helper 'hour' key)
        clean_track = [
            {
                "time": p["time"],
                "date": p["date"],
                "lat": p["lat"],
                "lon": p["lon"],
                "wind_kt": p["wind_kt"],
                "pres_hpa": p["pres_hpa"],
                "wind_source": p["wind_source"],
                "pres_source": p["pres_source"],
                "wmo_wind_kt": p["wmo_wind_kt"],
                "tokyo_wind_kt": p["tokyo_wind_kt"],
                "nature": p["nature"],
            }
            for p in track_pts
        ]

        # Check track type (main vs provisional)
        track_types = sorted({r.get("TRACK_TYPE", "") for r in rows if r.get("TRACK_TYPE", "")})

        storms.append(
            {
                "sid": sid,
                "name": name,
                "named": named,
                "season": season_int,
                "start_date": start_date,
                "end_date": end_date,
                "duration_days": int(duration_days),
                "num_points": len(clean_track),
                "max_wind_kt": max_wind_kt,
                "min_pres_hpa": min_pres_hpa,
                "wind_sources": wind_sources,
                "pres_sources": pres_sources,
                "category": classify_category_1min(max_wind_kt),
                "genesis_lat": track_pts[0]["lat"],
                "genesis_lon": track_pts[0]["lon"],
                "peak_lat": peak_pt["lat"],
                "peak_lon": peak_pt["lon"],
                "peak_time": peak_pt["time"],
                "min_dist_busan_km": round(min_dist_busan, 1),
                "min_dist_jeju_km": round(min_dist_jeju, 1),
                "korea_impact": korea_impact,
                "track_types": track_types,
                "track": clean_track,
                "daily_positions": daily_positions,
            }
        )

    stats = {
        "source_csv": csv_path.name,
        "total_kept": len(storms),
        "dropped_weak_unnamed_lt25kt": len(dropped_weak),
        "dropped_sids": [d["sid"] for d in dropped_weak],
    }
    return storms, stats


def extract_typhoons() -> tuple[list[dict[str, Any]], dict[str, Any]]:
    print("\n=== Part 2: Downloading & Parsing IBTrACS v04r01 WP Typhoons ===")
    wp_csv = RAW_DIR / "ibtracs.WP.list.v04r01.csv"
    if not wp_csv.exists() or wp_csv.stat().st_size < 1_000_000:
        download_file(IBTRACS_WP_URL, wp_csv)

    storms, stats = parse_typhoons(wp_csv)
    seasons_present = sorted({s["season"] for s in storms})
    count_2025 = sum(1 for s in storms if s["season"] == 2025)
    print(f"  Seasons present in WP CSV: {seasons_present} (2025 count={count_2025})")

    # Only fall back to last3years if WP CSV is missing 2025 storms
    if count_2025 == 0:
        print("  2025 missing in ibtracs.WP CSV; downloading ibtracs.last3years ...")
        last3_csv = RAW_DIR / "ibtracs.last3years.list.v04r01.csv"
        if not last3_csv.exists() or last3_csv.stat().st_size < 100_000:
            download_file(IBTRACS_LAST3_URL, last3_csv)
        storms, stats = parse_typhoons(last3_csv)

    # Sort storms chronologically
    storms.sort(key=lambda s: (s["start_date"], s["sid"]))

    payload = {
        "metadata": {
            "source": f"NOAA NCEI IBTrACS v04r01 ({stats['source_csv']})",
            "basin": "WP",
            "date_range": ["2023-01-01", "2025-12-31"],
            "cadence": "6-hourly synoptic (00, 06, 12, 18 UTC); max_wind_kt/min_pres_hpa computed over all available 3-hourly records",
            "wind_preference": ["USA_WIND (1-min kt)", "WMO_WIND", "TOKYO_WIND"],
            "pres_preference": ["USA_PRES (hPa)", "WMO_PRES", "TOKYO_PRES"],
            "category_scale_1min_kt": {
                "TD": "< 34 kt",
                "TS": "34-47 kt",
                "STS": "48-63 kt",
                "TY": "64-129 kt",
                "STY": ">= 130 kt",
            },
            "korea_impact_rule": (
                f"Any 6-hourly track point inside lat [{KOREA_BOX[0]}, {KOREA_BOX[1]}], "
                f"lon [{KOREA_BOX[2]}, {KOREA_BOX[3]}] OR within {KOREA_DIST_KM:.0f} km "
                f"of Busan ({BUSAN_LAT}, {BUSAN_LON}) or Jeju ({JEJU_LAT}, {JEJU_LON})"
            ),
            "filter_rule": (
                "Keep all named storms and all TD+ disturbances with max_wind_kt >= 25 kt; "
                "exclude unnamed weak disturbances with max_wind_kt < 25 kt or missing wind."
            ),
            "parsing_stats": stats,
        },
        "storms": storms,
    }

    json_path = PROCESSED_DIR / "wnp_typhoons_2023_2025.json"
    json_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    # Save flat summary CSV
    summary_rows = [
        {
            "sid": s["sid"],
            "name": s["name"],
            "named": s["named"],
            "season": s["season"],
            "start_date": s["start_date"],
            "end_date": s["end_date"],
            "duration_days": s["duration_days"],
            "num_points": s["num_points"],
            "max_wind_kt": s["max_wind_kt"],
            "min_pres_hpa": s["min_pres_hpa"],
            "category": s["category"],
            "wind_sources": ",".join(s["wind_sources"]),
            "pres_sources": ",".join(s["pres_sources"]),
            "genesis_lat": s["genesis_lat"],
            "genesis_lon": s["genesis_lon"],
            "peak_lat": s["peak_lat"],
            "peak_lon": s["peak_lon"],
            "peak_time": s["peak_time"],
            "min_dist_busan_km": s["min_dist_busan_km"],
            "min_dist_jeju_km": s["min_dist_jeju_km"],
            "korea_impact": s["korea_impact"],
            "track_types": ",".join(s["track_types"]),
        }
        for s in storms
    ]
    csv_out = PROCESSED_DIR / "wnp_typhoons_summary.csv"
    pd.DataFrame(summary_rows).to_csv(csv_out, index=False, encoding="utf-8")

    print(f"  Saved {json_path} ({json_path.stat().st_size:,} bytes)")
    print(f"  Saved {csv_out} ({csv_out.stat().st_size:,} bytes)")
    return storms, stats


# ---------------------------------------------------------------------------
# Part 3: Verification Summary
# ---------------------------------------------------------------------------
def verify_and_report(sst_meta: dict[str, Any], storms: list[dict[str, Any]], stats: dict[str, Any]) -> None:
    print("\n=== Part 3: Verification Summary ===")
    print(f"SST shape: {sst_meta['shape']} ({sst_meta['dtype']})")
    print(f"SST date range: {sst_meta['dates'][0]} .. {sst_meta['dates'][-1]} ({len(sst_meta['dates'])} days)")
    print(f"SST domain: lat {sst_meta['domain']['lat_min']}..{sst_meta['domain']['lat_max']}, "
          f"lon {sst_meta['domain']['lon_min']}..{sst_meta['domain']['lon_max']}")
    print(f"Ocean cells: {sst_meta['ocean_cells']:,} | Land cells: {sst_meta['land_cells']:,} "
          f"| Partial-NaN cells: {sst_meta['partial_nan_cells']}")

    print("\nPer-year WNP SST (degC):")
    for yr, st in sst_meta["per_year_stats"].items():
        print(f"  {yr}: min={st['min_c']:.2f}, max={st['max_c']:.2f}, mean={st['mean_c']:.2f}, std={st['std_c']:.2f}")

    print("\nSeasonal Spot-Checks (Feb vs Aug mean, degC):")
    for label, entry in sst_meta["spot_checks"].items():
        print(
            f"  {label:14s} (grid {entry['grid_lat']:.3f}N, {entry['grid_lon']:.3f}E, "
            f"snap {entry['snap_distance_km']:.1f} km): "
            f"Feb={entry['feb_mean_2023_2025_c']:.2f}C, Aug={entry['aug_mean_2023_2025_c']:.2f}C"
        )

    print(f"\nTyphoon counts (kept={stats['total_kept']}, dropped weak unnamed <25kt={stats['dropped_weak_unnamed_lt25kt']}):")
    for yr in YEARS:
        ys = [s for s in storms if s["season"] == yr]
        named_n = sum(1 for s in ys if s["named"])
        ty_sty_n = sum(1 for s in ys if s["category"] in ("TY", "STY"))
        sty_n = sum(1 for s in ys if s["category"] == "STY")
        kr_n = sum(1 for s in ys if s["korea_impact"])
        prov_n = sum(1 for s in ys if "provisional" in s["track_types"])
        print(
            f"  {yr}: total={len(ys):2d}, named={named_n:2d}, "
            f"TY+STY={ty_sty_n:2d} (STY={sty_n:2d}), Korea-impact={kr_n:2d}, provisional={prov_n:2d}"
        )

    print("\nKorea-impact storms:")
    kr_storms = [s for s in storms if s["korea_impact"]]
    for s in kr_storms:
        print(
            f"  {s['season']} {s['name']:12s} ({s['sid']}) {s['start_date']}..{s['end_date']} | "
            f"{s['category']:3s} {s['max_wind_kt']}kt {s['min_pres_hpa']}hPa | "
            f"Busan={s['min_dist_busan_km']:.0f}km Jeju={s['min_dist_jeju_km']:.0f}km | "
            f"types={','.join(s['track_types'])}"
        )

    # Check output files exist and non-empty
    expected_files = [
        PROCESSED_DIR / "wnp_sst_2023_2025.npy",
        PROCESSED_DIR / "wnp_ocean_mask.npy",
        PROCESSED_DIR / "wnp_meta.json",
        PROCESSED_DIR / "wnp_typhoons_2023_2025.json",
        PROCESSED_DIR / "wnp_typhoons_summary.csv",
    ]
    print("\nOutput file check:")
    for p in expected_files:
        assert p.exists() and p.stat().st_size > 0, f"Missing or empty output: {p}"
        print(f"  OK  {p} ({p.stat().st_size:,} bytes)")


def main() -> None:
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)

    sst_meta = extract_sst()
    storms, stats = extract_typhoons()
    verify_and_report(sst_meta, storms, stats)
    print("\nStage 1 extraction completed successfully.")


if __name__ == "__main__":
    main()
