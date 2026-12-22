"""02_preprocess.py - Build clean, leak-free ML and routing datasets for ArcticNav-Busan.

Reads NOAA OISST v2.1 raw files in data/raw/ and produces:
  1. data/processed/arctic_ml.npz      (non-pickle, Schema-Locked keys, zero NaNs)
  2. data/processed/routing_grid.npz   (non-pickle, Schema-Locked keys, BFS verified)
  3. data/processed/dataset_meta.json  (complete stats, splits, connectivity, 2026 voyage)

Usage:
    python 02_preprocess.py [--uncompressed]
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections import deque
from pathlib import Path
from typing import Dict, List, Tuple

import netCDF4
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
from scipy.stats import linregress, pearsonr, spearmanr

import config

EARTH_RADIUS_KM = 6371.0


def latlon_to_unit_xyz(lat_deg: np.ndarray, lon_deg: np.ndarray) -> np.ndarray:
    """Convert latitude/longitude (degrees) to 3D unit-sphere coordinates."""
    lat_r = np.radians(lat_deg.astype(np.float64))
    lon_r = np.radians(lon_deg.astype(np.float64))
    cos_lat = np.cos(lat_r)
    return np.column_stack([cos_lat * np.cos(lon_r), cos_lat * np.sin(lon_r), np.sin(lat_r)])


def haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Great-circle distance in km between two (lat, lon) points in degrees."""
    r1, r2 = np.radians(lat1), np.radians(lat2)
    dlat = r2 - r1
    dlon = np.radians(lon2 - lon1)
    a = np.sin(dlat / 2.0) ** 2 + np.cos(r1) * np.cos(r2) * np.sin(dlon / 2.0) ** 2
    return float(2.0 * EARTH_RADIUS_KM * np.arcsin(np.sqrt(np.clip(a, 0.0, 1.0))))


def snap_to_nearest_ocean(
    lat_val: float,
    lon_val: float,
    lat_arr: np.ndarray,
    lon_arr: np.ndarray,
    ocean_mask: np.ndarray,
) -> Dict[str, object]:
    """Find nearest ocean cell to (lat_val, lon_val) on the routing grid."""
    i0 = int(np.argmin(np.abs(lat_arr - lat_val)))
    j0 = int(np.argmin(np.abs(lon_arr - lon_val)))
    if ocean_mask[i0, j0]:
        return {
            "row": i0,
            "col": j0,
            "lat": float(lat_arr[i0]),
            "lon": float(lon_arr[j0]),
            "dist_km": round(haversine_km(lat_val, lon_val, float(lat_arr[i0]), float(lon_arr[j0])), 2),
            "snapped_from_land": False,
        }
    best = None
    H, W = ocean_mask.shape
    for r_radius in (5, 12, 25):
        for di in range(-r_radius, r_radius + 1):
            for dj in range(-r_radius, r_radius + 1):
                ni, nj = i0 + di, j0 + dj
                if 0 <= ni < H and 0 <= nj < W and ocean_mask[ni, nj]:
                    dkm = haversine_km(lat_val, lon_val, float(lat_arr[ni]), float(lon_arr[nj]))
                    if best is None or dkm < best[0]:
                        best = (dkm, ni, nj)
        if best is not None:
            break
    assert best is not None, f"No ocean cell found near ({lat_val}, {lon_val})"
    dkm, ni, nj = best
    return {
        "row": int(ni),
        "col": int(nj),
        "lat": float(lat_arr[ni]),
        "lon": float(lon_arr[nj]),
        "dist_km": round(dkm, 2),
        "snapped_from_land": True,
    }


def bfs_connectivity(
    ocean_mask: np.ndarray, start: Tuple[int, int], connectivity: int = 8
) -> Tuple[np.ndarray, Dict[Tuple[int, int], Tuple[int, int] | None]]:
    """Run BFS on ocean_mask from start cell."""
    H, W = ocean_mask.shape
    visited = np.zeros((H, W), dtype=bool)
    parent: Dict[Tuple[int, int], Tuple[int, int] | None] = {start: None}
    q = deque([start])
    visited[start] = True
    dirs = [(-1, 0), (1, 0), (0, -1), (0, 1)]
    if connectivity == 8:
        dirs += [(-1, -1), (-1, 1), (1, -1), (1, 1)]
    while q:
        r, c = q.popleft()
        for dr, dc in dirs:
            nr, nc = r + dr, c + dc
            if 0 <= nr < H and 0 <= nc < W and ocean_mask[nr, nc] and not visited[nr, nc]:
                visited[nr, nc] = True
                parent[(nr, nc)] = (r, c)
                q.append((nr, nc))
    return visited, parent


def reconstruct_path_stats(
    parent: Dict[Tuple[int, int], Tuple[int, int] | None],
    target: Tuple[int, int],
    lat_arr: np.ndarray,
    lon_arr: np.ndarray,
) -> Dict[str, object]:
    """Reconstruct BFS path and compute length, distance, and max latitude."""
    path = []
    cur: Tuple[int, int] | None = target
    while cur is not None:
        path.append(cur)
        cur = parent[cur]
    path.reverse()
    dist_km = 0.0
    max_lat = -90.0
    for k, (r, c) in enumerate(path):
        la = float(lat_arr[r])
        if la > max_lat:
            max_lat = la
        if k > 0:
            pr, pc = path[k - 1]
            dist_km += haversine_km(
                float(lat_arr[pr]), float(lon_arr[pc]), la, float(lon_arr[c])
            )
    return {
        "steps": len(path) - 1,
        "approx_distance_km": round(dist_km, 1),
        "approx_distance_nm": round(dist_km / 1.852, 1),
        "max_lat_deg": round(max_lat, 3),
    }


def build_grids_and_masks() -> Tuple[dict, dict, dict]:
    """Build routing grid, ML grid, distance-to-coast, chokepoints, and NSR corridor."""
    if not config.LSMASK_PATH.exists():
        raise FileNotFoundError(f"Missing land-sea mask: {config.LSMASK_PATH}")

    with netCDF4.Dataset(config.LSMASK_PATH, "r") as ds:
        lat_full = np.asarray(ds.variables["lat"][:], dtype=np.float32)
        lon_full = np.asarray(ds.variables["lon"][:], dtype=np.float32)
        lsm_full = np.squeeze(np.asarray(ds.variables["lsmask"][:], dtype=np.float32)) > 0.5

    li_rt = np.where((lat_full >= config.ROUTE_LAT_MIN) & (lat_full <= config.ROUTE_LAT_MAX))[0]
    lj_rt = np.where((lon_full >= config.ROUTE_LON_MIN) & (lon_full <= config.ROUTE_LON_MAX))[0]
    assert len(li_rt) == config.ROUTE_H, f"Expected {config.ROUTE_H} route lats, got {len(li_rt)}"
    assert len(lj_rt) == config.ROUTE_W, f"Expected {config.ROUTE_W} route lons, got {len(lj_rt)}"

    lat_route = lat_full[li_rt].astype(np.float32)
    lon_route = lon_full[lj_rt].astype(np.float32)
    ocean_mask_route = lsm_full[np.ix_(li_rt, lj_rt)].astype(bool).copy()

    # Apply any explicitly configured strait openings (empty if all naturally open)
    for r, c in config.OPENED_STRAIT_CELLS:
        ocean_mask_route[r, c] = True
    opened_strait_cells = (
        np.array(config.OPENED_STRAIT_CELLS, dtype=np.int32).reshape(-1, 2)
        if config.OPENED_STRAIT_CELLS
        else np.zeros((0, 2), dtype=np.int32)
    )

    # Exact ML grid embedding inside Routing grid
    ml_lat_offset = np.int32(config.ML_LAT_OFFSET)
    ml_lon_offset = np.int32(config.ML_LON_OFFSET)
    lat_ml = lat_route[ml_lat_offset : ml_lat_offset + config.ML_H].astype(np.float32)
    lon_ml = lon_route[ml_lon_offset : ml_lon_offset + config.ML_W].astype(np.float32)
    ocean_mask_ml = ocean_mask_route[
        ml_lat_offset : ml_lat_offset + config.ML_H,
        ml_lon_offset : ml_lon_offset + config.ML_W,
    ].copy()

    assert np.isclose(lat_ml[0], 58.125) and np.isclose(lat_ml[-1], 81.875)
    assert np.isclose(lon_ml[0], 12.125) and np.isclose(lon_ml[-1], 195.875)

    # Connectivity verification from Busan to Rotterdam & key Arctic ports/straits
    port_snaps: Dict[str, Dict[str, object]] = {}
    for name, info in config.PORTS.items():
        if info["in_routing_grid"]:
            port_snaps[name] = snap_to_nearest_ocean(
                float(info["lat"]), float(info["lon"]), lat_route, lon_route, ocean_mask_route
            )

    busan_cell = (int(port_snaps["Busan"]["row"]), int(port_snaps["Busan"]["col"]))
    rotterdam_cell = (int(port_snaps["Rotterdam"]["row"]), int(port_snaps["Rotterdam"]["col"]))

    vis4, parent4 = bfs_connectivity(ocean_mask_route, busan_cell, connectivity=4)
    vis8, parent8 = bfs_connectivity(ocean_mask_route, busan_cell, connectivity=8)

    if not (vis4[rotterdam_cell] and vis8[rotterdam_cell]):
        raise RuntimeError(
            f"BFS connectivity FAILED from Busan {busan_cell} to Rotterdam {rotterdam_cell}! "
            f"(4-conn={vis4[rotterdam_cell]}, 8-conn={vis8[rotterdam_cell]})"
        )

    # Verify key NSR straits are ocean and reachable from Busan in both 4- and 8-conn BFS
    strait_probes = {
        "korea_strait": (35.125, 129.875),
        "tsugaru_strait": (41.375, 140.625),
        "soya_strait": (45.625, 142.125),
        "bering_strait": (65.875, 191.125),
        "long_strait_south_wrangel": (70.375, 180.125),
        "north_of_wrangel": (71.875, 180.125),
        "sannikov_strait": (74.375, 140.125),
        "dmitri_laptev_strait": (72.875, 142.125),
        "vilkitsky_strait": (77.875, 103.625),
        "kara_gate": (70.375, 58.125),
    }
    strait_checks = {}
    for sname, (sla, slo) in strait_probes.items():
        si = int(np.argmin(np.abs(lat_route - sla)))
        sj = int(np.argmin(np.abs(lon_route - slo)))
        strait_checks[sname] = {
            "lat": float(lat_route[si]),
            "lon": float(lon_route[sj]),
            "is_ocean": bool(ocean_mask_route[si, sj]),
            "reachable_4conn": bool(vis4[si, sj]),
            "reachable_8conn": bool(vis8[si, sj]),
        }
        assert strait_checks[sname]["is_ocean"] and strait_checks[sname]["reachable_4conn"], (
            f"Strait {sname} is blocked at ({lat_route[si]}, {lon_route[sj]})!"
        )

    connectivity_meta = {
        "origin_port": "Busan",
        "destination_port": "Rotterdam",
        "port_ocean_cells": port_snaps,
        "reachable_4conn": {p: bool(vis4[int(s["row"]), int(s["col"])]) for p, s in port_snaps.items()},
        "reachable_8conn": {p: bool(vis8[int(s["row"]), int(s["col"])]) for p, s in port_snaps.items()},
        "busan_to_rotterdam_bfs4": reconstruct_path_stats(parent4, rotterdam_cell, lat_route, lon_route),
        "busan_to_rotterdam_bfs8": reconstruct_path_stats(parent8, rotterdam_cell, lat_route, lon_route),
        "strait_checks": strait_checks,
        "opened_strait_cells": [list(x) for x in config.OPENED_STRAIT_CELLS],
    }

    # Physical great-circle distance to nearest land cell (km), normalized to [0, 1]
    rt_lat2d, rt_lon2d = np.meshgrid(lat_route, lon_route, indexing="ij")
    land_xyz = latlon_to_unit_xyz(rt_lat2d[~ocean_mask_route], rt_lon2d[~ocean_mask_route])
    land_tree = cKDTree(land_xyz)

    ml_lat2d, ml_lon2d = np.meshgrid(lat_ml, lon_ml, indexing="ij")
    ocean_xyz = latlon_to_unit_xyz(ml_lat2d[ocean_mask_ml], ml_lon2d[ocean_mask_ml])
    chord_dists, _ = land_tree.query(ocean_xyz, k=1)
    km_dists = 2.0 * EARTH_RADIUS_KM * np.arcsin(np.clip(chord_dists / 2.0, 0.0, 1.0))
    max_dist_km = float(km_dists.max())

    dist_to_coast_ml = np.zeros((config.ML_H, config.ML_W), dtype=np.float32)
    dist_to_coast_ml[ocean_mask_ml] = (km_dists / max_dist_km).astype(np.float32)

    # Six Chokepoint ROI Masks on ML Grid
    chokepoint_names = np.array(config.CHOKEPOINT_NAMES, dtype="U")
    chokepoint_masks = np.zeros((len(config.CHOKEPOINT_NAMES), config.ML_H, config.ML_W), dtype=bool)
    chokepoint_cell_counts: Dict[str, int] = {}
    for idx, cname in enumerate(config.CHOKEPOINT_NAMES):
        box = config.CHOKEPOINT_BOXES[cname]
        m = (
            ocean_mask_ml
            & (ml_lat2d >= float(box["lat_min"]))
            & (ml_lat2d <= float(box["lat_max"]))
            & (ml_lon2d >= float(box["lon_min"]))
            & (ml_lon2d <= float(box["lon_max"]))
        )
        chokepoint_masks[idx] = m
        chokepoint_cell_counts[cname] = int(m.sum())

    # NSR Corridor Mask on ML Grid: ocean cells within 350 km of primary + high-lat NSR lanes
    # plus all 6 chokepoint masks.
    nsr_primary_pts = [
        (60.0, 182.0), (63.0, 187.0), (65.875, 191.0), (68.5, 185.0),
        (70.375, 180.0), (71.5, 170.0), (72.5, 158.0), (74.5, 140.0),
        (76.0, 122.0), (77.875, 103.5), (75.5, 80.0), (72.5, 65.0),
        (70.5, 58.0), (70.8, 45.0), (71.5, 33.0), (71.5, 25.5), (68.0, 14.0),
    ]
    nsr_highlat_branches = [
        [(68.5, 185.0), (72.8, 180.0), (74.0, 165.0), (76.5, 145.0), (77.0, 125.0), (77.875, 103.5)],
        [(77.875, 103.5), (77.5, 85.0), (77.5, 68.0), (75.0, 50.0), (71.5, 33.0)],
    ]
    dense_lat, dense_lon = [], []
    for polyline in [nsr_primary_pts] + nsr_highlat_branches:
        for (la1, lo1), (la2, lo2) in zip(polyline[:-1], polyline[1:]):
            n_seg = max(10, int(haversine_km(la1, lo1, la2, lo2) / 15.0))
            dense_lat.append(np.linspace(la1, la2, n_seg))
            dense_lon.append(np.linspace(lo1, lo2, n_seg))
    corridor_xyz = latlon_to_unit_xyz(np.concatenate(dense_lat), np.concatenate(dense_lon))
    corridor_tree = cKDTree(corridor_xyz)
    corr_chord, _ = corridor_tree.query(ocean_xyz, k=1)
    corr_km = 2.0 * EARTH_RADIUS_KM * np.arcsin(np.clip(corr_chord / 2.0, 0.0, 1.0))

    nsr_corridor_mask = np.zeros((config.ML_H, config.ML_W), dtype=bool)
    nsr_corridor_mask[ocean_mask_ml] = corr_km <= 350.0
    nsr_corridor_mask |= chokepoint_masks.any(axis=0)
    nsr_corridor_mask &= ocean_mask_ml

    routing_dict = {
        "lat_route": lat_route,
        "lon_route": lon_route,
        "ocean_mask_route": ocean_mask_route,
        "ml_lat_offset": ml_lat_offset,
        "ml_lon_offset": ml_lon_offset,
        "opened_strait_cells": opened_strait_cells,
    }
    ml_static = {
        "lat_ml": lat_ml,
        "lon_ml": lon_ml,
        "ocean_mask_ml": ocean_mask_ml,
        "dist_to_coast_ml": dist_to_coast_ml,
        "nsr_corridor_mask": nsr_corridor_mask,
        "chokepoint_names": chokepoint_names,
        "chokepoint_masks": chokepoint_masks,
    }
    grid_meta = {
        "routing_shape": [int(config.ROUTE_H), int(config.ROUTE_W)],
        "routing_ocean_cells": int(ocean_mask_route.sum()),
        "ml_shape": [int(config.ML_H), int(config.ML_W)],
        "ml_ocean_cells": int(ocean_mask_ml.sum()),
        "ml_lat_offset": int(ml_lat_offset),
        "ml_lon_offset": int(ml_lon_offset),
        "max_dist_to_coast_km": round(max_dist_km, 2),
        "nsr_corridor_ocean_cells": int(nsr_corridor_mask.sum()),
        "chokepoint_cell_counts": chokepoint_cell_counts,
        "connectivity": connectivity_meta,
    }
    return routing_dict, ml_static, grid_meta


def load_yearly_series(
    lat_ml: np.ndarray, lon_ml: np.ndarray, ocean_mask_ml: np.ndarray
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, dict]:
    """Load, validate, normalize, and concatenate 2001..2026 daily icec and sst."""
    years = list(range(config.START_YEAR, config.END_YEAR + 1))

    # Pass 1: gather exact total time count and validate file availability
    year_lengths: Dict[int, int] = {}
    total_days = 0
    for y in years:
        p_ice = config.RAW_DIR / f"icec_ml_{y}.nc"
        p_sst = config.RAW_DIR / f"sst_ml_{y}.nc"
        if not p_ice.exists() or not p_sst.exists():
            raise FileNotFoundError(f"Missing raw files for year {y}: {p_ice.exists()}, {p_sst.exists()}")
        with netCDF4.Dataset(p_ice, "r") as d_ice, netCDF4.Dataset(p_sst, "r") as d_sst:
            n_ice = len(d_ice.variables["time"])
            n_sst = len(d_sst.variables["time"])
            assert n_ice == n_sst, f"Year {y} length mismatch: icec={n_ice}, sst={n_sst}"
            year_lengths[y] = n_ice
            total_days += n_ice

    print(f"Pre-allocating arrays for {len(years)} years ({total_days} daily frames)...", flush=True)
    dates_list: List[str] = []
    icec_all = np.zeros((total_days, config.ML_H, config.ML_W), dtype=np.float16)
    sst_all = np.zeros((total_days, config.ML_H, config.ML_W), dtype=np.float16)

    ocean_mask_b = ocean_mask_ml[None, :, :]
    sst_ocean_missing_filled = 0
    icec_percent_scaled_years: List[int] = []
    yearly_audit = []

    cursor = 0
    for y in years:
        p_ice = config.RAW_DIR / f"icec_ml_{y}.nc"
        p_sst = config.RAW_DIR / f"sst_ml_{y}.nc"
        with netCDF4.Dataset(p_ice, "r") as d_ice, netCDF4.Dataset(p_sst, "r") as d_sst:
            # Dates check
            t_ice = d_ice.variables["time"]
            t_sst = d_sst.variables["time"]
            cal_ice = getattr(t_ice, "calendar", "standard")
            cal_sst = getattr(t_sst, "calendar", "standard")
            dt_ice = [str(d)[:10] for d in netCDF4.num2date(t_ice[:], t_ice.units, calendar=cal_ice)]
            dt_sst = [str(d)[:10] for d in netCDF4.num2date(t_sst[:], t_sst.units, calendar=cal_sst)]
            assert dt_ice == dt_sst, f"Date mismatch between icec and sst in {y}"

            # Spatial alignment check
            lat_i = np.asarray(d_ice.variables["lat"][:], dtype=np.float32)
            lon_i = np.asarray(d_ice.variables["lon"][:], dtype=np.float32)
            li_i = np.where((lat_i >= config.ML_LAT_MIN) & (lat_i <= config.ML_LAT_MAX))[0]
            lj_i = np.where((lon_i >= config.ML_LON_MIN) & (lon_i <= config.ML_LON_MAX))[0]
            assert np.allclose(lat_i[li_i], lat_ml), f"icec lat mismatch in {y}"
            assert np.allclose(lon_i[lj_i], lon_ml), f"icec lon mismatch in {y}"

            lat_s = np.asarray(d_sst.variables["lat"][:], dtype=np.float32)
            lon_s = np.asarray(d_sst.variables["lon"][:], dtype=np.float32)
            li_s = np.where((lat_s >= config.ML_LAT_MIN) & (lat_s <= config.ML_LAT_MAX))[0]
            lj_s = np.where((lon_s >= config.ML_LON_MIN) & (lon_s <= config.ML_LON_MAX))[0]
            assert np.allclose(lat_s[li_s], lat_ml), f"sst lat mismatch in {y}"
            assert np.allclose(lon_s[lj_s], lon_ml), f"sst lon mismatch in {y}"

            raw_ice = d_ice.variables["icec"][:, li_i[0] : li_i[-1] + 1, lj_i[0] : lj_i[-1] + 1]
            raw_sst = d_sst.variables["sst"][:, li_s[0] : li_s[-1] + 1, lj_s[0] : lj_s[-1] + 1]

            arr_ice = np.ma.filled(raw_ice, np.nan).astype(np.float32)
            arr_sst = np.ma.filled(raw_sst, np.nan).astype(np.float32)

        # Clean icec: detect percent vs fraction, fill ice-free ocean with 0.0, land with 0.0
        invalid_ice = (~np.isfinite(arr_ice)) | (arr_ice < -1e10) | (arr_ice > 1e10)
        valid_ice_vals = arr_ice[~invalid_ice]
        assert valid_ice_vals.size > 0, f"No valid icec in {y}"
        raw_ice_max = float(valid_ice_vals.max())
        if raw_ice_max > 1.5:
            arr_ice = np.where(invalid_ice, np.nan, arr_ice / 100.0)
            icec_percent_scaled_years.append(y)
        clean_ice = np.where(ocean_mask_b, np.where(invalid_ice, 0.0, np.clip(arr_ice, 0.0, 1.0)), 0.0)
        assert np.isfinite(clean_ice).all(), f"Non-finite icec in {y}"

        # Clean sst: fill any missing ocean cells with -1.8 degC, land with 0.0
        invalid_sst = (~np.isfinite(arr_sst)) | (arr_sst < -10.0) | (arr_sst > 50.0)
        missing_ocean_sst = int((invalid_sst & ocean_mask_b).sum())
        sst_ocean_missing_filled += missing_ocean_sst
        clean_sst = np.where(ocean_mask_b, np.where(invalid_sst, -1.8, arr_sst), 0.0)
        assert np.isfinite(clean_sst).all(), f"Non-finite sst in {y}"

        n = len(dt_ice)
        icec_all[cursor : cursor + n] = clean_ice.astype(np.float16)
        sst_all[cursor : cursor + n] = clean_sst.astype(np.float16)
        dates_list.extend(dt_ice)
        cursor += n

        ice_oc = clean_ice[:, ocean_mask_ml]
        sst_oc = clean_sst[:, ocean_mask_ml]
        assert float(ice_oc.std()) > 0.05, f"Suspiciously low icec std in {y}"
        yearly_audit.append(
            {
                "year": y,
                "days": n,
                "first_date": dt_ice[0],
                "last_date": dt_ice[-1],
                "icec_ocean_mean": round(float(ice_oc.mean()), 4),
                "icec_ocean_max": round(float(ice_oc.max()), 4),
                "sst_ocean_min": round(float(sst_oc.min()), 2),
                "sst_ocean_mean": round(float(sst_oc.mean()), 2),
                "sst_ocean_max": round(float(sst_oc.max()), 2),
                "sst_missing_ocean_filled": missing_ocean_sst,
            }
        )
        print(
            f"  [{y}] {n:3d}d ({dt_ice[0]}..{dt_ice[-1]}) | "
            f"icec mean={ice_oc.mean():.4f} max={ice_oc.max():.2f} | "
            f"sst [{sst_oc.min():.2f}, {sst_oc.max():.2f}] mean={sst_oc.mean():.2f} "
            f"(filled={missing_ocean_sst})",
            flush=True,
        )

    dates_arr = np.array(dates_list, dtype="U10")
    # Strict monotonic ordering & gap audit
    dt_index = pd.to_datetime(dates_arr)
    assert dt_index.is_monotonic_increasing and dt_index.is_unique, "Dates not strictly ascending unique!"
    full_cal = pd.date_range(dt_index[0], dt_index[-1], freq="D")
    missing_cal_days = [str(d.date()) for d in full_cal.difference(dt_index)]

    series_meta = {
        "total_days": int(total_days),
        "start_date": str(dates_arr[0]),
        "end_date": str(dates_arr[-1]),
        "latest_2026_date": str(dates_arr[-1]),
        "missing_calendar_days": missing_cal_days,
        "icec_percent_scaled_years": icec_percent_scaled_years,
        "sst_missing_ocean_cells_filled_neg1p8": int(sst_ocean_missing_filled),
        "yearly_audit": yearly_audit,
    }
    return dates_arr, icec_all, sst_all, series_meta


def compute_train_doy_climatology(
    dates_arr: np.ndarray, icec_all: np.ndarray, ocean_mask_ml: np.ndarray
) -> Tuple[np.ndarray, dict]:
    """Compute leak-free DOY climatology (366, 96, 736) strictly from train <= 2022."""
    dt_idx = pd.to_datetime(dates_arr)
    train_mask = dt_idx.year.values <= config.TRAIN_END_YEAR
    doys = dt_idx.day_of_year.values

    clim = np.zeros((366, config.ML_H, config.ML_W), dtype=np.float32)
    counts = np.zeros(366, dtype=np.int32)
    for d in range(1, 367):
        sel = train_mask & (doys == d)
        c = int(sel.sum())
        counts[d - 1] = c
        if c > 0:
            clim[d - 1] = icec_all[sel].astype(np.float32).mean(axis=0)
        else:
            clim[d - 1] = clim[d - 2]

    clim[:, ~ocean_mask_ml] = 0.0
    clim = np.clip(clim, 0.0, 1.0).astype(np.float16)
    assert np.isfinite(clim).all(), "Non-finite values in icec_clim_train"

    clim_meta = {
        "strict_train_years": [config.TRAIN_START_YEAR, config.TRAIN_END_YEAR],
        "train_days_used": int(train_mask.sum()),
        "min_samples_per_doy": int(counts.min()),
        "max_samples_per_doy": int(counts.max()),
        "ocean_mean": round(float(clim[:, ocean_mask_ml].astype(np.float32).mean()), 4),
        "ocean_min": round(float(clim[:, ocean_mask_ml].min()), 4),
        "ocean_max": round(float(clim[:, ocean_mask_ml].max()), 4),
    }
    return clim, clim_meta


def compute_panstar_2026_stats(
    dates_arr: np.ndarray,
    icec_all: np.ndarray,
    sst_all: np.ndarray,
    chokepoint_names: np.ndarray,
    chokepoint_masks: np.ndarray,
) -> dict:
    """Compute observed 2026 Aug 22 - Oct 11 ice & SST statistics across all 6 chokepoints."""
    dep = str(config.PANSTAR_ACRO_VOYAGE["departure_date"])
    ret = str(config.PANSTAR_ACRO_VOYAGE["return_date"])
    win = (dates_arr >= dep) & (dates_arr <= ret)
    win_dates = dates_arr[win]
    assert len(win_dates) == 51, f"Expected 51 days in {dep}..{ret}, got {len(win_dates)}"

    # Sub-windows: outbound transit (Aug 22..Sep 15) vs late/return window (Sep 16..Oct 11)
    out_win = (dates_arr >= dep) & (dates_arr <= "2026-09-15")
    in_win = (dates_arr >= "2026-09-16") & (dates_arr <= ret)

    cp_stats: Dict[str, dict] = {}
    for idx, cname in enumerate(chokepoint_names.tolist()):
        m = chokepoint_masks[idx]
        sub_ice = icec_all[win][:, m].astype(np.float32)
        sub_sst = sst_all[win][:, m].astype(np.float32)

        daily_mean = sub_ice.mean(axis=1)
        daily_p90 = np.percentile(sub_ice, 90, axis=1)
        daily_max = sub_ice.max(axis=1)
        daily_frac15 = (sub_ice >= 0.15).mean(axis=1)
        daily_frac45 = (sub_ice >= 0.45).mean(axis=1)
        pk_i = int(np.argmax(daily_mean))

        out_mean = float(icec_all[out_win][:, m].astype(np.float32).mean())
        in_mean = float(icec_all[in_win][:, m].astype(np.float32).mean())

        cp_stats[cname] = {
            "ocean_cells": int(m.sum()),
            "window_mean_icec": round(float(daily_mean.mean()), 4),
            "daily_mean_min": round(float(daily_mean.min()), 4),
            "daily_mean_max": round(float(daily_mean.max()), 4),
            "peak_daily_mean_date": str(win_dates[pk_i]),
            "peak_day_p90_icec": round(float(daily_p90[pk_i]), 4),
            "peak_day_max_icec": round(float(daily_max[pk_i]), 4),
            "window_max_p90_icec": round(float(daily_p90.max()), 4),
            "window_max_cell_icec": round(float(daily_max.max()), 4),
            "mean_frac_ge_15pct": round(float(daily_frac15.mean()), 4),
            "max_frac_ge_15pct": round(float(daily_frac15.max()), 4),
            "max_frac_ge_45pct": round(float(daily_frac45.max()), 4),
            "outbound_aug22_sep15_mean_icec": round(out_mean, 4),
            "late_sep16_oct11_mean_icec": round(in_mean, 4),
            "window_mean_sst_c": round(float(sub_sst.mean()), 2),
            "window_min_sst_c": round(float(sub_sst.min()), 2),
            "window_max_sst_c": round(float(sub_sst.max()), 2),
        }

    return {
        "vessel": config.PANSTAR_ACRO_VOYAGE["vessel_name"],
        "departure_date": dep,
        "return_date": ret,
        "days_covered": int(len(win_dates)),
        "chokepoints": cp_stats,
    }


def load_busan_sst_series(dates_arr: np.ndarray) -> Tuple[np.ndarray, int]:
    """Load 2001-2026 daily Busan Strait (34.5-36.0N, 128.5-130.5E) mean SST."""
    box = config.SST_COMPARISON_EXTRA_BOXES["busan_strait"]
    with netCDF4.Dataset(config.LSMASK_PATH, "r") as mds:
        lat_f = np.asarray(mds.variables["lat"][:], dtype=np.float32)
        lon_f = np.asarray(mds.variables["lon"][:], dtype=np.float32)
        lsm_f = np.squeeze(np.asarray(mds.variables["lsmask"][:], dtype=np.float32)) > 0.5

    bi_full = np.where((lat_f >= float(box["lat_min"])) & (lat_f <= float(box["lat_max"])))[0]
    bj_full = np.where((lon_f >= float(box["lon_min"])) & (lon_f <= float(box["lon_max"])))[0]
    lat_ref = lat_f[bi_full]
    lon_ref = lon_f[bj_full]
    busan_ocean = lsm_f[np.ix_(bi_full, bj_full)]
    n_ocean = int(busan_ocean.sum())
    assert n_ocean > 0, "No ocean cells in Busan Strait box!"

    daily_means = []
    busan_dates = []
    for y in range(config.START_YEAR, config.END_YEAR + 1):
        p = config.RAW_DIR / f"sst_busan_{y}.nc"
        if not p.exists():
            raise FileNotFoundError(f"Missing Busan SST file: {p}")
        with netCDF4.Dataset(p, "r") as ds:
            t_var = ds.variables["time"]
            cal = getattr(t_var, "calendar", "standard")
            dts = [str(d)[:10] for d in netCDF4.num2date(t_var[:], t_var.units, calendar=cal)]
            lat = np.asarray(ds.variables["lat"][:], dtype=np.float32)
            lon = np.asarray(ds.variables["lon"][:], dtype=np.float32)
            li = np.where((lat >= float(box["lat_min"])) & (lat <= float(box["lat_max"])))[0]
            lj = np.where((lon >= float(box["lon_min"])) & (lon <= float(box["lon_max"])))[0]
            assert np.allclose(lat[li], lat_ref) and np.allclose(lon[lj], lon_ref), (
                f"Busan grid mismatch in {y}"
            )
            arr = np.ma.filled(
                ds.variables["sst"][:, li[0] : li[-1] + 1, lj[0] : lj[-1] + 1], np.nan
            ).astype(np.float32)
            arr = np.where((arr < -10.0) | (arr > 50.0), np.nan, arr)
            oc_vals = arr[:, busan_ocean]
            day_mean = np.nanmean(oc_vals, axis=1)
            assert np.isfinite(day_mean).all(), f"NaN in Busan daily SST for {y}"
            daily_means.append(day_mean.astype(np.float32))
            busan_dates.extend(dts)

    assert np.array_equal(np.array(busan_dates, dtype="U10"), dates_arr), (
        "Busan SST dates do not match Arctic ML dates!"
    )
    return np.concatenate(daily_means), n_ocean


def _fit_trend(years: np.ndarray, values: np.ndarray) -> dict:
    """Linear regression warming trend stats (degC/decade)."""
    res = linregress(years.astype(np.float64), values.astype(np.float64))
    early = float(np.mean(values[:5]))
    recent = float(np.mean(values[-5:]))
    return {
        "years_range": [int(years[0]), int(years[-1])],
        "n_years": int(len(years)),
        "slope_c_per_decade": round(float(res.slope * 10.0), 4),
        "std_err_c_per_decade": round(float(res.stderr * 10.0), 4),
        "intercept_c": round(float(res.intercept), 4),
        "r_squared": round(float(res.rvalue ** 2), 4),
        "r_value": round(float(res.rvalue), 4),
        "p_value": round(float(res.pvalue), 6),
        "early_5yr_mean_c": round(early, 3),
        "recent_5yr_mean_c": round(recent, 3),
        "delta_recent_minus_early_c": round(recent - early, 3),
    }


def _safe_corr(x: np.ndarray, y: np.ndarray) -> dict:
    """Compute Pearson & Spearman correlation safely (handles constant series)."""
    mask = np.isfinite(x) & np.isfinite(y)
    xv, yv = x[mask].astype(np.float64), y[mask].astype(np.float64)
    if len(xv) < 5 or float(np.std(xv)) < 1e-9 or float(np.std(yv)) < 1e-9:
        return {"n": int(len(xv)), "pearson_r": None, "pearson_p": None, "spearman_rho": None, "spearman_p": None}
    pr, pp = pearsonr(xv, yv)
    sr, sp = spearmanr(xv, yv)
    return {
        "n": int(len(xv)),
        "pearson_r": round(float(pr), 4),
        "pearson_p": round(float(pp), 6),
        "spearman_rho": round(float(sr), 4),
        "spearman_p": round(float(sp), 6),
    }


def compute_sst_comparison(
    dates_arr: np.ndarray,
    icec_all: np.ndarray,
    sst_all: np.ndarray,
    ml_static: dict,
    busan_daily_sst: np.ndarray,
    busan_ocean_cells: int,
) -> dict:
    """Build leak-free SST Comparative Analysis (Busan Strait vs Arctic NSR zones)."""
    dt_idx = pd.to_datetime(dates_arr)
    years_vec = dt_idx.year.values
    months_vec = dt_idx.month.values
    doys_vec = dt_idx.day_of_year.values
    train_mask = years_vec <= config.TRAIN_END_YEAR

    lat_ml = ml_static["lat_ml"]
    lon_ml = ml_static["lon_ml"]
    ocean_ml = ml_static["ocean_mask_ml"]
    nsr_mask = ml_static["nsr_corridor_mask"]
    cp_names = ml_static["chokepoint_names"].tolist()
    cp_masks = ml_static["chokepoint_masks"]

    ml_lat2d, ml_lon2d = np.meshgrid(lat_ml, lon_ml, indexing="ij")
    b_box = config.SST_COMPARISON_EXTRA_BOXES["barents_sea"]
    barents_mask = (
        ocean_ml
        & (ml_lat2d >= float(b_box["lat_min"]))
        & (ml_lat2d <= float(b_box["lat_max"]))
        & (ml_lon2d >= float(b_box["lon_min"]))
        & (ml_lon2d <= float(b_box["lon_max"]))
    )

    # Assemble daily SST (and ICEC for Arctic zones) for all 9 comparison zones
    zone_sst: Dict[str, np.ndarray] = {"busan_strait": busan_daily_sst.astype(np.float32)}
    zone_ice: Dict[str, np.ndarray | None] = {"busan_strait": None}
    zone_meta: Dict[str, dict] = {
        "busan_strait": {
            "label": str(config.SST_COMPARISON_EXTRA_BOXES["busan_strait"]["label"]),
            "bounds": {
                k: float(config.SST_COMPARISON_EXTRA_BOXES["busan_strait"][k])
                for k in ("lat_min", "lat_max", "lon_min", "lon_max")
            },
            "ocean_cells": int(busan_ocean_cells),
            "is_arctic": False,
        }
    }

    arctic_masks: List[Tuple[str, str, dict | None, np.ndarray]] = [
        (
            "barents_sea",
            str(b_box["label"]),
            {k: float(b_box[k]) for k in ("lat_min", "lat_max", "lon_min", "lon_max")},
            barents_mask,
        )
    ]
    for idx, cname in enumerate(cp_names):
        cbox = config.CHOKEPOINT_BOXES[cname]
        arctic_masks.append(
            (
                cname,
                str(cbox["label"]),
                {k: float(cbox[k]) for k in ("lat_min", "lat_max", "lon_min", "lon_max")},
                cp_masks[idx],
            )
        )
    arctic_masks.append(
        ("arctic_nsr_corridor", "Full Arctic NSR Shipping Corridor (ML Grid)", None, nsr_mask)
    )

    for zname, zlabel, zbounds, zmask in arctic_masks:
        zone_sst[zname] = sst_all[:, zmask].astype(np.float32).mean(axis=1)
        zone_ice[zname] = icec_all[:, zmask].astype(np.float32).mean(axis=1)
        zone_meta[zname] = {
            "label": zlabel,
            "bounds": zbounds,
            "ocean_cells": int(zmask.sum()),
            "is_arctic": True,
        }

    all_years = np.arange(config.START_YEAR, config.END_YEAR + 1, dtype=np.int32)
    full_years = np.arange(config.START_YEAR, config.END_YEAR, dtype=np.int32)  # 2001..2025 full 365/366d
    summer_mask = (months_vec >= 7) & (months_vec <= 10)  # Jul-Oct

    # Compute leak-free DOY SST & ICEC climatologies strictly from train (<= 2022)
    zone_sst_clim: Dict[str, np.ndarray] = {}
    zone_ice_clim: Dict[str, np.ndarray | None] = {}
    for zname, s_arr in zone_sst.items():
        clim_s = np.zeros(366, dtype=np.float32)
        for d in range(1, 367):
            sel = train_mask & (doys_vec == d)
            clim_s[d - 1] = float(s_arr[sel].mean()) if sel.any() else clim_s[d - 2]
        zone_sst_clim[zname] = clim_s

        if zone_ice[zname] is not None:
            i_arr = zone_ice[zname]
            clim_i = np.zeros(366, dtype=np.float32)
            for d in range(1, 367):
                sel = train_mask & (doys_vec == d)
                clim_i[d - 1] = float(i_arr[sel].mean()) if sel.any() else clim_i[d - 2]
            zone_ice_clim[zname] = clim_i
        else:
            zone_ice_clim[zname] = None

    # 1. Yearly Time Series & Long-term Warming Trends + Arctic Amplification Ratio
    yearly_ts: Dict[str, dict] = {"years": [int(y) for y in all_years], "zones": {}}
    warming_trends: Dict[str, dict] = {}

    for zname in zone_sst:
        s_arr = zone_sst[zname]
        s_anom = s_arr - zone_sst_clim[zname][doys_vec - 1]
        summer_sst_yr = np.array(
            [float(s_arr[(years_vec == y) & summer_mask].mean()) for y in all_years], dtype=np.float64
        )
        summer_anom_yr = np.array(
            [float(s_anom[(years_vec == y) & summer_mask].mean()) for y in all_years], dtype=np.float64
        )
        annual_sst_yr = np.array(
            [float(s_arr[years_vec == y].mean()) for y in all_years], dtype=np.float64
        )
        annual_sst_full = annual_sst_yr[:-1]  # 2001..2025 complete years

        ts_entry: Dict[str, object] = {
            "summer_jul_oct_sst_c": [round(float(v), 3) for v in summer_sst_yr],
            "summer_jul_oct_sst_anom_c": [round(float(v), 3) for v in summer_anom_yr],
            "annual_sst_c": [round(float(v), 3) for v in annual_sst_yr],
        }
        if zone_ice[zname] is not None:
            i_arr = zone_ice[zname]
            summer_ice_yr = [
                round(float(i_arr[(years_vec == y) & summer_mask].mean()), 4) for y in all_years
            ]
            sep_ice_yr = [
                round(float(i_arr[(years_vec == y) & (months_vec == 9)].mean()), 4) for y in all_years
            ]
            oct_ice_yr = [
                round(float(i_arr[(years_vec == y) & (months_vec == 10)].mean()), 4) for y in all_years
            ]
            ts_entry["summer_jul_oct_icec"] = summer_ice_yr
            ts_entry["sep_mean_icec"] = sep_ice_yr
            ts_entry["oct_mean_icec"] = oct_ice_yr
        yearly_ts["zones"][zname] = ts_entry

        warming_trends[zname] = {
            "summer_jul_oct_2001_2026": _fit_trend(all_years, summer_sst_yr),
            "annual_full_years_2001_2025": _fit_trend(full_years, annual_sst_full),
        }

    busan_summer_slope = warming_trends["busan_strait"]["summer_jul_oct_2001_2026"]["slope_c_per_decade"]
    busan_annual_slope = warming_trends["busan_strait"]["annual_full_years_2001_2025"]["slope_c_per_decade"]

    arctic_amp: Dict[str, dict] = {
        "reference_zone": "busan_strait",
        "busan_summer_jul_oct_slope_c_per_decade": busan_summer_slope,
        "busan_annual_2001_2025_slope_c_per_decade": busan_annual_slope,
        "by_zone": {},
    }
    for zname, zinfo in zone_meta.items():
        if not zinfo["is_arctic"]:
            continue
        zs_sum = warming_trends[zname]["summer_jul_oct_2001_2026"]["slope_c_per_decade"]
        zs_ann = warming_trends[zname]["annual_full_years_2001_2025"]["slope_c_per_decade"]
        arctic_amp["by_zone"][zname] = {
            "summer_jul_oct_slope_c_per_decade": zs_sum,
            "summer_amplification_ratio_vs_busan": (
                round(zs_sum / busan_summer_slope, 3) if abs(busan_summer_slope) > 1e-6 else None
            ),
            "annual_2001_2025_slope_c_per_decade": zs_ann,
            "annual_amplification_ratio_vs_busan": (
                round(zs_ann / busan_annual_slope, 3) if abs(busan_annual_slope) > 1e-6 else None
            ),
        }

    # 2. 2026 Panstar Acro Pilot Voyage Window (Aug 22 - Oct 11) SST vs Train Climatology (<=2022)
    dep = str(config.PANSTAR_ACRO_VOYAGE["departure_date"])
    ret = str(config.PANSTAR_ACRO_VOYAGE["return_date"])
    win = (dates_arr >= dep) & (dates_arr <= ret)
    win_dates = dates_arr[win].tolist()
    win_doys = doys_vec[win]

    panstar_sst_vs_clim: Dict[str, object] = {
        "departure_date": dep,
        "return_date": ret,
        "climatology_years": [config.TRAIN_START_YEAR, config.TRAIN_END_YEAR],
        "dates": win_dates,
        "zones": {},
    }
    for zname in zone_sst:
        s26 = zone_sst[zname][win]
        sclim = zone_sst_clim[zname][win_doys - 1]
        sanom = s26 - sclim
        entry: Dict[str, object] = {
            "mean_sst_2026_c": round(float(s26.mean()), 3),
            "mean_sst_clim_train_c": round(float(sclim.mean()), 3),
            "mean_sst_anom_c": round(float(sanom.mean()), 3),
            "min_sst_2026_c": round(float(s26.min()), 3),
            "max_sst_2026_c": round(float(s26.max()), 3),
            "min_sst_anom_c": round(float(sanom.min()), 3),
            "max_sst_anom_c": round(float(sanom.max()), 3),
            "daily_sst_2026_c": [round(float(v), 2) for v in s26],
            "daily_sst_clim_train_c": [round(float(v), 2) for v in sclim],
            "daily_sst_anom_c": [round(float(v), 2) for v in sanom],
        }
        if zone_ice[zname] is not None:
            i26 = zone_ice[zname][win]
            iclim = zone_ice_clim[zname][win_doys - 1]
            entry["mean_icec_2026"] = round(float(i26.mean()), 4)
            entry["mean_icec_clim_train"] = round(float(iclim.mean()), 4)
            entry["mean_icec_anom"] = round(float((i26 - iclim).mean()), 4)
            entry["daily_icec_2026"] = [round(float(v), 4) for v in i26]
            entry["daily_icec_clim_train"] = [round(float(v), 4) for v in iclim]
        panstar_sst_vs_clim["zones"][zname] = entry

    # 3. Thermal Threshold Analysis (SST vs ICEC Coupling) on NSR Corridor (May-Nov nav season)
    nav_season_train = train_mask & (months_vec >= 5) & (months_vec <= 11)
    # Sample every 2nd day in May-Nov train (still ~2,350 days * ~14k cells = ~33M pairs -> exact & fast)
    nav_idx = np.where(nav_season_train)[0][::2]
    sst_flat = sst_all[nav_idx][:, nsr_mask].astype(np.float32).ravel()
    ice_flat = icec_all[nav_idx][:, nsr_mask].astype(np.float32).ravel()

    bin_edges = [-1.85, -1.6, -1.2, -0.8, -0.4, 0.0, 0.5, 1.0, 2.0, 4.0, 6.0, 8.0, 25.0]
    thermal_bins = []
    for lo_b, hi_b in zip(bin_edges[:-1], bin_edges[1:]):
        bm = (sst_flat >= lo_b) & (sst_flat < hi_b)
        cnt = int(bm.sum())
        if cnt == 0:
            continue
        iv = ice_flat[bm]
        thermal_bins.append(
            {
                "sst_min_c": lo_b,
                "sst_max_c": hi_b,
                "label": f"[{lo_b:.1f}, {hi_b:.1f})°C" if hi_b < 20.0 else ">=8.0°C",
                "sample_count": cnt,
                "mean_icec": round(float(iv.mean()), 4),
                "median_icec": round(float(np.median(iv)), 4),
                "p90_icec": round(float(np.percentile(iv, 90)), 4),
                "prob_ice_ge_15pct": round(float((iv >= 0.15).mean()), 4),
                "prob_ice_ge_45pct": round(float((iv >= 0.45).mean()), 4),
            }
        )

    # Simultaneous & Lead-Lag SST-ICEC correlations
    simultaneous_corr: Dict[str, dict] = {}
    july_sst_to_sep_ice_corr: Dict[str, dict] = {}
    for zname, zinfo in zone_meta.items():
        if not zinfo["is_arctic"]:
            continue
        s_anom = zone_sst[zname] - zone_sst_clim[zname][doys_vec - 1]
        i_anom = zone_ice[zname] - zone_ice_clim[zname][doys_vec - 1]
        sel_tr = train_mask & summer_mask
        sel_all = summer_mask
        simultaneous_corr[zname] = {
            "summer_jul_oct_train_2001_2022": _safe_corr(s_anom[sel_tr], i_anom[sel_tr]),
            "summer_jul_oct_all_2001_2026": _safe_corr(s_anom[sel_all], i_anom[sel_all]),
        }

        # Interannual July SST anomaly -> September mean ICEC (predictive lead-lag)
        jul_sst_tr = np.array(
            [float(s_anom[(years_vec == y) & (months_vec == 7)].mean()) for y in range(config.TRAIN_START_YEAR, config.TRAIN_END_YEAR + 1)]
        )
        sep_ice_tr = np.array(
            [float(zone_ice[zname][(years_vec == y) & (months_vec == 9)].mean()) for y in range(config.TRAIN_START_YEAR, config.TRAIN_END_YEAR + 1)]
        )
        jul_sst_all = np.array(
            [float(s_anom[(years_vec == y) & (months_vec == 7)].mean()) for y in all_years]
        )
        sep_ice_all = np.array(
            [float(zone_ice[zname][(years_vec == y) & (months_vec == 9)].mean()) for y in all_years]
        )
        july_sst_to_sep_ice_corr[zname] = {
            "train_2001_2022": _safe_corr(jul_sst_tr, sep_ice_tr),
            "all_2001_2026": _safe_corr(jul_sst_all, sep_ice_all),
        }

    # Daily lag curve on NSR corridor (SST anomaly leading ICEC anomaly by 0..60 days, Jul-Oct)
    s_nsr_anom = zone_sst["arctic_nsr_corridor"] - zone_sst_clim["arctic_nsr_corridor"][doys_vec - 1]
    i_nsr_anom = zone_ice["arctic_nsr_corridor"] - zone_ice_clim["arctic_nsr_corridor"][doys_vec - 1]
    daily_lead_lag = []
    for lag in (0, 7, 14, 21, 30, 45, 60):
        # Align day t in summer_mask (train) with day t - lag
        idx_t = np.where(train_mask & summer_mask)[0]
        idx_t = idx_t[idx_t >= lag]
        c_tr = _safe_corr(s_nsr_anom[idx_t - lag], i_nsr_anom[idx_t])
        idx_all = np.where(summer_mask)[0]
        idx_all = idx_all[idx_all >= lag]
        c_all = _safe_corr(s_nsr_anom[idx_all - lag], i_nsr_anom[idx_all])
        daily_lead_lag.append(
            {
                "lag_days_sst_leads_icec": lag,
                "train_2001_2022": c_tr,
                "all_2001_2026": c_all,
            }
        )

    return {
        "description": (
            "SST Comparative Analysis (Busan Strait vs Arctic NSR Chokepoints & Barents Sea) "
            "computed strictly from NOAA OISST v2.1 (2001-2026) with leak-free climatology (<=2022)."
        ),
        "date_range": [str(dates_arr[0]), str(dates_arr[-1])],
        "climatology_split": f"{config.TRAIN_START_YEAR}-{config.TRAIN_END_YEAR}",
        "zones_metadata": zone_meta,
        "warming_trends": warming_trends,
        "arctic_amplification": arctic_amp,
        "panstar_2026_sst_vs_clim": panstar_sst_vs_clim,
        "thermal_threshold_analysis": {
            "domain": "arctic_nsr_corridor (May-Nov, train 2001-2022)",
            "sst_bins_vs_icec": thermal_bins,
            "simultaneous_daily_anomaly_corr": simultaneous_corr,
            "july_sst_anom_to_sep_icec_lead_lag": july_sst_to_sep_ice_corr,
            "nsr_corridor_daily_lead_lag_curve": daily_lead_lag,
        },
        "yearly_timeseries": yearly_ts,
    }


def verify_saved_artifacts() -> None:
    """Reload both .npz files with allow_pickle=False and verify Schema Lock."""
    t0 = time.time()
    with np.load(config.ROUTING_GRID_PATH, allow_pickle=False) as rt:
        expected_rt = {
            "lat_route",
            "lon_route",
            "ocean_mask_route",
            "ml_lat_offset",
            "ml_lon_offset",
            "opened_strait_cells",
        }
        assert set(rt.files) == expected_rt, f"routing_grid keys mismatch: {rt.files}"
        assert rt["lat_route"].shape == (192,) and rt["lat_route"].dtype == np.float32
        assert rt["lon_route"].shape == (784,) and rt["lon_route"].dtype == np.float32
        assert rt["ocean_mask_route"].shape == (192, 784) and rt["ocean_mask_route"].dtype == bool
        assert rt["ml_lat_offset"].dtype == np.int32 and int(rt["ml_lat_offset"]) == 96
        assert rt["ml_lon_offset"].dtype == np.int32 and int(rt["ml_lon_offset"]) == 48
        assert rt["opened_strait_cells"].dtype == np.int32 and rt["opened_strait_cells"].ndim == 2
        assert rt["opened_strait_cells"].shape[1] == 2

    with np.load(config.ARCTIC_ML_PATH, allow_pickle=False) as ml:
        expected_ml = {
            "dates",
            "lat_ml",
            "lon_ml",
            "ocean_mask_ml",
            "dist_to_coast_ml",
            "nsr_corridor_mask",
            "chokepoint_names",
            "chokepoint_masks",
            "icec",
            "sst",
            "icec_clim_train",
        }
        assert set(ml.files) == expected_ml, f"arctic_ml keys mismatch: {ml.files}"
        dates = ml["dates"]
        T = len(dates)
        assert dates.dtype.kind == "U"
        assert ml["lat_ml"].shape == (96,) and ml["lat_ml"].dtype == np.float32
        assert ml["lon_ml"].shape == (736,) and ml["lon_ml"].dtype == np.float32
        assert ml["ocean_mask_ml"].shape == (96, 736) and ml["ocean_mask_ml"].dtype == bool
        assert ml["dist_to_coast_ml"].shape == (96, 736) and ml["dist_to_coast_ml"].dtype == np.float32
        assert ml["nsr_corridor_mask"].shape == (96, 736) and ml["nsr_corridor_mask"].dtype == bool
        assert ml["chokepoint_names"].tolist() == config.CHOKEPOINT_NAMES
        assert ml["chokepoint_masks"].shape == (6, 96, 736) and ml["chokepoint_masks"].dtype == bool
        icec = ml["icec"]
        sst = ml["sst"]
        clim = ml["icec_clim_train"]
        assert icec.shape == (T, 96, 736) and icec.dtype == np.float16
        assert sst.shape == (T, 96, 736) and sst.dtype == np.float16
        assert clim.shape == (366, 96, 736) and clim.dtype == np.float16
        assert np.isfinite(icec).all() and np.isfinite(sst).all() and np.isfinite(clim).all()
        assert np.isfinite(ml["dist_to_coast_ml"]).all()
        assert float(icec.min()) >= 0.0 and float(icec.max()) <= 1.0
        assert float(clim.min()) >= 0.0 and float(clim.max()) <= 1.0
        ocean = ml["ocean_mask_ml"]
        assert (icec[:, ~ocean] == 0.0).all()
        assert (sst[:, ~ocean] == 0.0).all()
        assert (clim[:, ~ocean] == 0.0).all()
        assert (ml["dist_to_coast_ml"][~ocean] == 0.0).all()
    print(f"[VERIFY] Schema-Lock reload check PASSED (allow_pickle=False) in {time.time()-t0:.2f}s", flush=True)


def main() -> int:
    parser = argparse.ArgumentParser(description="Preprocess NOAA OISST v2.1 data for ArcticNav-Busan.")
    parser.add_argument(
        "--uncompressed",
        action="store_true",
        help="Save arctic_ml.npz uncompressed (faster load, larger disk)",
    )
    args = parser.parse_args()

    t_start = time.time()
    config.PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

    print("=== 1. Building Routing & ML Grids + BFS Connectivity Check ===", flush=True)
    routing_dict, ml_static, grid_meta = build_grids_and_masks()
    print(
        f"  Routing grid: {grid_meta['routing_shape']} ({grid_meta['routing_ocean_cells']} ocean) | "
        f"ML grid: {grid_meta['ml_shape']} ({grid_meta['ml_ocean_cells']} ocean)",
        flush=True,
    )
    print(
        f"  BFS Busan->Rotterdam: 4-conn={grid_meta['connectivity']['reachable_4conn']['Rotterdam']}, "
        f"8-conn={grid_meta['connectivity']['reachable_8conn']['Rotterdam']}, "
        f"8-conn path ~{grid_meta['connectivity']['busan_to_rotterdam_bfs8']['approx_distance_nm']} nm "
        f"(max lat {grid_meta['connectivity']['busan_to_rotterdam_bfs8']['max_lat_deg']}N)",
        flush=True,
    )

    print("\n=== 2. Loading & Validating 2001-2026 Daily NOAA OISST Series ===", flush=True)
    dates_arr, icec_all, sst_all, series_meta = load_yearly_series(
        ml_static["lat_ml"], ml_static["lon_ml"], ml_static["ocean_mask_ml"]
    )

    print("\n=== 3. Computing Leak-Free DOY Climatology (Train <= 2022) ===", flush=True)
    icec_clim_train, clim_meta = compute_train_doy_climatology(
        dates_arr, icec_all, ml_static["ocean_mask_ml"]
    )
    print(f"  DOY climatology: {clim_meta}", flush=True)

    # Split indices
    years_vec = pd.to_datetime(dates_arr).year.values
    split_defs = {
        "train": years_vec <= config.TRAIN_END_YEAR,
        "val": np.isin(years_vec, list(config.VAL_YEARS)),
        "test_2025": years_vec == config.TEST_2025_YEAR,
        "test_2026": years_vec == config.TEST_2026_YEAR,
    }
    splits_meta = {}
    for sname, smask in split_defs.items():
        idxs = np.where(smask)[0]
        ocean = ml_static["ocean_mask_ml"]
        ice_s = icec_all[smask][:, ocean].astype(np.float32)
        sst_s = sst_all[smask][:, ocean].astype(np.float32)
        splits_meta[sname] = {
            "start_date": str(dates_arr[idxs[0]]),
            "end_date": str(dates_arr[idxs[-1]]),
            "num_days": int(len(idxs)),
            "start_idx": int(idxs[0]),
            "end_idx_exclusive": int(idxs[-1] + 1),
            "icec_ocean_mean": round(float(ice_s.mean()), 4),
            "icec_ocean_max": round(float(ice_s.max()), 4),
            "sst_ocean_min": round(float(sst_s.min()), 2),
            "sst_ocean_mean": round(float(sst_s.mean()), 2),
            "sst_ocean_max": round(float(sst_s.max()), 2),
        }

    print("\n=== 4. Computing 2026 Panstar Acro Observed Chokepoint Stats ===", flush=True)
    panstar_stats = compute_panstar_2026_stats(
        dates_arr,
        icec_all,
        sst_all,
        ml_static["chokepoint_names"],
        ml_static["chokepoint_masks"],
    )
    for cname, cstat in panstar_stats["chokepoints"].items():
        print(
            f"  {cname:18s}: mean={cstat['window_mean_icec']:.4f}, "
            f"max_daily_mean={cstat['daily_mean_max']:.4f} ({cstat['peak_daily_mean_date']}), "
            f"max_p90={cstat['window_max_p90_icec']:.4f}, max_cell={cstat['window_max_cell_icec']:.4f}, "
            f"max_frac>=15%={cstat['max_frac_ge_15pct']:.3f}",
            flush=True,
        )

    print("\n=== 4b. Computing SST Comparative Analysis (Busan Strait vs Arctic NSR) ===", flush=True)
    busan_daily_sst, busan_ocean_cells = load_busan_sst_series(dates_arr)
    sst_comparison = compute_sst_comparison(
        dates_arr, icec_all, sst_all, ml_static, busan_daily_sst, busan_ocean_cells
    )
    amp_corridor = sst_comparison["arctic_amplification"]["by_zone"]["arctic_nsr_corridor"]
    print(
        f"  Busan Strait ({busan_ocean_cells} ocean cells) summer trend: "
        f"{sst_comparison['arctic_amplification']['busan_summer_jul_oct_slope_c_per_decade']:+.3f} C/dec | "
        f"NSR Corridor summer trend: {amp_corridor['summer_jul_oct_slope_c_per_decade']:+.3f} C/dec "
        f"(Arctic Amplification Ratio = {amp_corridor['summer_amplification_ratio_vs_busan']}x)",
        flush=True,
    )
    config.SST_COMPARISON_PATH.write_text(
        json.dumps(sst_comparison, indent=2), encoding="utf-8"
    )
    print(
        f"  Saved {config.SST_COMPARISON_PATH.name} "
        f"({config.SST_COMPARISON_PATH.stat().st_size / 1e3:.1f} KB)",
        flush=True,
    )

    print("\n=== 5. Saving Processed Artifacts ===", flush=True)
    np.savez(config.ROUTING_GRID_PATH, **routing_dict)
    print(
        f"  Saved {config.ROUTING_GRID_PATH.name} "
        f"({config.ROUTING_GRID_PATH.stat().st_size / 1e6:.2f} MB)",
        flush=True,
    )

    t_save = time.time()
    save_fn = np.savez if args.uncompressed else np.savez_compressed
    save_fn(
        config.ARCTIC_ML_PATH,
        dates=dates_arr,
        lat_ml=ml_static["lat_ml"],
        lon_ml=ml_static["lon_ml"],
        ocean_mask_ml=ml_static["ocean_mask_ml"],
        dist_to_coast_ml=ml_static["dist_to_coast_ml"],
        nsr_corridor_mask=ml_static["nsr_corridor_mask"],
        chokepoint_names=ml_static["chokepoint_names"],
        chokepoint_masks=ml_static["chokepoint_masks"],
        icec=icec_all,
        sst=sst_all,
        icec_clim_train=icec_clim_train,
    )
    print(
        f"  Saved {config.ARCTIC_ML_PATH.name} "
        f"({config.ARCTIC_ML_PATH.stat().st_size / 1e6:.2f} MB) in {time.time()-t_save:.1f}s",
        flush=True,
    )

    # Overall value stats (ocean cells only for physical min/max/mean)
    ocean = ml_static["ocean_mask_ml"]
    ice_ocean_min = float(icec_all[:, ocean].min())
    ice_ocean_max = float(icec_all[:, ocean].max())
    ice_ocean_mean = float(icec_all[:, ocean].astype(np.float32).mean())
    sst_ocean_min = float(sst_all[:, ocean].min())
    sst_ocean_max = float(sst_all[:, ocean].max())
    sst_ocean_mean = float(sst_all[:, ocean].astype(np.float32).mean())

    meta = {
        "project": "ArcticNav-Busan",
        "source": "NOAA PSL THREDDS OISST v2.1 High-Resolution (0.25 deg)",
        "catalog_url": config.THREDDS_CATALOG_URL,
        "resolution_deg": config.GRID_RES_DEG,
        "date_range": [series_meta["start_date"], series_meta["end_date"]],
        "latest_2026_date": series_meta["latest_2026_date"],
        "total_days": series_meta["total_days"],
        "missing_calendar_days": series_meta["missing_calendar_days"],
        "splits": splits_meta,
        "grids": grid_meta,
        "value_stats": {
            "icec": {
                "stored_dtype": "float16",
                "units": "fraction [0.0, 1.0]",
                "land_value": 0.0,
                "ice_free_ocean_value": 0.0,
                "nan_count": 0,
                "raw_metadata_unit_note": (
                    "NOAA OISST v2.1 NetCDF declares units='percent' but valid_range=[0.0, 1.0]; "
                    "values are already fractional [0, 1] with missing_value over ice-free ocean and land."
                ),
                "percent_scaled_years": series_meta["icec_percent_scaled_years"],
                "ocean_min": round(ice_ocean_min, 4),
                "ocean_max": round(ice_ocean_max, 4),
                "ocean_mean": round(ice_ocean_mean, 4),
            },
            "sst": {
                "stored_dtype": "float16",
                "units": "degC",
                "land_value": 0.0,
                "missing_ocean_fill_value": -1.8,
                "missing_ocean_cells_filled": series_meta["sst_missing_ocean_cells_filled_neg1p8"],
                "nan_count": 0,
                "ocean_min": round(sst_ocean_min, 2),
                "ocean_max": round(sst_ocean_max, 2),
                "ocean_mean": round(sst_ocean_mean, 2),
            },
            "icec_clim_train": clim_meta,
        },
        "panstar_acro_2026_observed": panstar_stats,
        "yearly_audit": series_meta["yearly_audit"],
        "artifact_sizes_mb": {
            "arctic_ml.npz": round(config.ARCTIC_ML_PATH.stat().st_size / 1e6, 2),
            "routing_grid.npz": round(config.ROUTING_GRID_PATH.stat().st_size / 1e6, 2),
            "sst_comparison.json": round(config.SST_COMPARISON_PATH.stat().st_size / 1e6, 3),
        },
    }
    config.DATASET_META_PATH.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"  Saved {config.DATASET_META_PATH.name}", flush=True)

    print("\n=== 6. Verifying Saved Artifacts (allow_pickle=False) ===", flush=True)
    verify_saved_artifacts()
    print(f"\nALL DONE in {time.time() - t_start:.1f}s!", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
