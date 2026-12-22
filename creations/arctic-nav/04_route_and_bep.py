"""Physics-Based 3D Time-Dependent Arctic Router, Multi-Year Window & BEP Pipeline.

Implements:
1. True spherical Haversine 16-connected routing graph on the 0.25-deg (192x784)
   Busan <-> Rotterdam grid with strict zero-land-crossing / zero-corner-cutting
   constraints and exact admissible open-water maritime heuristics.
2. Polar Class Arc4 (Panstar Acro 2,700 TEU) speed-ice degradation, Polar Code
   fuel switching (MGO >= 60N vs VLSFO < 60N), CO2, and Arctic Black Carbon physics.
3. Time-dependent 3D (row, col, elapsed_day) A* & causal rolling-horizon simulation
   comparing 4 NSR strategies (static_departure, ai_dynamic_safe, ai_eco_routing,
   oracle_hindsight) plus Suez Canal and Cape of Good Hope baselines.
4. Multi-year (2001-2026) NSR navigable window & 6-chokepoint bottleneck calendar,
   2030 regular summer schedule recommendation, and Aug 22, 2026 post-hoc verdict.
5. Full BEP & Busan Port Economics integration via `bep_model.py`.

Usage:
    python 04_route_and_bep.py --unit-test   # Self-contained verification (no .npz needed)
    python 04_route_and_bep.py               # Full production run on real NOAA + GPU outputs
"""

from __future__ import annotations

import argparse
import datetime as dt
import heapq
import json
import math
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy import ndimage
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra

import bep_model

# Optional import of project config
try:
    import config as cfg
except ImportError:
    cfg = None  # type: ignore

PROJECT_DIR = Path(cfg.PROJECT_DIR) if cfg is not None else Path(__file__).resolve().parent
DATA_PROCESSED_DIR = Path(cfg.PROCESSED_DIR) if cfg is not None else PROJECT_DIR / "data" / "processed"
OUTPUTS_DIR = PROJECT_DIR / "outputs"

# ---------------------------------------------------------------------------
# Physical Constants (Panstar Acro Class: 2,700 TEU, Arc4/PC6-like)
# ---------------------------------------------------------------------------
EARTH_RADIUS_KM = 6371.0088
KM_PER_NM = 1.852
NM_PER_KM = 1.0 / KM_PER_NM

V_MAX_KN = 16.0  # Open-water service speed (29.63 km/h ~ 711.2 km/day = 384 NM/day)
BASE_FUEL_T_PER_DAY = 55.0  # Open-water fuel burn at 16.0 kn for 2,700 TEU Arc4
BASE_FUEL_T_PER_NM = BASE_FUEL_T_PER_DAY / (V_MAX_KN * 24.0)  # 0.143229 t/NM

POLAR_LAT_THRESHOLD = 60.0  # IMO Polar Code / Arctic MGO boundary
CO2_MGO = 3.206             # t CO2 / t MGO
CO2_VLSFO = 3.114           # t CO2 / t VLSFO
BC_BASE_MGO_KG_PER_T = 0.18
BC_BASE_VLSFO_KG_PER_T = 0.35

MGO_PRICE_USD = 820.0
VLSFO_PRICE_USD = 580.0
ECO_CO2_SHADOW_USD = 120.0   # Shadow CO2 price in eco-routing objective
ECO_BC_ARCTIC_USD_PER_KG = 450.0  # Radiative forcing weight for Arctic Black Carbon
MIN_ECO_COST_PER_NM = BASE_FUEL_T_PER_NM * (VLSFO_PRICE_USD + CO2_VLSFO * ECO_CO2_SHADOW_USD)

SOLO_ARC4_BLOCK_ICEC = 0.65
REPLAN_INTERVAL_DAYS = 7.0

# 16-connected moves: 4 cardinal + 4 diagonal + 8 knight moves
DIRS_16: List[Tuple[int, int]] = [
    (-1, 0), (1, 0), (0, -1), (0, 1),
    (-1, -1), (-1, 1), (1, -1), (1, 1),
    (-2, -1), (-2, 1), (2, -1), (2, 1),
    (-1, -2), (-1, 2), (1, -2), (1, 2),
]

# Polar Sensitive Ecological Zones (lat_min, lat_max, lon_min, lon_max, name)
POLAR_SENSITIVE_ZONES: List[Tuple[float, float, float, float, str]] = [
    (70.5, 72.3, 177.0, 183.0, "Wrangel Island UNESCO Reserve"),
    (78.0, 81.5, 90.0, 107.0, "Severnaya Zemlya Arctic Sanctuary"),
    (72.0, 76.2, 134.0, 150.0, "New Siberian / Lena Delta Polynya Habitat"),
    (75.5, 81.5, 48.0, 70.0, "Novaya Zemlya / Franz Josef Marine Sanctuary"),
]


# ---------------------------------------------------------------------------
# Vessel Speed-Ice, Fuel & Black Carbon Physics + Fast LUTs
# ---------------------------------------------------------------------------
def speed_knots_from_ice(icec: float, allow_emergency: bool = False) -> float:
    """Arc4 / PC6-like container vessel speed degradation curve v(icec) in knots."""
    c = float(icec)
    if c < 0.05:
        return 16.0
    if c < 0.15:
        return 16.0 - 2.0 * ((c - 0.05) / 0.10)
    if c < 0.40:
        return 14.0 - 4.5 * ((c - 0.15) / 0.25)
    if c < 0.65:
        return 9.5 - 5.0 * ((c - 0.40) / 0.25)
    if not allow_emergency:
        return 0.0
    if c < 0.85:
        return 4.5 - 3.0 * ((c - 0.65) / 0.20)
    return 1.2


def fuel_intensity_mult(icec: float) -> float:
    """Fuel consumption per NM multiplier due to sea-ice resistance."""
    c = float(icec)
    if c < 0.05:
        return 1.00
    if c < 0.15:
        return 1.00 + 0.15 * ((c - 0.05) / 0.10)
    if c < 0.40:
        return 1.15 + 0.30 * ((c - 0.15) / 0.25)  # 1.15 -> 1.45
    if c < 0.65:
        return 1.60 + 0.70 * ((c - 0.40) / 0.25)  # 1.60 -> 2.30
    return 2.30 + 1.10 * min(1.0, (c - 0.65) / 0.35)


def bc_intensity_mult(icec: float) -> float:
    """Arctic Black Carbon emission multiplier under ice-breaking transient engine load."""
    c = float(icec)
    if c < 0.05:
        return 1.0
    if c < 0.15:
        return 1.0 + 1.0 * ((c - 0.05) / 0.10)     # 1.0 -> 2.0
    if c < 0.40:
        return 2.0 + 1.5 * ((c - 0.15) / 0.25)     # 2.0 -> 3.5
    if c < 0.65:
        return 5.0                                 # Heavy ice / escort regime x5.0
    return 6.5


# Precomputed 1001-entry Python list LUTs for O(1) inner-loop A* speed
_LUT_N = 1000
_SPEED_STRICT_LUT: List[float] = [speed_knots_from_ice(i / _LUT_N, allow_emergency=False) for i in range(_LUT_N + 1)]
_SPEED_EMERG_LUT: List[float] = [speed_knots_from_ice(i / _LUT_N, allow_emergency=True) for i in range(_LUT_N + 1)]
_FUEL_MULT_LUT: List[float] = [fuel_intensity_mult(i / _LUT_N) for i in range(_LUT_N + 1)]
_BC_MULT_LUT: List[float] = [bc_intensity_mult(i / _LUT_N) for i in range(_LUT_N + 1)]


# ---------------------------------------------------------------------------
# True Spherical Haversine Routing Graph (Strict Zero Land-Crossing)
# ---------------------------------------------------------------------------
def _intermediate_offsets(dr: int, dc: int) -> List[Tuple[int, int]]:
    """Return all intermediate cells that must be ocean so move (dr, dc) never cuts land."""
    adr, adc = abs(dr), abs(dc)
    if adr + adc == 1:
        return []
    if adr == 1 and adc == 1:
        return [(dr, 0), (0, dc)]
    if adr == 2 and adc == 1:
        sr = 1 if dr > 0 else -1
        return [(sr, 0), (sr, dc), (dr, 0), (0, dc)]
    if adr == 1 and adc == 2:
        sc = 1 if dc > 0 else -1
        return [(0, sc), (dr, sc), (dr, 0), (0, dc)]
    raise ValueError(f"Unsupported move offset: {(dr, dc)}")


class ArcticRoutingGraph:
    """Pre-validated spherical 16-connected ocean routing graph on (H, W) lat-lon grid."""

    def __init__(
        self,
        lat_route: np.ndarray,
        lon_route: np.ndarray,
        ocean_mask_route: np.ndarray,
        ml_lat_offset: int,
        ml_lon_offset: int,
        ml_shape: Tuple[int, int] = (96, 736),
    ) -> None:
        self.lat = np.asarray(lat_route, dtype=np.float64)
        self.lon = np.asarray(lon_route, dtype=np.float64)
        self.ocean = np.asarray(ocean_mask_route, dtype=bool)
        self.H, self.W = self.ocean.shape
        self.N = self.H * self.W
        self.ml_lat_offset = int(ml_lat_offset)
        self.ml_lon_offset = int(ml_lon_offset)
        self.ml_H, self.ml_W = int(ml_shape[0]), int(ml_shape[1])

        # Precompute polar sensitive zone mask on full routing grid
        lat2d = self.lat[:, None]
        lon2d = self.lon[None, :]
        sanc = np.zeros((self.H, self.W), dtype=bool)
        for la1, la2, lo1, lo2, _ in POLAR_SENSITIVE_ZONES:
            sanc |= (lat2d >= la1) & (lat2d <= la2) & (lon2d >= lo1) & (lon2d <= lo2)
        self.sensitive_mask = sanc & self.ocean
        self.sensitive_flat = self.sensitive_mask.ravel().tolist()

        # Precompute mapping from full routing node u -> ML flat index (or -1 outside ML box)
        r_idx = np.arange(self.H, dtype=np.int32)[:, None] - self.ml_lat_offset
        c_idx = np.arange(self.W, dtype=np.int32)[None, :] - self.ml_lon_offset
        in_ml = (r_idx >= 0) & (r_idx < self.ml_H) & (c_idx >= 0) & (c_idx < self.ml_W)
        node_to_ml = np.where(in_ml, r_idx * self.ml_W + c_idx, -1).astype(np.int32)
        self.node_to_ml: List[int] = node_to_ml.ravel().tolist()

        # Build CSR + fast Python list adjacency arrays using vectorized NumPy
        self._build_graph()
        self._heuristic_cache: Dict[int, List[float]] = {}

    def _build_graph(self) -> None:
        H, W = self.H, self.W
        ocean = self.ocean
        lat_rad = np.radians(self.lat)
        dlon_base = float(np.median(np.diff(self.lon)))

        src_parts: List[np.ndarray] = []
        dst_parts: List[np.ndarray] = []
        nm_parts: List[np.ndarray] = []
        km_parts: List[np.ndarray] = []
        polar_parts: List[np.ndarray] = []

        for dr, dc in DIRS_16:
            r0 = max(0, -dr)
            r1 = min(H, H - dr)
            c0 = max(0, -dc)
            c1 = min(W, W - dc)
            valid = ocean[r0:r1, c0:c1] & ocean[r0 + dr : r1 + dr, c0 + dc : c1 + dc]
            for ir, ic in _intermediate_offsets(dr, dc):
                valid = valid & ocean[r0 + ir : r1 + ir, c0 + ic : c1 + ic]

            rr_rel, cc_rel = np.nonzero(valid)
            if rr_rel.size == 0:
                continue
            rr = rr_rel + r0
            cc = cc_rel + c0
            nr = rr + dr
            nc = cc + dc

            # Exact spherical Haversine distance per edge
            p1 = lat_rad[rr]
            p2 = lat_rad[nr]
            dp = p2 - p1
            dl = np.radians(self.lon[nc] - self.lon[cc])
            a = np.sin(dp * 0.5) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(dl * 0.5) ** 2
            dkm = 2.0 * EARTH_RADIUS_KM * np.arcsin(np.minimum(1.0, np.sqrt(np.maximum(0.0, a))))
            dnm = dkm * NM_PER_KM
            mid_lat = 0.5 * (self.lat[rr] + self.lat[nr])
            is_polar = mid_lat >= POLAR_LAT_THRESHOLD

            src_parts.append((rr * W + cc).astype(np.int32))
            dst_parts.append((nr * W + nc).astype(np.int32))
            nm_parts.append(dnm.astype(np.float32))
            km_parts.append(dkm.astype(np.float32))
            polar_parts.append(is_polar)

        src = np.concatenate(src_parts)
        dst = np.concatenate(dst_parts)
        dnm = np.concatenate(nm_parts)
        dkm = np.concatenate(km_parts)
        dpol = np.concatenate(polar_parts)

        # Sort by src to construct compact CSR
        order = np.argsort(src, kind="mergesort")
        src = src[order]
        dst = dst[order]
        dnm = dnm[order]
        dkm = dkm[order]
        dpol = dpol[order]

        indptr = np.zeros(self.N + 1, dtype=np.int32)
        np.add.at(indptr[1:], src, 1)
        np.cumsum(indptr, out=indptr)

        self.csr_nm = csr_matrix((dnm.astype(np.float64), dst, indptr), shape=(self.N, self.N))
        # Plain Python lists for ultra-fast inner A* loops
        self.indptr: List[int] = indptr.tolist()
        self.indices: List[int] = dst.tolist()
        self.edge_nm: List[float] = dnm.astype(float).tolist()
        self.edge_km: List[float] = dkm.astype(float).tolist()
        self.edge_polar: List[bool] = dpol.tolist()
        self.num_edges = int(dst.size)
        self._dlon_base = dlon_base

    def snap_to_ocean(self, lat_deg: float, lon_deg: float) -> Tuple[int, int, int]:
        """Snap geographic (lat, lon) to nearest valid ocean cell connected to main sea."""
        r0 = int(np.argmin(np.abs(self.lat - lat_deg)))
        c0 = int(np.argmin(np.abs(self.lon - lon_deg)))
        if self.ocean[r0, c0] and self.indptr[r0 * self.W + c0 + 1] > self.indptr[r0 * self.W + c0]:
            return r0, c0, r0 * self.W + c0
        best: Optional[Tuple[float, int, int]] = None
        for radius in (4, 8, 16):
            for dr in range(-radius, radius + 1):
                nr = r0 + dr
                if nr < 0 or nr >= self.H:
                    continue
                for dc in range(-radius, radius + 1):
                    nc = c0 + dc
                    if nc < 0 or nc >= self.W or not self.ocean[nr, nc]:
                        continue
                    u = nr * self.W + nc
                    if self.indptr[u + 1] <= self.indptr[u]:
                        continue
                    d = bep_model.haversine_km(lat_deg, lon_deg, float(self.lat[nr]), float(self.lon[nc]))
                    if best is None or d < best[0]:
                        best = (d, nr, nc)
            if best is not None:
                return best[1], best[2], best[1] * self.W + best[2]
        raise RuntimeError(f"No ocean cell found near ({lat_deg}, {lon_deg})")

    def get_open_water_heuristic_nm(self, goal_node: int) -> List[float]:
        """Exact consistent admissible maritime distance-to-goal (NM) via C Dijkstra."""
        if goal_node not in self._heuristic_cache:
            dist_nm = dijkstra(self.csr_nm, directed=False, indices=goal_node)
            self._heuristic_cache[goal_node] = dist_nm.tolist()
        return self._heuristic_cache[goal_node]

    def embed_ml_field(self, field_ml: np.ndarray) -> np.ndarray:
        """Embed a (96, 736) ML field into the (192, 784) routing grid (0.0 outside)."""
        full = np.zeros((self.H, self.W), dtype=np.float32)
        arr = np.nan_to_num(np.asarray(field_ml, dtype=np.float32), nan=0.0, posinf=1.0, neginf=0.0)
        np.clip(arr, 0.0, 1.0, out=arr)
        r0 = self.ml_lat_offset
        c0 = self.ml_lon_offset
        h, w = arr.shape
        full[r0 : r0 + h, c0 : c0 + w] = arr
        return full

    def ml_cube_to_views(self, cube_ml: np.ndarray) -> List[Any]:
        """Zero-copy C-contiguous float32 memoryviews per day for O(1) A* lookups."""
        arr = np.ascontiguousarray(cube_ml, dtype=np.float32)
        return [memoryview(arr[d].ravel()) for d in range(arr.shape[0])]

    def edge_lookup(self, u: int, v: int) -> Tuple[float, float, bool]:
        """Return (dist_nm, dist_km, is_polar) for an existing directed edge u -> v."""
        for k in range(self.indptr[u], self.indptr[u + 1]):
            if self.indices[k] == v:
                return self.edge_nm[k], self.edge_km[k], self.edge_polar[k]
        # Fallback Haversine if called externally
        r1, c1 = divmod(u, self.W)
        r2, c2 = divmod(v, self.W)
        dkm = bep_model.haversine_km(float(self.lat[r1]), float(self.lon[c1]), float(self.lat[r2]), float(self.lon[c2]))
        return dkm * NM_PER_KM, dkm, (0.5 * (self.lat[r1] + self.lat[r2]) >= POLAR_LAT_THRESHOLD)


def verify_path_no_land_crossing(
    path_nodes: Sequence[int],
    ocean_mask: np.ndarray,
) -> Dict[str, Any]:
    """Strictly verify zero land cells & zero corner-cut crossings along a node path."""
    H, W = ocean_mask.shape
    land_cells = 0
    corner_cuts = 0
    subpoint_hits = 0

    for idx, u in enumerate(path_nodes):
        r, c = divmod(u, W)
        if not ocean_mask[r, c]:
            land_cells += 1
        if idx > 0:
            pr, pc = divmod(path_nodes[idx - 1], W)
            dr, dc = r - pr, c - pc
            if (dr, dc) in DIRS_16:
                for ir, ic in _intermediate_offsets(dr, dc):
                    if not ocean_mask[pr + ir, pc + ic]:
                        corner_cuts += 1
            for s in range(1, 10):
                t = s / 10.0
                sr = int(round(pr + dr * t))
                sc = int(round(pc + dc * t))
                if 0 <= sr < H and 0 <= sc < W and not ocean_mask[sr, sc]:
                    subpoint_hits += 1

    total_violations = land_cells + corner_cuts + subpoint_hits
    return {
        "valid": total_violations == 0,
        "land_cells": land_cells,
        "corner_cuts": corner_cuts,
        "subpoint_hits": subpoint_hits,
        "total_violations": total_violations,
    }


# ---------------------------------------------------------------------------
# Time-Dependent 3D A* Core Planner
# ---------------------------------------------------------------------------
def astar_time_dependent(
    graph: ArcticRoutingGraph,
    start_node: int,
    goal_node: int,
    ice_cube_views: List[Any],
    std_cube_views: Optional[List[Any]] = None,
    prob40_cube_views: Optional[List[Any]] = None,
    start_day_offset: float = 0.0,
    mode: str = "time",  # "time", "risk", "eco"
    alpha_std: float = 2.0,
    beta_prob40: float = 1.5,
    std_ice_buffer: float = 0.5,
    prob40_block_thresh: float = 0.78,
    allow_heavy_ice_fallback: bool = False,
) -> Optional[List[int]]:
    """Fast time-dependent 3D (row, col, elapsed_day) A* using zero-copy ML memoryviews."""
    h_nm = graph.get_open_water_heuristic_nm(goal_node)
    if not math.isfinite(h_nm[start_node]):
        return None

    indptr = graph.indptr
    indices = graph.indices
    edge_nm = graph.edge_nm
    edge_polar = graph.edge_polar
    sanc_flat = graph.sensitive_flat
    node_to_ml = graph.node_to_ml

    n_days = len(ice_cube_views)
    max_d_idx = n_days - 1
    speed_lut = _SPEED_EMERG_LUT if allow_heavy_ice_fallback else _SPEED_STRICT_LUT
    fuel_lut = _FUEL_MULT_LUT
    bc_lut = _BC_MULT_LUT
    block_ice = 1.01 if allow_heavy_ice_fallback else SOLO_ARC4_BLOCK_ICEC

    if mode == "eco":
        h_scale = MIN_ECO_COST_PER_NM
    else:
        h_scale = 1.0 / (V_MAX_KN * 24.0)

    INF = float("inf")
    N = graph.N
    best_g = [INF] * N
    parent = [-1] * N
    best_g[start_node] = 0.0

    # Heap tuple: (f_score, g_cost, elapsed_day, node)
    heap: List[Tuple[float, float, float, int]] = [
        (h_nm[start_node] * h_scale, 0.0, float(start_day_offset), start_node)
    ]

    heappop = heapq.heappop
    heappush = heapq.heappush

    use_risk = (std_cube_views is not None and prob40_cube_views is not None)
    is_eco = (mode == "eco")
    is_risk = (mode == "risk")

    while heap:
        _, g_u, t_u, u = heappop(heap)
        if g_u > best_g[u]:
            continue
        if u == goal_node:
            path: List[int] = []
            cur = goal_node
            while cur != -1:
                path.append(cur)
                cur = parent[cur]
            path.reverse()
            return path

        d_idx = int(t_u)
        if d_idx < 0:
            d_idx = 0
        elif d_idx > max_d_idx:
            d_idx = max_d_idx

        ice_day = ice_cube_views[d_idx]
        std_day = std_cube_views[d_idx] if use_risk else None
        p40_day = prob40_cube_views[d_idx] if use_risk else None

        ml_u = node_to_ml[u]
        ice_u = ice_day[ml_u] if ml_u >= 0 else 0.0
        start_k = indptr[u]
        end_k = indptr[u + 1]

        for k in range(start_k, end_k):
            v = indices[k]
            ml_v = node_to_ml[v]
            if ml_v >= 0:
                c_raw = 0.5 * (ice_u + ice_day[ml_v])
                if use_risk:
                    s_val = std_day[ml_v]  # type: ignore[index]
                    p40_val = p40_day[ml_v]  # type: ignore[index]
                    if not allow_heavy_ice_fallback and p40_val >= prob40_block_thresh:
                        continue
                    c_eff = c_raw + std_ice_buffer * s_val
                    if c_eff > 1.0:
                        c_eff = 1.0
                else:
                    s_val = 0.0
                    p40_val = 0.0
                    c_eff = c_raw
            else:
                c_eff = 0.5 * ice_u if ml_u >= 0 else 0.0
                s_val = 0.0
                p40_val = 0.0

            if c_eff >= block_ice:
                continue

            lut_i = int(c_eff * _LUT_N)
            spd = speed_lut[lut_i]
            if spd <= 0.0:
                continue

            d_nm = edge_nm[k]
            dt_days = d_nm / (spd * 24.0)

            if is_eco:
                f_t = d_nm * BASE_FUEL_T_PER_NM * fuel_lut[lut_i]
                if edge_polar[k]:
                    bc_kg = f_t * BC_BASE_MGO_KG_PER_T * bc_lut[lut_i]
                    step_cost = f_t * (MGO_PRICE_USD + CO2_MGO * ECO_CO2_SHADOW_USD) + bc_kg * ECO_BC_ARCTIC_USD_PER_KG
                else:
                    step_cost = f_t * (VLSFO_PRICE_USD + CO2_VLSFO * ECO_CO2_SHADOW_USD)
                if sanc_flat[v]:
                    step_cost *= 1.35 if c_eff > 0.05 else 1.15
                if use_risk:
                    step_cost *= (1.0 + 1.4 * s_val + 1.2 * p40_val)
            elif is_risk:
                step_cost = dt_days * (1.0 + alpha_std * s_val + beta_prob40 * p40_val)
            else:
                step_cost = dt_days

            ng = g_u + step_cost
            if ng < best_g[v]:
                best_g[v] = ng
                parent[v] = u
                heappush(heap, (ng + h_nm[v] * h_scale, ng, t_u + dt_days, v))

    return None


# ---------------------------------------------------------------------------
# Causal Multi-Horizon Forecast Cube Builder (Zero Future Leakage!)
# ---------------------------------------------------------------------------
def _decode_str(x: Any) -> str:
    """Safely decode numpy bytes/str scalar to plain Python str."""
    if isinstance(x, (bytes, np.bytes_)):
        return x.decode("utf-8")
    return str(x)


class ForecastProvider:
    """Strictly causal access to observations (<= t_now) and GPU forecasts (issue <= t_now)."""

    def __init__(
        self,
        actual_dates: Sequence[str],
        actual_icec: np.ndarray,
        issue_dates: Sequence[str],
        horizons: Sequence[int],
        pred_mean: np.ndarray,
        pred_std: np.ndarray,
        prob_40: np.ndarray,
    ) -> None:
        self.actual_dates = [_decode_str(d)[:10] for d in actual_dates]
        self.actual_date_to_idx = {d: i for i, d in enumerate(self.actual_dates)}
        self.actual_icec = actual_icec  # (N, 96, 736) float16/float32

        self.issue_dates = [_decode_str(d)[:10] for d in issue_dates]
        self.issue_dt = [dt.date.fromisoformat(d) for d in self.issue_dates]
        self.horizons = [int(h) for h in horizons]
        self.pred_mean = pred_mean
        self.pred_std = pred_std
        self.prob_40 = prob_40

    def get_actual_by_date_offset(self, dep_date_str: str, day_offset: int) -> np.ndarray:
        """Return realized sea-ice map (96, 736) for dep_date + day_offset (clamped safely)."""
        d0 = dt.date.fromisoformat(dep_date_str)
        target_str = (d0 + dt.timedelta(days=int(day_offset))).isoformat()
        if target_str in self.actual_date_to_idx:
            return np.asarray(self.actual_icec[self.actual_date_to_idx[target_str]], dtype=np.float32)
        # Clamp to nearest available date
        if target_str < self.actual_dates[0]:
            return np.asarray(self.actual_icec[0], dtype=np.float32)
        if target_str > self.actual_dates[-1]:
            return np.asarray(self.actual_icec[-1], dtype=np.float32)
        # Binary search nearest prior date
        best_i = 0
        for i, d in enumerate(self.actual_dates):
            if d <= target_str:
                best_i = i
            else:
                break
        return np.asarray(self.actual_icec[best_i], dtype=np.float32)

    def build_actual_cube_ml(self, dep_date_str: str, max_days: int = 36) -> np.ndarray:
        """Build realized ice cube (max_days+1, 96, 736) for simulation & oracle benchmark."""
        slices = [self.get_actual_by_date_offset(dep_date_str, d) for d in range(max_days + 1)]
        arr = np.stack(slices, axis=0)
        np.nan_to_num(arr, copy=False, nan=0.0, posinf=1.0, neginf=0.0)
        np.clip(arr, 0.0, 1.0, out=arr)
        return arr

    def build_causal_forecast_cubes_ml(
        self,
        t_now_str: str,
        horizon_days: int = 28,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, str]:
        """Strictly causal forecast cubes (mean, std, prob40) using ONLY data <= t_now_str."""
        t_now = dt.date.fromisoformat(t_now_str)
        obs_now = self.get_actual_by_date_offset(t_now_str, 0)
        obs_now = np.clip(np.nan_to_num(obs_now, nan=0.0), 0.0, 1.0)

        # Find latest issue_date <= t_now (NEVER future!)
        issue_idx = -1
        for i, d_iss in enumerate(self.issue_dt):
            if d_iss <= t_now:
                issue_idx = i
            else:
                break

        H, W = obs_now.shape
        mean_cube = np.zeros((horizon_days + 1, H, W), dtype=np.float32)
        std_cube = np.zeros((horizon_days + 1, H, W), dtype=np.float32)
        p40_cube = np.zeros((horizon_days + 1, H, W), dtype=np.float32)

        if issue_idx == -1:
            # Fallback before first forecast issue: causal persistence with mild uncertainty
            for d in range(horizon_days + 1):
                mean_cube[d] = obs_now
                std_cube[d] = np.minimum(0.15, 0.008 * d) * (obs_now > 0.02)
                p40_cube[d] = (obs_now >= 0.40).astype(np.float32)
            return mean_cube, std_cube, p40_cube, f"{t_now_str}(persistence)"

        issue_date_used = self.issue_dates[issue_idx]
        issue_lag = (t_now - self.issue_dt[issue_idx]).days  # >= 0

        # Anchor knots: lead 0 = obs_now, plus each forecast horizon shifted by issue_lag
        pm = np.clip(np.nan_to_num(np.asarray(self.pred_mean[issue_idx], dtype=np.float32), nan=0.0), 0.0, 1.0)
        ps = np.clip(np.nan_to_num(np.asarray(self.pred_std[issue_idx], dtype=np.float32), nan=0.0), 0.0, 0.5)
        p4 = np.clip(np.nan_to_num(np.asarray(self.prob_40[issue_idx], dtype=np.float32), nan=0.0), 0.0, 1.0)

        knot_leads: List[int] = [0]
        knot_mean: List[np.ndarray] = [obs_now]
        knot_std: List[np.ndarray] = [np.zeros_like(obs_now)]
        knot_p40: List[np.ndarray] = [(obs_now >= 0.40).astype(np.float32)]

        for h_i, h_val in enumerate(self.horizons):
            eff_lead = h_val - issue_lag
            if eff_lead > 0:
                knot_leads.append(eff_lead)
                knot_mean.append(pm[h_i])
                knot_std.append(ps[h_i])
                knot_p40.append(p4[h_i])

        if len(knot_leads) == 1:
            # Issue date is older than max horizon: hold furthest forecast
            knot_leads.append(3)
            knot_mean.append(pm[-1])
            knot_std.append(ps[-1])
            knot_p40.append(p4[-1])

        max_knot = knot_leads[-1]
        for d in range(horizon_days + 1):
            if d == 0:
                mean_cube[0] = knot_mean[0]
                std_cube[0] = knot_std[0]
                p40_cube[0] = knot_p40[0]
            elif d >= max_knot:
                extra = d - max_knot
                mean_cube[d] = knot_mean[-1]
                std_cube[d] = np.clip(knot_std[-1] * (1.0 + 0.02 * extra), 0.0, 0.5)
                p40_cube[d] = knot_p40[-1]
            else:
                # Linear interpolation between bounding horizon knots
                for j in range(len(knot_leads) - 1):
                    l0, l1 = knot_leads[j], knot_leads[j + 1]
                    if l0 <= d <= l1:
                        w = (d - l0) / float(l1 - l0)
                        mean_cube[d] = (1.0 - w) * knot_mean[j] + w * knot_mean[j + 1]
                        std_cube[d] = (1.0 - w) * knot_std[j] + w * knot_std[j + 1]
                        p40_cube[d] = (1.0 - w) * knot_p40[j] + w * knot_p40[j + 1]
                        break

        return mean_cube, std_cube, p40_cube, issue_date_used


# ---------------------------------------------------------------------------
# Post-Hoc Realized Voyage Simulator & Strategy Evaluators
# ---------------------------------------------------------------------------
def evaluate_path_against_realized_ice(
    graph: ArcticRoutingGraph,
    path_nodes: Sequence[int],
    actual_cube_views: List[Any],
    start_day_offset: float = 0.0,
) -> Dict[str, Any]:
    """Simulate vessel step-by-step along path_nodes against REALIZED future ice."""
    max_d = len(actual_cube_views) - 1
    W = graph.W
    lat = graph.lat
    lon = graph.lon
    sanc = graph.sensitive_flat
    node_to_ml = graph.node_to_ml

    t_day = float(start_day_offset)
    dist_km = 0.0
    dist_nm = 0.0
    polar_dist_km = 0.0
    fuel_mgo_t = 0.0
    fuel_vlsfo_t = 0.0
    co2_t = 0.0
    arctic_bc_kg = 0.0
    total_bc_kg = 0.0

    max_icec = 0.0
    weighted_ice_sum = 0.0
    ice_exposure_15_km = 0.0
    ice_exposure_40_km = 0.0
    ice_ambush_days = 0.0
    beset_steps = 0
    sensitive_zone_km = 0.0

    traj_full: List[Tuple[float, float, float, float]] = []
    r0, c0 = divmod(path_nodes[0], W)
    d0 = min(max_d, max(0, int(t_day)))
    ml0 = node_to_ml[path_nodes[0]]
    c0_val = float(actual_cube_views[d0][ml0]) if ml0 >= 0 else 0.0
    traj_full.append((float(lat[r0]), float(lon[c0]), t_day, c0_val))

    for i in range(len(path_nodes) - 1):
        u = path_nodes[i]
        v = path_nodes[i + 1]
        d_nm, d_km, is_polar = graph.edge_lookup(u, v)

        d_idx = min(max_d, max(0, int(t_day)))
        ice_day = actual_cube_views[d_idx]
        ml_u = node_to_ml[u]
        ml_v = node_to_ml[v]
        iu = ice_day[ml_u] if ml_u >= 0 else 0.0
        iv = ice_day[ml_v] if ml_v >= 0 else 0.0
        c_real = 0.5 * (iu + iv)

        lut_i = int(min(1.0, max(0.0, c_real)) * _LUT_N)
        spd = _SPEED_EMERG_LUT[lut_i]  # Realized sailing allows emergency crawl if ambushed!
        dt_days = d_nm / (spd * 24.0)

        f_t = d_nm * BASE_FUEL_T_PER_NM * _FUEL_MULT_LUT[lut_i]
        if is_polar:
            fuel_mgo_t += f_t
            co2_t += f_t * CO2_MGO
            bc_step = f_t * BC_BASE_MGO_KG_PER_T * _BC_MULT_LUT[lut_i]
            arctic_bc_kg += bc_step
            total_bc_kg += bc_step
            polar_dist_km += d_km
        else:
            fuel_vlsfo_t += f_t
            co2_t += f_t * CO2_VLSFO
            total_bc_kg += f_t * BC_BASE_VLSFO_KG_PER_T * _BC_MULT_LUT[lut_i]

        dist_km += d_km
        dist_nm += d_nm
        weighted_ice_sum += c_real * d_km
        if c_real > max_icec:
            max_icec = c_real
        if c_real >= 0.15:
            ice_exposure_15_km += d_km
        if c_real >= 0.40:
            ice_exposure_40_km += d_km
        if c_real >= SOLO_ARC4_BLOCK_ICEC:
            beset_steps += 1
            # Ambush delay vs nominal 12 kn ice transit
            ice_ambush_days += max(0.0, dt_days - d_nm / (12.0 * 24.0))
        if sanc[v]:
            sensitive_zone_km += d_km

        t_day += dt_days
        rv, cv = divmod(v, W)
        traj_full.append((float(lat[rv]), float(lon[cv]), t_day, float(c_real)))

    sailing_days = t_day - float(start_day_offset)
    avg_speed_kn = dist_nm / (sailing_days * 24.0) if sailing_days > 0 else 0.0
    land_check = verify_path_no_land_crossing(path_nodes, graph.ocean)

    return {
        "metrics": {
            "distance_km": round(dist_km, 1),
            "distance_nm": round(dist_nm, 1),
            "polar_distance_km": round(polar_dist_km, 1),
            "sailing_days": round(sailing_days, 2),
            "avg_speed_kn": round(avg_speed_kn, 2),
            "fuel_mgo_t": round(fuel_mgo_t, 1),
            "fuel_vlsfo_t": round(fuel_vlsfo_t, 1),
            "fuel_total_t": round(fuel_mgo_t + fuel_vlsfo_t, 1),
            "fuel_cost_usd": round(fuel_mgo_t * MGO_PRICE_USD + fuel_vlsfo_t * VLSFO_PRICE_USD, 0),
            "co2_t": round(co2_t, 1),
            "arctic_bc_kg": round(arctic_bc_kg, 2),
            "total_bc_kg": round(total_bc_kg, 2),
            "max_icec": round(max_icec, 3),
            "mean_icec_polar": round(weighted_ice_sum / polar_dist_km, 4) if polar_dist_km > 0 else 0.0,
            "ice_exposure_15_km": round(ice_exposure_15_km, 1),
            "ice_exposure_40_km": round(ice_exposure_40_km, 1),
            "ice_ambush_days": round(ice_ambush_days, 2),
            "beset_steps": int(beset_steps),
            "sensitive_zone_km": round(sensitive_zone_km, 1),
            "requires_icebreaker_escort": bool(max_icec >= 0.35),
            "solo_navigable": bool(beset_steps == 0 and max_icec < SOLO_ARC4_BLOCK_ICEC),
            "land_crossings": int(land_check["total_violations"]),
        },
        "trajectory_full": traj_full,
        "land_check": land_check,
    }


def downsample_trajectory(
    traj_full: List[Tuple[float, float, float, float]],
    max_points: int = 240,
) -> List[List[float]]:
    """Preserve start, end, turning points, and high-ice points while keeping JSON compact."""
    n = len(traj_full)
    if n <= max_points:
        return [[round(p[0], 3), round(p[1], 3), round(p[2], 2), round(p[3], 3)] for p in traj_full]
    stride = max(1, n // max_points)
    out: List[List[float]] = []
    for i, p in enumerate(traj_full):
        if i == 0 or i == n - 1 or (i % stride == 0) or p[3] >= 0.35:
            out.append([round(p[0], 3), round(p[1], 3), round(p[2], 2), round(p[3], 3)])
    return out


def run_strategy_static(
    graph: ArcticRoutingGraph,
    start_node: int,
    goal_node: int,
    actual_cube_flat: List[List[float]],
) -> Dict[str, Any]:
    """Strategy 1: Plans once using ONLY departure day (t0) ice, simulated on realized ice."""
    static_cube = [actual_cube_flat[0]]
    status = "solo_passable"
    path = astar_time_dependent(
        graph, start_node, goal_node, static_cube, mode="time", allow_heavy_ice_fallback=False
    )
    if path is None:
        status = "escort_required"
        path = astar_time_dependent(
            graph, start_node, goal_node, static_cube, mode="time", allow_heavy_ice_fallback=True
        )
    if path is None:
        return {"status": "blocked", "metrics": None}

    ev = evaluate_path_against_realized_ice(graph, path, actual_cube_flat, start_day_offset=0.0)
    if ev["metrics"]["beset_steps"] > 0:
        status = "ambushed_refrozen"
    ev["metrics"]["status"] = status
    ev["replan_points"] = []
    return ev


def run_strategy_oracle(
    graph: ArcticRoutingGraph,
    start_node: int,
    goal_node: int,
    actual_cube_flat: List[List[float]],
) -> Dict[str, Any]:
    """Strategy 4: Theoretical hindsight benchmark with perfect knowledge of future ice."""
    status = "solo_passable"
    path = astar_time_dependent(
        graph, start_node, goal_node, actual_cube_flat, mode="time", allow_heavy_ice_fallback=False
    )
    if path is None:
        status = "escort_required"
        path = astar_time_dependent(
            graph, start_node, goal_node, actual_cube_flat, mode="time", allow_heavy_ice_fallback=True
        )
    if path is None:
        return {"status": "blocked", "metrics": None}

    ev = evaluate_path_against_realized_ice(graph, path, actual_cube_flat, start_day_offset=0.0)
    ev["metrics"]["status"] = status
    ev["replan_points"] = []
    return ev


def run_strategy_causal_rolling(
    graph: ArcticRoutingGraph,
    provider: ForecastProvider,
    dep_date_str: str,
    start_node: int,
    goal_node: int,
    actual_cube_views: List[Any],
    mode: str = "risk",  # "risk" (ai_dynamic_safe) or "eco" (ai_eco_routing)
    replan_interval_days: float = REPLAN_INTERVAL_DAYS,
) -> Dict[str, Any]:
    """Strategies 2 & 3: Causal rolling-horizon planner using ONLY obs & forecasts <= t_now."""
    d0 = dt.date.fromisoformat(dep_date_str)
    curr_node = start_node
    elapsed_days = 0.0
    max_d_actual = len(actual_cube_views) - 1
    node_to_ml = graph.node_to_ml

    traversed_nodes: List[int] = [start_node]
    replan_points: List[Dict[str, Any]] = []
    status = "solo_passable"
    W = graph.W

    for replan_idx in range(14):
        if curr_node == goal_node:
            break
        t_now_date = (d0 + dt.timedelta(days=int(elapsed_days))).isoformat()
        mean_ml, std_ml, p40_ml, issue_used = provider.build_causal_forecast_cubes_ml(
            t_now_date, horizon_days=28
        )
        mean_views = graph.ml_cube_to_views(mean_ml)
        std_views = graph.ml_cube_to_views(std_ml)
        p40_views = graph.ml_cube_to_views(p40_ml)

        # Tier 1: strict risk-averse solo planning
        plan = astar_time_dependent(
            graph,
            curr_node,
            goal_node,
            mean_views,
            std_cube_views=std_views,
            prob40_cube_views=p40_views,
            start_day_offset=0.0,
            mode=mode,
            alpha_std=2.0,
            beta_prob40=1.5,
            std_ice_buffer=0.5,
            prob40_block_thresh=0.78,
            allow_heavy_ice_fallback=False,
        )
        # Tier 2: relax prob40 threshold while still keeping solo Arc4 < 0.65
        if plan is None:
            plan = astar_time_dependent(
                graph,
                curr_node,
                goal_node,
                mean_views,
                std_cube_views=std_views,
                prob40_cube_views=p40_views,
                start_day_offset=0.0,
                mode=mode,
                alpha_std=1.2,
                beta_prob40=0.8,
                std_ice_buffer=0.2,
                prob40_block_thresh=0.98,
                allow_heavy_ice_fallback=False,
            )
        # Tier 3: late-season escort-assisted fallback
        if plan is None:
            status = "escort_required"
            plan = astar_time_dependent(
                graph,
                curr_node,
                goal_node,
                mean_views,
                std_cube_views=std_views,
                prob40_cube_views=p40_views,
                start_day_offset=0.0,
                mode=mode,
                alpha_std=1.0,
                beta_prob40=0.5,
                std_ice_buffer=0.1,
                prob40_block_thresh=1.01,
                allow_heavy_ice_fallback=True,
            )
        if plan is None or len(plan) < 2:
            return {"status": "blocked", "metrics": None}

        rc, cc = divmod(curr_node, W)
        replan_points.append(
            {
                "replan_index": replan_idx,
                "date": t_now_date,
                "forecast_issue_used": issue_used,
                "elapsed_day": round(elapsed_days, 2),
                "lat": round(float(graph.lat[rc]), 3),
                "lon": round(float(graph.lon[cc]), 3),
            }
        )

        # Sail along planned path up to replan_interval_days against REALIZED ice
        # (or trigger early tactical replan if local realized ice spikes >= 0.50 ahead!)
        leg_elapsed = 0.0
        steps_taken = 0
        for i in range(len(plan) - 1):
            u = plan[i]
            v = plan[i + 1]
            d_idx = min(max_d_actual, max(0, int(elapsed_days)))
            ice_day = actual_cube_views[d_idx]
            ml_u = node_to_ml[u]
            ml_v = node_to_ml[v]
            c_real = 0.5 * ((ice_day[ml_u] if ml_u >= 0 else 0.0) + (ice_day[ml_v] if ml_v >= 0 else 0.0))

            # Early tactical replan trigger if unexpected ice wall appears ahead
            if steps_taken >= 4 and c_real >= 0.50 and leg_elapsed >= 1.0:
                break

            d_nm, _, _ = graph.edge_lookup(u, v)
            lut_i = int(min(1.0, max(0.0, c_real)) * _LUT_N)
            spd = _SPEED_EMERG_LUT[lut_i]
            dt_step = d_nm / (spd * 24.0)

            elapsed_days += dt_step
            leg_elapsed += dt_step
            curr_node = v
            traversed_nodes.append(v)
            steps_taken += 1

            if curr_node == goal_node or leg_elapsed >= replan_interval_days:
                break

        if steps_taken == 0:
            v = plan[1]
            d_idx = min(max_d_actual, max(0, int(elapsed_days)))
            ice_day = actual_cube_views[d_idx]
            ml_u = node_to_ml[curr_node]
            ml_v = node_to_ml[v]
            c_real = 0.5 * ((ice_day[ml_u] if ml_u >= 0 else 0.0) + (ice_day[ml_v] if ml_v >= 0 else 0.0))
            d_nm, _, _ = graph.edge_lookup(curr_node, v)
            spd = _SPEED_EMERG_LUT[int(min(1.0, max(0.0, c_real)) * _LUT_N)]
            elapsed_days += d_nm / (spd * 24.0)
            curr_node = v
            traversed_nodes.append(v)

    if curr_node != goal_node:
        status = "incomplete"

    ev = evaluate_path_against_realized_ice(graph, traversed_nodes, actual_cube_views, start_day_offset=0.0)
    if ev["metrics"]["beset_steps"] > 0 and status == "solo_passable":
        status = "escort_required"
    ev["metrics"]["status"] = status
    ev["metrics"]["num_replans"] = len(replan_points)
    ev["replan_points"] = replan_points
    return ev


# ---------------------------------------------------------------------------
# Southern Route Baselines (Suez Canal & Cape of Good Hope)
# ---------------------------------------------------------------------------
def build_southern_baselines() -> Dict[str, Any]:
    """Return structured metrics and map polylines for Suez Canal & Cape of Good Hope."""
    rp_suez = bep_model.FORMULA_PARAMS["routes"]["suez"]
    rp_cape = bep_model.FORMULA_PARAMS["routes"]["cape"]

    suez_vlsfo_oneway = rp_suez["fuel_vlsfo_t_rt_2700"] * 0.5
    cape_vlsfo_oneway = rp_cape["fuel_vlsfo_t_rt_2700"] * 0.5

    suez_polyline = [
        [35.10, 129.04], [30.50, 125.00], [22.20, 114.20], [11.00, 110.00],
        [1.26, 103.82], [6.00, 95.00], [6.00, 80.50], [12.50, 54.00],
        [12.70, 43.30], [27.50, 34.00], [30.00, 32.55], [31.30, 32.35],
        [35.50, 22.00], [37.00, 11.00], [36.00, -5.50], [43.50, -9.50],
        [49.50, -4.00], [51.92, 4.48],
    ]
    cape_polyline = [
        [35.10, 129.04], [30.50, 125.00], [22.20, 114.20], [11.00, 110.00],
        [1.26, 103.82], [-6.00, 105.00], [-20.00, 75.00], [-30.00, 40.00],
        [-35.00, 20.00], [-22.00, 6.00], [0.00, -10.00], [15.00, -18.00],
        [36.00, -10.00], [43.50, -9.50], [49.50, -4.00], [51.92, 4.48],
    ]

    return {
        "suez_canal": {
            "label": "Suez Canal Baseline (Busan -> Rotterdam)",
            "metrics": {
                "distance_km": round(rp_suez["oneway_distance_km"], 1),
                "distance_nm": round(rp_suez["oneway_distance_nm"], 1),
                "polar_distance_km": 0.0,
                "sailing_days": round(rp_suez["oneway_sailing_days"], 2),
                "avg_speed_kn": round(rp_suez["oneway_distance_nm"] / (rp_suez["oneway_sailing_days"] * 24.0), 2),
                "fuel_mgo_t": 0.0,
                "fuel_vlsfo_t": round(suez_vlsfo_oneway, 1),
                "fuel_total_t": round(suez_vlsfo_oneway, 1),
                "fuel_cost_usd": round(suez_vlsfo_oneway * VLSFO_PRICE_USD, 0),
                "canal_toll_oneway_usd_2700": round(rp_suez["canal_or_admin_fee_usd_rt_2700"] * 0.5, 0),
                "co2_t": round(suez_vlsfo_oneway * CO2_VLSFO, 1),
                "arctic_bc_kg": 0.0,
                "total_bc_kg": round(suez_vlsfo_oneway * BC_BASE_VLSFO_KG_PER_T, 2),
                "max_icec": 0.0,
                "status": "open_water_baseline",
            },
            "polyline": suez_polyline,
        },
        "cape_good_hope": {
            "label": "Cape of Good Hope Detour (Red Sea Crisis)",
            "metrics": {
                "distance_km": round(rp_cape["oneway_distance_km"], 1),
                "distance_nm": round(rp_cape["oneway_distance_nm"], 1),
                "polar_distance_km": 0.0,
                "sailing_days": round(rp_cape["oneway_sailing_days"], 2),
                "avg_speed_kn": round(rp_cape["oneway_distance_nm"] / (rp_cape["oneway_sailing_days"] * 24.0), 2),
                "fuel_mgo_t": 0.0,
                "fuel_vlsfo_t": round(cape_vlsfo_oneway, 1),
                "fuel_total_t": round(cape_vlsfo_oneway, 1),
                "fuel_cost_usd": round(cape_vlsfo_oneway * VLSFO_PRICE_USD, 0),
                "canal_toll_oneway_usd_2700": 0.0,
                "co2_t": round(cape_vlsfo_oneway * CO2_VLSFO, 1),
                "arctic_bc_kg": 0.0,
                "total_bc_kg": round(cape_vlsfo_oneway * BC_BASE_VLSFO_KG_PER_T, 2),
                "max_icec": 0.0,
                "status": "open_water_baseline",
            },
            "polyline": cape_polyline,
        },
    }


# ---------------------------------------------------------------------------
# Multi-Year (All Downloaded Years) Navigable Window & Chokepoint Calendar
# ---------------------------------------------------------------------------
def _doy_to_mmdd(doy: int) -> str:
    d = dt.date(2026, 1, 1) + dt.timedelta(days=int(doy) - 1)
    return d.strftime("%m-%d")


def analyze_navigable_windows(
    dates: Sequence[str],
    lat_ml: np.ndarray,
    lon_ml: np.ndarray,
    ocean_mask_ml: np.ndarray,
    icec_ml: np.ndarray,
    chokepoint_names: Sequence[str],
    chokepoint_masks: np.ndarray,
    doy_start: int = 182,  # Jul 1
    doy_end: int = 334,    # Nov 30
) -> Dict[str, Any]:
    """Compute multi-year NSR connected passability & 6-chokepoint closure calendar."""
    t_start = time.perf_counter()
    ocean = np.asarray(ocean_mask_ml, dtype=bool)
    lat = np.asarray(lat_ml, dtype=np.float64)
    lon = np.asarray(lon_ml, dtype=np.float64)
    lat2d = lat[:, None]
    lon2d = lon[None, :]

    # West gate (Barents Sea approaching Kara Gate) & East gate (Bering Strait)
    west_gate = ocean & (lat2d >= 68.5) & (lat2d <= 77.5) & (lon2d >= 44.0) & (lon2d <= 56.0)
    east_gate = ocean & (lat2d >= 64.0) & (lat2d <= 67.5) & (lon2d >= 188.0) & (lon2d <= 194.5)
    west_idx = np.nonzero(west_gate)
    east_idx = np.nonzero(east_gate)
    assert west_idx[0].size > 0 and east_idx[0].size > 0, "West/East NSR gates cannot be empty!"

    struct4 = np.array([[0, 1, 0], [1, 1, 1], [0, 1, 0]], dtype=np.int8)

    # Parse dates into (year, doy, idx)
    parsed_by_year: Dict[int, List[Tuple[int, int]]] = {}
    for i, d_raw in enumerate(dates):
        d_str = _decode_str(d_raw)[:10]
        d_obj = dt.date.fromisoformat(d_str)
        doy = d_obj.timetuple().tm_yday
        if doy_start <= doy <= doy_end:
            parsed_by_year.setdefault(d_obj.year, []).append((doy, i))

    years_sorted = sorted(parsed_by_year.keys())
    n_doys = doy_end - doy_start + 1
    cp_names = [_decode_str(c) for c in chokepoint_names]
    n_cp = len(cp_names)
    cp_masks_bool = [np.asarray(chokepoint_masks[k], dtype=bool) & ocean for k in range(n_cp)]
    cp_cell_counts = [max(1, int(m.sum())) for m in cp_masks_bool]

    # Accumulators by DOY across all years
    doy_counts = np.zeros(n_doys, dtype=np.int32)
    doy_pass15 = np.zeros(n_doys, dtype=np.int32)
    doy_pass40 = np.zeros(n_doys, dtype=np.int32)
    cp_mean_ice_sum = np.zeros((n_cp, n_doys), dtype=np.float64)
    cp_closed15_cnt = np.zeros((n_cp, n_doys), dtype=np.int32)
    cp_closed40_cnt = np.zeros((n_cp, n_doys), dtype=np.int32)

    yearly_records: List[Dict[str, Any]] = []

    def _window_stats(pass_doys: List[int]) -> Dict[str, Any]:
        if not pass_doys:
            return {
                "open_doy": None,
                "close_doy": None,
                "open_date": None,
                "close_date": None,
                "passable_days": 0,
                "longest_window_days": 0,
            }
        pass_sorted = sorted(set(pass_doys))
        # Longest continuous run (allowing <= 2-day gap only? No, strictly consecutive days!)
        best_run = 1
        cur_run = 1
        for j in range(1, len(pass_sorted)):
            if pass_sorted[j] == pass_sorted[j - 1] + 1:
                cur_run += 1
                if cur_run > best_run:
                    best_run = cur_run
            else:
                cur_run = 1
        return {
            "open_doy": int(pass_sorted[0]),
            "close_doy": int(pass_sorted[-1]),
            "open_date": _doy_to_mmdd(pass_sorted[0]),
            "close_date": _doy_to_mmdd(pass_sorted[-1]),
            "passable_days": int(len(pass_sorted)),
            "longest_window_days": int(best_run),
        }

    for yr in years_sorted:
        entries = sorted(parsed_by_year[yr], key=lambda x: x[0])
        pass15_doys: List[int] = []
        pass40_doys: List[int] = []

        for doy, idx in entries:
            d_off = doy - doy_start
            doy_counts[d_off] += 1
            ice = np.nan_to_num(np.asarray(icec_ml[idx], dtype=np.float32), nan=1.0)

            # Threshold 1: < 0.15 (Light Ice-Class / Open Water)
            m15 = ocean & (ice < 0.15)
            lbl15, _ = ndimage.label(m15, structure=struct4)
            w15 = set(lbl15[west_idx].tolist()) - {0}
            e15 = set(lbl15[east_idx].tolist()) - {0}
            if w15 and e15 and not w15.isdisjoint(e15):
                pass15_doys.append(doy)
                doy_pass15[d_off] += 1

            # Threshold 2: < 0.40 (Solo Arc4 / Panstar Acro)
            m40 = ocean & (ice < 0.40)
            lbl40, _ = ndimage.label(m40, structure=struct4)
            w40 = set(lbl40[west_idx].tolist()) - {0}
            e40 = set(lbl40[east_idx].tolist()) - {0}
            if w40 and e40 and not w40.isdisjoint(e40):
                pass40_doys.append(doy)
                doy_pass40[d_off] += 1

            # Per-chokepoint statistics
            for k in range(n_cp):
                vals = ice[cp_masks_bool[k]]
                if vals.size == 0:
                    continue
                cp_mean_ice_sum[k, d_off] += float(vals.mean())
                # Chokepoint considered closed if >= 50% of its ocean cells exceed threshold
                if float(np.mean(vals >= 0.15)) >= 0.50:
                    cp_closed15_cnt[k, d_off] += 1
                if float(np.mean(vals >= 0.40)) >= 0.50:
                    cp_closed40_cnt[k, d_off] += 1

        st15 = _window_stats(pass15_doys)
        st40 = _window_stats(pass40_doys)
        yearly_records.append(
            {
                "year": int(yr),
                "days_evaluated": len(entries),
                "light_15": st15,
                "solo_arc4_40": st40,
            }
        )

    # Multi-year linear trend (days per decade)
    yrs_arr = np.array([r["year"] for r in yearly_records], dtype=np.float64)
    p15_arr = np.array([r["light_15"]["passable_days"] for r in yearly_records], dtype=np.float64)
    p40_arr = np.array([r["solo_arc4_40"]["passable_days"] for r in yearly_records], dtype=np.float64)

    def _slope_per_decade(x: np.ndarray, y: np.ndarray) -> float:
        if x.size < 2 or np.std(x) == 0:
            return 0.0
        slope = float(np.polyfit(x, y, 1)[0])
        return round(slope * 10.0, 2)

    valid_open40 = [(r["year"], r["solo_arc4_40"]["open_doy"]) for r in yearly_records if r["solo_arc4_40"]["open_doy"] is not None]
    valid_close40 = [(r["year"], r["solo_arc4_40"]["close_doy"]) for r in yearly_records if r["solo_arc4_40"]["close_doy"] is not None]

    # DOY passability probabilities & 2030 Recommended Regular Summer Schedule
    safe_counts = np.maximum(1, doy_counts)
    prob_pass15 = doy_pass15 / safe_counts
    prob_pass40 = doy_pass40 / safe_counts

    # 5-day binned calendar for crisp dashboard charts
    doy_bins: List[Dict[str, Any]] = []
    for off in range(0, n_doys, 5):
        sl = slice(off, min(n_doys, off + 5))
        doy_mid = doy_start + off + 2
        doy_bins.append(
            {
                "doy": int(doy_mid),
                "date_label": _doy_to_mmdd(min(doy_end, doy_mid)),
                "passable_prob_15": round(float(np.mean(prob_pass15[sl])), 3),
                "passable_prob_40": round(float(np.mean(prob_pass40[sl])), 3),
            }
        )

    # Per-chokepoint 5-day binned closure calendar + bottleneck ranking
    chokepoint_calendar: Dict[str, Any] = {}
    bottleneck_ranking: List[Dict[str, Any]] = []
    for k, name in enumerate(cp_names):
        p_cl15 = cp_closed15_cnt[k] / safe_counts
        p_cl40 = cp_closed40_cnt[k] / safe_counts
        m_ice = cp_mean_ice_sum[k] / safe_counts

        bins_cp = []
        for off in range(0, n_doys, 5):
            sl = slice(off, min(n_doys, off + 5))
            doy_mid = doy_start + off + 2
            bins_cp.append(
                {
                    "doy": int(doy_mid),
                    "date_label": _doy_to_mmdd(min(doy_end, doy_mid)),
                    "mean_icec": round(float(np.mean(m_ice[sl])), 3),
                    "closure_prob_15": round(float(np.mean(p_cl15[sl])), 3),
                    "closure_prob_40": round(float(np.mean(p_cl40[sl])), 3),
                }
            )
        chokepoint_calendar[name] = {
            "label": cfg.CHOKEPOINT_BOXES[name]["label"] if (cfg is not None and name in cfg.CHOKEPOINT_BOXES) else name,
            "avg_summer_closure_prob_40": round(float(np.mean(p_cl40)), 3),
            "avg_sep_oct_closure_prob_40": round(float(np.mean(p_cl40[62:123])), 3),  # Sep 1 - Oct 31
            "bins_5day": bins_cp,
        }
        bottleneck_ranking.append(
            {
                "chokepoint": name,
                "label": chokepoint_calendar[name]["label"],
                "avg_jul_nov_closure_prob_40": chokepoint_calendar[name]["avg_summer_closure_prob_40"],
                "avg_sep_oct_closure_prob_40": chokepoint_calendar[name]["avg_sep_oct_closure_prob_40"],
            }
        )
    bottleneck_ranking.sort(key=lambda r: r["avg_jul_nov_closure_prob_40"], reverse=True)

    # 2030 Recommended Regular Summer Schedule (>= 80% passability on recent decade or all years)
    recent_mask = [r for r in yearly_records if r["year"] >= max(years_sorted[0], years_sorted[-1] - 9)]
    rec_open40 = [r["solo_arc4_40"]["open_doy"] for r in recent_mask if r["solo_arc4_40"]["open_doy"] is not None]
    rec_close40 = [r["solo_arc4_40"]["close_doy"] for r in recent_mask if r["solo_arc4_40"]["close_doy"] is not None]

    # Use 80th percentile of opening DOY (safe start) and 20th percentile of closing DOY (safe end)
    safe_open_doy = int(round(float(np.percentile(rec_open40, 80)))) if rec_open40 else 215
    safe_close_doy = int(round(float(np.percentile(rec_close40, 20)))) if rec_close40 else 298
    # Subtract ~12 days for Arctic-entry-to-exit transit buffer for last departure
    last_safe_dep_doy = max(safe_open_doy, safe_close_doy - 18)
    safe_window_days = max(0, safe_close_doy - safe_open_doy + 1)
    recommended_rotations = max(1, int(safe_window_days // 46))

    # Post-hoc verdict on Panstar Acro Aug 22 (DOY 234) - Oct 11 (DOY 284), 2026
    rec_2026 = next((r for r in yearly_records if r["year"] == 2026), yearly_records[-1])
    doy_aug22 = 234
    doy_sep20 = 263
    doy_oct11 = 284
    p40_aug22 = float(prob_pass40[min(n_doys - 1, max(0, doy_aug22 - doy_start))])
    p40_sep20 = float(prob_pass40[min(n_doys - 1, max(0, doy_sep20 - doy_start))])
    p40_oct11 = float(prob_pass40[min(n_doys - 1, max(0, doy_oct11 - doy_start))])

    open_2026 = rec_2026["solo_arc4_40"]["open_doy"]
    close_2026 = rec_2026["solo_arc4_40"]["close_doy"]
    days_after_open = (doy_aug22 - open_2026) if open_2026 is not None else None
    margin_before_close = (close_2026 - doy_oct11) if close_2026 is not None else None

    if days_after_open is not None and margin_before_close is not None:
        if days_after_open >= 0 and margin_before_close >= 5:
            verdict_grade = "OPTIMAL_PEAK_WINDOW"
            lead_delta = doy_aug22 - safe_open_doy
            lead_phrase = (
                f"{lead_delta} days earlier ({_doy_to_mmdd(safe_open_doy)})"
                if lead_delta > 0
                else f"around {_doy_to_mmdd(safe_open_doy)}"
            )
            verdict_text = (
                f"Aug 22, 2026 (DOY 234) departed {days_after_open} days after the 2026 solo-Arc4 opening "
                f"({_doy_to_mmdd(open_2026)}) and completed its Oct 11 return with {margin_before_close} days "
                f"of safety buffer before freeze-up closure ({_doy_to_mmdd(close_2026)}). "
                f"Meteorologically optimal for a pilot; under recent-decade warming (+{round(float(np.polyfit(yrs_arr, p40_arr, 1)[0]) * 10.0, 1)}d/decade), "
                f"2030 regular operations can open {lead_phrase} through {_doy_to_mmdd(safe_close_doy)} "
                f"(last safe Busan departure {_doy_to_mmdd(last_safe_dep_doy)})."
            )
        else:
            verdict_grade = "LATE_SEASON_FREEZEUP_RISK"
            verdict_text = (
                f"Aug 22, 2026 outbound caught peak ice retreat, but the Oct 11 return cut close to 2026 "
                f"closing ({_doy_to_mmdd(close_2026) if close_2026 else 'N/A'}), highlighting why AI dynamic "
                f"forecast routing is essential during Sep-Oct freeze-up."
            )
    else:
        verdict_grade = "INSUFFICIENT_2026_WINDOW"
        verdict_text = "2026 solo-Arc4 passability window was severely constrained; escort planning recommended."

    elapsed_s = time.perf_counter() - t_start
    return {
        "years_range": [int(years_sorted[0]), int(years_sorted[-1])],
        "num_years": len(years_sorted),
        "compute_seconds": round(elapsed_s, 2),
        "yearly": yearly_records,
        "trend_summary": {
            "mean_passable_days_15": round(float(np.mean(p15_arr)), 1),
            "mean_passable_days_40": round(float(np.mean(p40_arr)), 1),
            "std_passable_days_40": round(float(np.std(p40_arr)), 1),
            "trend_days_per_decade_15": _slope_per_decade(yrs_arr, p15_arr),
            "trend_days_per_decade_40": _slope_per_decade(yrs_arr, p40_arr),
            "open_doy_trend_per_decade_40": _slope_per_decade(
                np.array([x[0] for x in valid_open40], dtype=np.float64),
                np.array([x[1] for x in valid_open40], dtype=np.float64),
            ),
            "close_doy_trend_per_decade_40": _slope_per_decade(
                np.array([x[0] for x in valid_close40], dtype=np.float64),
                np.array([x[1] for x in valid_close40], dtype=np.float64),
            ),
            "recent_10yr_mean_days_40": round(
                float(np.mean([r["solo_arc4_40"]["passable_days"] for r in recent_mask])), 1
            ),
            "year_2026_days_40": rec_2026["solo_arc4_40"]["passable_days"],
            "year_2026_anomaly_days_40": round(
                rec_2026["solo_arc4_40"]["passable_days"] - float(np.mean(p40_arr)), 1
            ),
        },
        "doy_passability_5day": doy_bins,
        "chokepoint_calendar": chokepoint_calendar,
        "bottleneck_ranking": bottleneck_ranking,
        "schedule_2030_recommendation": {
            "safe_window_open_doy": safe_open_doy,
            "safe_window_open_date": _doy_to_mmdd(safe_open_doy),
            "safe_window_close_doy": safe_close_doy,
            "safe_window_close_date": _doy_to_mmdd(safe_close_doy),
            "last_safe_busan_departure_date": _doy_to_mmdd(last_safe_dep_doy),
            "safe_window_days": safe_window_days,
            "recommended_summer_rotations_per_ship": recommended_rotations,
            "primary_bottleneck_chokepoint": bottleneck_ranking[0]["chokepoint"] if bottleneck_ranking else None,
        },
        "panstar_2026_verdict": {
            "departure_date": "2026-08-22",
            "inbound_departure_date": "2026-09-20",
            "return_date": "2026-10-11",
            "historical_solo_arc4_prob_aug22": round(p40_aug22, 3),
            "historical_solo_arc4_prob_sep20": round(p40_sep20, 3),
            "historical_solo_arc4_prob_oct11": round(p40_oct11, 3),
            "year_2026_solo_open_date": rec_2026["solo_arc4_40"]["open_date"],
            "year_2026_solo_close_date": rec_2026["solo_arc4_40"]["close_date"],
            "days_after_2026_opening": days_after_open,
            "margin_before_2026_closing": margin_before_close,
            "verdict_grade": verdict_grade,
            "verdict_summary": verdict_text,
        },
    }


# ---------------------------------------------------------------------------
# Full Voyage Comparison Orchestrator
# ---------------------------------------------------------------------------
def compare_all_strategies_for_voyage(
    graph: ArcticRoutingGraph,
    provider: ForecastProvider,
    dep_date_str: str,
    start_node: int,
    goal_node: int,
    include_trajectories: bool = True,
) -> Dict[str, Any]:
    """Run all 4 NSR strategies for a given departure date and origin -> destination."""
    actual_ml = provider.build_actual_cube_ml(dep_date_str, max_days=40)
    actual_views = graph.ml_cube_to_views(actual_ml)

    results: Dict[str, Any] = {}
    timings_ms: Dict[str, float] = {}

    t0 = time.perf_counter()
    res_static = run_strategy_static(graph, start_node, goal_node, actual_views)
    timings_ms["static_departure"] = round((time.perf_counter() - t0) * 1000.0, 1)

    t0 = time.perf_counter()
    res_ai_safe = run_strategy_causal_rolling(
        graph, provider, dep_date_str, start_node, goal_node, actual_views, mode="risk"
    )
    timings_ms["ai_dynamic_safe"] = round((time.perf_counter() - t0) * 1000.0, 1)

    t0 = time.perf_counter()
    res_ai_eco = run_strategy_causal_rolling(
        graph, provider, dep_date_str, start_node, goal_node, actual_views, mode="eco"
    )
    timings_ms["ai_eco_routing"] = round((time.perf_counter() - t0) * 1000.0, 1)

    t0 = time.perf_counter()
    res_oracle = run_strategy_oracle(graph, start_node, goal_node, actual_views)
    timings_ms["oracle_hindsight"] = round((time.perf_counter() - t0) * 1000.0, 1)

    for key, res in [
        ("static_departure", res_static),
        ("ai_dynamic_safe", res_ai_safe),
        ("ai_eco_routing", res_ai_eco),
        ("oracle_hindsight", res_oracle),
    ]:
        if res.get("metrics") is None:
            results[key] = {"metrics": {"status": res.get("status", "blocked")}, "trajectory": [], "replan_points": []}
            continue
        assert res["metrics"]["land_crossings"] == 0, f"LAND CROSSING DETECTED in {key} on {dep_date_str}!"
        entry: Dict[str, Any] = {
            "metrics": res["metrics"],
            "replan_points": res.get("replan_points", []),
        }
        if include_trajectories:
            entry["trajectory"] = downsample_trajectory(res["trajectory_full"], max_points=260)
        results[key] = entry

    return {
        "departure_date": dep_date_str,
        "strategies": results,
        "timings_ms": timings_ms,
    }


def _sanitize_json(obj: Any) -> Any:
    """Recursively replace any NaN/Inf floats with None and convert NumPy scalars."""
    if isinstance(obj, dict):
        return {str(k): _sanitize_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_sanitize_json(v) for v in obj]
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating, float)):
        val = float(obj)
        return None if (math.isnan(val) or math.isinf(val)) else val
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    if isinstance(obj, np.ndarray):
        return _sanitize_json(obj.tolist())
    return obj


def build_dashboard_routing_2026(routing_results: Dict[str, Any]) -> Dict[str, Any]:
    """Build schema-locked outputs/routing_2026.json directly consumed by 05_build_dashboard.py."""
    pan_out = routing_results.get("panstar_2026_outbound", {})
    pan_in = routing_results.get("panstar_2026_inbound", {})
    d_out0 = dt.date.fromisoformat(str(pan_out.get("departure_date", "2026-08-22"))[:10])
    d_in0 = dt.date.fromisoformat(str(pan_in.get("departure_date", "2026-09-20"))[:10])

    def _traj_to_waypoints(traj: List[List[float]], base_date: dt.date, leg: str, day_offset: int = 0) -> List[Dict[str, Any]]:
        wps: List[Dict[str, Any]] = []
        for p in traj:
            la, lo, elap, icec = float(p[0]), float(p[1]), float(p[2]), float(p[3])
            d_int = int(round(elap))
            wps.append(
                {
                    "day": day_offset + d_int + 1,
                    "date": (base_date + dt.timedelta(days=d_int)).isoformat(),
                    "leg": leg,
                    "lat": round(la, 3),
                    "lon": round(lo, 3),
                    "ice_obs_pct": round(icec * 100.0, 1),
                    "speed_kn": round(speed_knots_from_ice(icec, allow_emergency=True), 2),
                }
            )
        return wps

    strategies_out: Dict[str, Any] = {}
    out_strats = pan_out.get("strategies", {})
    in_strats = pan_in.get("strategies", {})
    stat_out_m = out_strats.get("static_departure", {}).get("metrics") or {}
    stat_in_m = in_strats.get("static_departure", {}).get("metrics") or {}
    stat_max_ice = max(float(stat_out_m.get("max_icec", 0.0)), float(stat_in_m.get("max_icec", 0.0)))

    for sk in ["static_departure", "ai_dynamic_safe", "ai_eco_routing", "oracle_hindsight"]:
        so = out_strats.get(sk, {})
        si = in_strats.get(sk, {})
        om = so.get("metrics") or {}
        im = si.get("metrics") or {}
        if not om or "sailing_days" not in om:
            continue
        has_in = bool(im and "sailing_days" in im)
        dist_nm = float(om["distance_nm"]) + (float(im["distance_nm"]) if has_in else 0.0)
        days = float(om["sailing_days"]) + (float(im["sailing_days"]) if has_in else 0.0)
        fuel_mt = float(om["fuel_total_t"]) + (float(im["fuel_total_t"]) if has_in else 0.0)
        co2_mt = float(om["co2_t"]) + (float(im["co2_t"]) if has_in else 0.0)
        bc_kg = float(om["arctic_bc_kg"]) + (float(im["arctic_bc_kg"]) if has_in else 0.0)
        max_ice = max(float(om["max_icec"]), float(im["max_icec"]) if has_in else 0.0)
        haz_km = float(om.get("ice_exposure_40_km", 0.0)) + (float(im.get("ice_exposure_40_km", 0.0)) if has_in else 0.0)
        haz_days = round(haz_km / (9.5 * KM_PER_NM * 24.0) + float(om.get("ice_ambush_days", 0.0)) + (float(im.get("ice_ambush_days", 0.0)) if has_in else 0.0), 2)
        risk_red = round((stat_max_ice - max_ice) / max(0.05, stat_max_ice) * 100.0, 1) if stat_max_ice > 0 else 0.0

        wps_ob = _traj_to_waypoints(so.get("trajectory", []), d_out0, "outbound", day_offset=0)
        wps_ib = _traj_to_waypoints(si.get("trajectory", []), d_in0, "inbound", day_offset=int(round(float(om["sailing_days"]))) + 3) if has_in else []

        strategies_out[sk] = {
            "distance_nm": round(dist_nm, 1),
            "transit_days": round(days, 2),
            "max_ice_pct": round(max_ice * 100.0, 1),
            "hazard_days": haz_days,
            "fuel_mt": round(fuel_mt, 1),
            "co2_mt": round(co2_mt, 1),
            "bc_kg": round(bc_kg, 1),
            "risk_reduction_pct": risk_red,
            "waypoints": wps_ob + wps_ib,
            "outbound": {"metrics": om, "waypoints": wps_ob},
            "inbound": {"metrics": im, "waypoints": wps_ib},
        }

    # Include Suez & Cape baselines (round-trip figures matching NSR round trip!)
    for bk in ["suez_canal", "cape_good_hope"]:
        bm = routing_results.get("baselines", {}).get(bk, {}).get("metrics", {})
        if bm:
            strategies_out[bk] = {
                "distance_nm": round(float(bm["distance_nm"]) * 2.0, 1),
                "transit_days": round(float(bm["sailing_days"]) * 2.0, 2),
                "max_ice_pct": 0.0,
                "hazard_days": 0.0,
                "fuel_mt": round(float(bm["fuel_total_t"]) * 2.0, 1),
                "co2_mt": round(float(bm["co2_t"]) * 2.0, 1),
                "bc_kg": round(float(bm["total_bc_kg"]) * 2.0, 1),
                "risk_reduction_pct": 0.0,
                "waypoints": [],
            }

    # Flat departure sweep table for dashboard Chart
    sweep_flat: List[Dict[str, Any]] = []
    for row in routing_results.get("departure_sweep_2026", []):
        st = row.get("strategies", {})
        sm = st.get("static_departure") or {}
        am = st.get("ai_dynamic_safe") or {}
        if "sailing_days" not in sm or "sailing_days" not in am:
            continue
        sweep_flat.append(
            {
                "departure_date": row["departure_date"],
                "static_max_ice_pct": round(float(sm["max_icec"]) * 100.0, 1),
                "ai_max_ice_pct": round(float(am["max_icec"]) * 100.0, 1),
                "static_days": float(sm["sailing_days"]),
                "ai_days": float(am["sailing_days"]),
                "static_fuel_mt": float(sm["fuel_total_t"]),
                "ai_fuel_mt": float(am["fuel_total_t"]),
                "static_bc_kg": float(sm["arctic_bc_kg"]),
                "ai_bc_kg": float(am["arctic_bc_kg"]),
            }
        )

    return {
        "metadata": routing_results.get("metadata", {}),
        "strategies": strategies_out,
        "departure_sweep": sweep_flat,
    }


# ---------------------------------------------------------------------------
# Full Production Pipeline
# ---------------------------------------------------------------------------
def run_full_pipeline() -> None:
    """Execute full ArcticNav-Busan routing, navigable window, and BEP analysis."""
    t_total = time.perf_counter()
    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)

    routing_grid_path = DATA_PROCESSED_DIR / "routing_grid.npz"
    arctic_ml_path = DATA_PROCESSED_DIR / "arctic_ml.npz"
    preds_2026_path = OUTPUTS_DIR / "predictions_2026.npz"

    for p in (routing_grid_path, arctic_ml_path, preds_2026_path):
        if not p.exists():
            raise FileNotFoundError(
                f"Required input not found: {p}. Run 01_fetch_data.py, 02_preprocess.py, and 03_train_models.py first "
                f"(or run with --unit-test for self-contained verification)."
            )

    print("[1/5] Loading routing_grid.npz, arctic_ml.npz, predictions_2026.npz...")
    rg = np.load(routing_grid_path)
    lat_route = rg["lat_route"]
    lon_route = rg["lon_route"]
    ocean_mask_route = rg["ocean_mask_route"]
    ml_lat_offset = int(rg["ml_lat_offset"])
    ml_lon_offset = int(rg["ml_lon_offset"])

    aml = np.load(arctic_ml_path)
    ml_dates = [_decode_str(d)[:10] for d in aml["dates"]]
    lat_ml = aml["lat_ml"]
    lon_ml = aml["lon_ml"]
    ocean_mask_ml = aml["ocean_mask_ml"]
    chokepoint_names = [_decode_str(c) for c in aml["chokepoint_names"]]
    chokepoint_masks = aml["chokepoint_masks"]
    icec_ml_all = aml["icec"]

    pr = np.load(preds_2026_path)
    issue_dates = [_decode_str(d)[:10] for d in pr["issue_dates"]]
    horizons = [int(h) for h in pr["horizons"]]
    pred_mean = pr["pred_mean"]
    pred_std = pr["pred_std"]
    prob_40 = pr["prob_40"]

    # Merge 2026 actuals from arctic_ml.npz + predictions_2026.npz so late-Oct voyages into Nov always have actuals
    actual_map: Dict[str, np.ndarray] = {}
    for i, d_str in enumerate(ml_dates):
        if d_str.startswith("2026-"):
            actual_map[d_str] = icec_ml_all[i]
    for i, d_raw in enumerate(pr["actual_dates"]):
        actual_map[_decode_str(d_raw)[:10]] = pr["actual_icec"][i]
    merged_dates = sorted(actual_map.keys())
    merged_actual_icec = np.stack([actual_map[d] for d in merged_dates], axis=0)

    print(
        f"    Routing grid: {ocean_mask_route.shape} ({int(ocean_mask_route.sum()):,} ocean cells), "
        f"ML offset=({ml_lat_offset}, {ml_lon_offset}), 2026 actual days={len(merged_dates)} ({merged_dates[0]}..{merged_dates[-1]}), "
        f"forecast issues={len(issue_dates)} ({issue_dates[0]}..{issue_dates[-1]})"
    )

    print("[2/5] Building spherical 16-connected routing graph & open-water heuristics...")
    t0 = time.perf_counter()
    graph = ArcticRoutingGraph(
        lat_route, lon_route, ocean_mask_route, ml_lat_offset, ml_lon_offset, ml_shape=(lat_ml.size, lon_ml.size)
    )
    busan_r, busan_c, busan_node = graph.snap_to_ocean(35.10, 129.04)
    rott_r, rott_c, rott_node = graph.snap_to_ocean(51.92, 4.48)
    _ = graph.get_open_water_heuristic_nm(rott_node)
    _ = graph.get_open_water_heuristic_nm(busan_node)
    print(
        f"    Graph built ({graph.num_edges:,} validated edges) in {(time.perf_counter()-t0)*1000:.0f} ms | "
        f"Busan=({busan_r},{busan_c})->({lat_route[busan_r]:.3f}N,{lon_route[busan_c]:.3f}E), "
        f"Rotterdam=({rott_r},{rott_c})->({lat_route[rott_r]:.3f}N,{lon_route[rott_c]:.3f}E)"
    )

    provider = ForecastProvider(
        actual_dates=merged_dates,
        actual_icec=merged_actual_icec,
        issue_dates=issue_dates,
        horizons=horizons,
        pred_mean=pred_mean,
        pred_std=pred_std,
        prob_40=prob_40,
    )

    print("[3/5] Running 2026 Panstar Acro Outbound/Inbound + Summer-Autumn Departure Sweep...")
    panstar_out = compare_all_strategies_for_voyage(
        graph, provider, "2026-08-22", busan_node, rott_node, include_trajectories=True
    )
    panstar_in = compare_all_strategies_for_voyage(
        graph, provider, "2026-09-20", rott_node, busan_node, include_trajectories=True
    )

    # Round-trip summary (verifying ~50-day real Aug 22 - Oct 11 schedule!)
    rt_summary: Dict[str, Any] = {}
    for s in ["static_departure", "ai_dynamic_safe", "ai_eco_routing", "oracle_hindsight"]:
        om = panstar_out["strategies"][s]["metrics"]
        im = panstar_in["strategies"][s]["metrics"]
        if om and im and "sailing_days" in om and "sailing_days" in im:
            rt_summary[s] = {
                "total_distance_km": round(om["distance_km"] + im["distance_km"], 1),
                "total_sailing_days": round(om["sailing_days"] + im["sailing_days"], 2),
                "estimated_round_trip_days_incl_6d_port": round(om["sailing_days"] + im["sailing_days"] + 6.0, 2),
                "total_fuel_t": round(om["fuel_total_t"] + im["fuel_total_t"], 1),
                "total_co2_t": round(om["co2_t"] + im["co2_t"], 1),
                "total_arctic_bc_kg": round(om["arctic_bc_kg"] + im["arctic_bc_kg"], 2),
                "max_icec": round(max(om["max_icec"], im["max_icec"]), 3),
            }

    # Departure sweep: every 5 days from 2026-07-15 to 2026-10-15
    sweep_dates: List[str] = []
    cur_d = dt.date(2026, 7, 15)
    end_d = dt.date(2026, 10, 15)
    while cur_d <= end_d:
        sweep_dates.append(cur_d.isoformat())
        cur_d += dt.timedelta(days=5)

    showcase_dates = {"2026-09-23", "2026-09-28", "2026-10-03", "2026-10-08", "2026-10-13"}
    sweep_rows: List[Dict[str, Any]] = []
    for d_str in sweep_dates:
        keep_traj = d_str in showcase_dates
        comp = compare_all_strategies_for_voyage(
            graph, provider, d_str, busan_node, rott_node, include_trajectories=keep_traj
        )
        row_entry: Dict[str, Any] = {
            "departure_date": d_str,
            "strategies": {k: v["metrics"] for k, v in comp["strategies"].items()},
            "timings_ms": comp["timings_ms"],
        }
        sm = comp["strategies"]["static_departure"]["metrics"]
        am = comp["strategies"]["ai_dynamic_safe"]["metrics"]
        if sm and am and "sailing_days" in sm and "sailing_days" in am:
            row_entry["ai_vs_static_delta"] = {
                "days_saved": round(sm["sailing_days"] - am["sailing_days"], 2),
                "fuel_saved_t": round(sm["fuel_total_t"] - am["fuel_total_t"], 1),
                "co2_saved_t": round(sm["co2_t"] - am["co2_t"], 1),
                "arctic_bc_saved_kg": round(sm["arctic_bc_kg"] - am["arctic_bc_kg"], 2),
                "max_ice_reduced": round(sm["max_icec"] - am["max_icec"], 3),
            }
        if keep_traj:
            row_entry["trajectories"] = {k: v.get("trajectory", []) for k, v in comp["strategies"].items()}
        sweep_rows.append(row_entry)

    baselines = build_southern_baselines()
    routing_results = {
        "metadata": {
            "grid_shape": [int(graph.H), int(graph.W)],
            "ml_offset": [ml_lat_offset, ml_lon_offset],
            "vessel": "Panstar Acro class (2,700 TEU, Arc4/PC6-like)",
            "open_water_speed_kn": V_MAX_KN,
            "polar_code_lat_deg": POLAR_LAT_THRESHOLD,
            "ports": {
                "Busan": {"lat": round(float(lat_route[busan_r]), 3), "lon": round(float(lon_route[busan_c]), 3)},
                "Rotterdam": {"lat": round(float(lat_route[rott_r]), 3), "lon": round(float(lon_route[rott_c]), 3)},
            },
            "replan_interval_days": REPLAN_INTERVAL_DAYS,
            "horizons": horizons,
        },
        "panstar_2026_outbound": panstar_out,
        "panstar_2026_inbound": panstar_in,
        "panstar_2026_round_trip_summary": rt_summary,
        "departure_sweep_2026": sweep_rows,
        "baselines": baselines,
    }

    print("[4/5] Computing multi-year NSR navigable windows & 6-chokepoint bottleneck calendar...")
    nav_windows = analyze_navigable_windows(
        dates=ml_dates,
        lat_ml=lat_ml,
        lon_ml=lon_ml,
        ocean_mask_ml=ocean_mask_ml,
        icec_ml=icec_ml_all,
        chokepoint_names=chokepoint_names,
        chokepoint_masks=chokepoint_masks,
    )
    print(
        f"    Analyzed {nav_windows['num_years']} years ({nav_windows['years_range'][0]}..{nav_windows['years_range'][1]}) "
        f"in {nav_windows['compute_seconds']}s | Mean Solo-Arc4 window={nav_windows['trend_summary']['mean_passable_days_40']}d, "
        f"Trend={nav_windows['trend_summary']['trend_days_per_decade_40']:+.1f}d/decade"
    )

    print("[5/5] Computing calibrated BEP, ESG & Busan Port Economics (outputs/bep_analysis.json)...")
    bep_analysis = bep_model.build_full_bep_analysis(routing_results=routing_results)
    routing_2026_dash = build_dashboard_routing_2026(routing_results)

    for fname, payload in [
        ("routing_results.json", routing_results),
        ("routing_2026.json", routing_2026_dash),
        ("navigable_windows.json", nav_windows),
        ("bep_analysis.json", bep_analysis),
    ]:
        out_path = OUTPUTS_DIR / fname
        out_path.write_text(json.dumps(_sanitize_json(payload), indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"    Wrote {out_path} ({out_path.stat().st_size / 1024:.1f} KB)")

    print(f"=== FULL ROUTING & BEP PIPELINE COMPLETE in {time.perf_counter() - t_total:.1f}s ===")


# ---------------------------------------------------------------------------
# Self-Contained Unit Tests (--unit-test: ZERO dependence on .npz files!)
# ---------------------------------------------------------------------------
def _make_synthetic_test_environment() -> Tuple[ArcticRoutingGraph, ForecastProvider, np.ndarray, np.ndarray, np.ndarray, np.ndarray, List[str], np.ndarray]:
    """Create a realistic synthetic 192x784 Eurasia+Arctic ocean grid & freeze-up ice scenario."""
    H, W = 192, 784
    lat = np.linspace(34.125, 81.875, H, dtype=np.float32)
    lon = np.linspace(0.125, 195.875, W, dtype=np.float32)
    lat2d = lat[:, None]
    lon2d = lon[None, :]

    # Start all ocean, then carve realistic Eurasian landmass + islands so NSR is mandatory!
    ocean = np.ones((H, W), dtype=bool)
    # Main Eurasia landmass: blocks direct overland Busan (35N, 129E) -> Rotterdam (52N, 4E)
    eurasia = (lat2d <= 70.0) & (lon2d >= 10.0) & (lon2d <= 125.0)
    # NE China / Manchuria & Russian Far East north of Korea (43..70N, 125..135E)
    manchuria = (lat2d >= 42.5) & (lat2d <= 70.0) & (lon2d >= 125.0) & (lon2d <= 135.0)
    # Western Europe landmass south of North Sea
    west_eu = (lat2d <= 51.0) & (lon2d <= 12.0)
    # Siberia extending up to 77.2N around Taimyr (Vilkitsky Strait opens at 77.4-78.4N)
    taimyr = (lat2d >= 55.0) & (lat2d <= 77.2) & (lon2d >= 60.0) & (lon2d <= 135.0)
    # Severnaya Zemlya island north of Vilkitsky Strait (78.5..81.5N, 96..107E)
    sev_zem = (lat2d >= 78.5) & (lat2d <= 81.5) & (lon2d >= 96.0) & (lon2d <= 107.0)
    # Eastern Siberia / Chukotka peninsula up to 69.5N (Bering Strait opens east of 189E)
    east_sib = (lat2d >= 60.0) & (lat2d <= 69.5) & (lon2d >= 135.0) & (lon2d <= 189.0)
    # Korea + Japan barrier forcing Korea Strait -> East Sea -> Soya Strait
    korea = (lat2d >= 35.4) & (lat2d <= 43.0) & (lon2d >= 125.5) & (lon2d <= 129.0)
    japan = (lat2d >= 34.5) & (lat2d <= 45.2) & (lon2d >= 138.0) & (lon2d <= 145.0)
    # Alaska east of Bering Strait (lon >= 193E, lat <= 70N)
    alaska = (lat2d <= 70.0) & (lon2d >= 193.0)
    # Novaya Zemlya island forcing Kara Gate (69.5..70.8N) or north Cape
    nov_zem = (lat2d >= 71.0) & (lat2d <= 77.0) & (lon2d >= 54.0) & (lon2d <= 62.0)
    # Wrangel Island (70.8..71.6N, 178..182E)
    wrangel = (lat2d >= 70.8) & (lat2d <= 71.6) & (lon2d >= 178.0) & (lon2d <= 182.0)

    ocean &= ~(eurasia | manchuria | west_eu | taimyr | sev_zem | east_sib | korea | japan | alaska | nov_zem | wrangel)

    ml_lat_offset, ml_lon_offset = 96, 48
    lat_ml = lat[ml_lat_offset : ml_lat_offset + 96]
    lon_ml = lon[ml_lon_offset : ml_lon_offset + 736]
    ocean_ml = ocean[ml_lat_offset : ml_lat_offset + 96, ml_lon_offset : ml_lon_offset + 736]
    graph = ArcticRoutingGraph(lat, lon, ocean, ml_lat_offset, ml_lon_offset, ml_shape=(96, 736))

    # Build 60 days of synthetic 2026 dynamic sea ice (2026-08-22 .. 2026-10-20)
    # Include a realistic rapid freeze-up / ice tongue drift near Vilkitsky & Wrangel around day 10-16!
    n_days = 60
    d0 = dt.date(2026, 8, 22)
    actual_dates = [(d0 + dt.timedelta(days=i)).isoformat() for i in range(n_days)]
    lat_m2 = lat_ml[:, None]
    lon_m2 = lon_ml[None, :]

    actual_icec = np.zeros((n_days, 96, 736), dtype=np.float16)
    for d in range(n_days):
        # Permanent high-Arctic pack ice above ~79.5N slowly expanding southward with day d
        ice_edge = 79.8 - 0.045 * d
        base = np.broadcast_to(np.clip((lat_m2 - ice_edge) / 2.2, 0.0, 0.95), (96, 736)).copy()
        # Dynamic ice tongue moving across the East Siberian & Wrangel primary lane (71..75.5N, 155..178E) around days 7..19!
        # Day 0 is open water here (static plans straight through!), while a coastal/northern detour stays < 0.20!
        if 5 <= d <= 24:
            amp = 0.82 * math.sin(math.pi * (d - 5) / 19.0)
            tongue = amp * np.exp(-((lat_m2 - 73.2) ** 2 / 3.0 + (lon_m2 - 165.0) ** 2 / 85.0))
            base = np.maximum(base, tongue)
        # Kara Sea / Novaya Zemlya north ice surge around days 12..26 (while Kara Gate stays open!)
        if 10 <= d <= 28:
            amp2 = 0.78 * math.sin(math.pi * (d - 10) / 18.0)
            kara_n = amp2 * np.exp(-((lat_m2 - 77.6) ** 2 / 2.2 + (lon_m2 - 72.0) ** 2 / 80.0))
            base = np.maximum(base, kara_n)
        base[~ocean_ml] = 0.0
        actual_icec[d] = base.astype(np.float16)

    # Synthetic GPU forecasts issued every day with small realistic skill error + uncertainty
    horizons = [3, 7, 10, 14]
    issue_dates = actual_dates[:45]
    M = len(issue_dates)
    rng = np.random.default_rng(42)
    pred_mean = np.zeros((M, 4, 96, 736), dtype=np.float16)
    pred_std = np.zeros((M, 4, 96, 736), dtype=np.float16)
    prob_40 = np.zeros((M, 4, 96, 736), dtype=np.float16)

    for m in range(M):
        for hi, h in enumerate(horizons):
            tgt_i = min(n_days - 1, m + h)
            truth = actual_icec[tgt_i].astype(np.float32)
            noise = rng.normal(0.0, 0.015 * (h / 7.0), size=truth.shape).astype(np.float32)
            pm = np.clip(truth + noise * (truth > 0.05), 0.0, 1.0)
            ps = np.clip(0.02 + 0.06 * (h / 14.0) * (pm > 0.05), 0.0, 0.35)
            p4 = np.clip(1.0 / (1.0 + np.exp(-(pm - 0.40) / np.maximum(0.03, ps))), 0.0, 1.0)
            p4[pm < 0.05] = 0.0
            pred_mean[m, hi] = pm.astype(np.float16)
            pred_std[m, hi] = ps.astype(np.float16)
            prob_40[m, hi] = p4.astype(np.float16)

    provider = ForecastProvider(
        actual_dates=actual_dates,
        actual_icec=actual_icec,
        issue_dates=issue_dates,
        horizons=horizons,
        pred_mean=pred_mean,
        pred_std=pred_std,
        prob_40=prob_40,
    )

    # Synthetic 6 chokepoint masks
    cp_names = [
        "bering_strait", "wrangel_chukchi", "east_siberian",
        "laptev_sannikov", "vilkitsky_strait", "kara_gate",
    ]
    cp_boxes = [
        (64.5, 67.5, 188.0, 194.0),
        (68.5, 73.5, 174.0, 186.0),
        (69.0, 74.5, 150.0, 174.0),
        (72.0, 76.5, 134.0, 150.0),
        (76.5, 79.5, 98.0, 110.0),
        (69.0, 72.5, 55.0, 64.0),
    ]
    cp_masks = np.zeros((6, 96, 736), dtype=bool)
    for k, (la1, la2, lo1, lo2) in enumerate(cp_boxes):
        cp_masks[k] = ocean_ml & (lat_m2 >= la1) & (lat_m2 <= la2) & (lon_m2 >= lo1) & (lon_m2 <= lo2)

    return graph, provider, lat_ml, lon_ml, ocean_ml, actual_icec, cp_names, cp_masks


def run_unit_tests() -> None:
    """Run comprehensive self-contained unit tests for router, navigable windows, and BEP."""
    print("=================================================================")
    print("  ArcticNav-Busan — Routing & BEP Unit Test Verification Suite   ")
    print("=================================================================")

    # 1. Physics curve checks
    assert abs(speed_knots_from_ice(0.00) - 16.0) < 1e-6
    assert abs(speed_knots_from_ice(0.04) - 16.0) < 1e-6
    assert abs(speed_knots_from_ice(0.15) - 14.0) < 1e-6
    assert abs(speed_knots_from_ice(0.40) - 9.5) < 1e-6
    assert abs(speed_knots_from_ice(0.6499) - 4.5) < 0.01
    assert speed_knots_from_ice(0.65, allow_emergency=False) == 0.0
    assert speed_knots_from_ice(0.75, allow_emergency=True) > 1.0
    assert abs(fuel_intensity_mult(0.15) - 1.15) < 1e-6
    assert abs(fuel_intensity_mult(0.3999) - 1.45) < 0.01
    assert abs(fuel_intensity_mult(0.40) - 1.60) < 1e-6
    assert abs(fuel_intensity_mult(0.6499) - 2.30) < 0.01
    assert abs(bc_intensity_mult(0.50) - 5.0) < 1e-6
    print("[PASS] 1. Arc4 Speed-Ice, Fuel Intensity & Black Carbon Physics Curves")

    # 2. Synthetic 192x784 grid + dynamic ice ambush test
    t0 = time.perf_counter()
    graph, provider, lat_ml, lon_ml, ocean_ml, actual_icec, cp_names, cp_masks = _make_synthetic_test_environment()
    build_ms = (time.perf_counter() - t0) * 1000.0
    br, bc, b_node = graph.snap_to_ocean(35.10, 129.04)
    rr, rc, r_node = graph.snap_to_ocean(51.92, 4.48)

    t_h = time.perf_counter()
    h_nm = graph.get_open_water_heuristic_nm(r_node)
    heur_ms = (time.perf_counter() - t_h) * 1000.0
    open_dist_km = h_nm[b_node] * KM_PER_NM
    assert 11500.0 <= open_dist_km <= 15500.0, f"Unrealistic synthetic Busan->Rotterdam NSR dist: {open_dist_km:.1f} km"
    print(
        f"[PASS] 2. Synthetic 192x784 Spherical Graph ({graph.num_edges:,} edges in {build_ms:.0f}ms, "
        f"C-Dijkstra heuristic in {heur_ms:.0f}ms, open-water NSR={open_dist_km:,.1f} km)"
    )

    # 3. Run all 4 NSR strategies on synthetic ice ambush
    comp = compare_all_strategies_for_voyage(graph, provider, "2026-08-22", b_node, r_node, include_trajectories=True)
    print("[PASS] 3. 4-Strategy Dynamic Routing Comparison (Synthetic Ambush Scenario):")
    for s_name in ["static_departure", "ai_dynamic_safe", "ai_eco_routing", "oracle_hindsight"]:
        m = comp["strategies"][s_name]["metrics"]
        assert m is not None and m["land_crossings"] == 0, f"Failed/land crossing in {s_name}"
        assert 12000.0 <= m["distance_km"] <= 16500.0, f"Unrealistic route distance: {m['distance_km']}"
        print(
            f"       {s_name:18s} | dist={m['distance_km']:7.1f} km | days={m['sailing_days']:5.2f}d | "
            f"fuel={m['fuel_total_t']:6.1f}t | CO2={m['co2_t']:6.1f}t | ArcticBC={m['arctic_bc_kg']:6.1f}kg | "
            f"maxIce={m['max_icec']:.3f} | landCross={m['land_crossings']} | {comp['timings_ms'][s_name]:.1f}ms"
        )
    # Verify AI Dynamic outperforms Static on the dynamic Wrangel/Vilkitsky ice ambush!
    m_stat = comp["strategies"]["static_departure"]["metrics"]
    m_ai = comp["strategies"]["ai_dynamic_safe"]["metrics"]
    assert m_ai["max_icec"] <= m_stat["max_icec"] + 0.05, "AI Dynamic should avoid or match Static peak ice"
    assert m_ai["sailing_days"] <= m_stat["sailing_days"] + 0.5, "AI Dynamic should match or beat Static transit time"

    # 4. Optional bonus verification on REAL NOAA lsmask.oisst.nc if present!
    lsmask_path = PROJECT_DIR / "data" / "raw" / "lsmask.oisst.nc"
    if lsmask_path.exists():
        import netCDF4
        with netCDF4.Dataset(lsmask_path) as ds:
            lat_f = np.array(ds.variables["lat"][:])
            lon_f = np.array(ds.variables["lon"][:])
            lsm_f = np.squeeze(np.array(ds.variables["lsmask"][:])) > 0.5
        li = np.where((lat_f >= 34.0) & (lat_f <= 82.0))[0]
        lj = np.where((lon_f >= 0.0) & (lon_f <= 196.0))[0]
        t_r = time.perf_counter()
        real_graph = ArcticRoutingGraph(lat_f[li], lon_f[lj], lsm_f[np.ix_(li, lj)], 96, 48, ml_shape=(96, 736))
        _, _, r_busan = real_graph.snap_to_ocean(35.10, 129.04)
        _, _, r_rott = real_graph.snap_to_ocean(51.92, 4.48)
        t_d = time.perf_counter()
        rh_nm = real_graph.get_open_water_heuristic_nm(r_rott)
        real_open_km = rh_nm[r_busan] * KM_PER_NM
        real_comp = compare_all_strategies_for_voyage(real_graph, provider, "2026-08-22", r_busan, r_rott, include_trajectories=False)
        real_ai = real_comp["strategies"]["ai_dynamic_safe"]["metrics"]
        real_stat = real_comp["strategies"]["static_departure"]["metrics"]
        assert real_ai["land_crossings"] == 0 and real_stat["land_crossings"] == 0
        assert 12500.0 <= real_open_km <= 14800.0, f"Unexpected real NOAA NSR distance: {real_open_km:.1f} km"
        print(
            f"[PASS] 4. REAL NOAA lsmask.oisst.nc Coastline Audit (build {(t_d-t_r)*1000:.0f}ms, "
            f"open-water Busan->Rotterdam={real_open_km:,.1f} km ({real_open_km*NM_PER_KM:,.0f} NM), "
            f"AI Dynamic={real_ai['distance_km']:,.1f} km / {real_ai['sailing_days']:.2f}d in {real_comp['timings_ms']['ai_dynamic_safe']:.1f}ms, "
            f"Static={real_stat['distance_km']:,.1f} km / {real_stat['sailing_days']:.2f}d in {real_comp['timings_ms']['static_departure']:.1f}ms, "
            f"ZERO land crossings!)"
        )
    else:
        print("[SKIP] 4. Real lsmask.oisst.nc not present (pure synthetic check already passed)")

    # 5. Multi-year navigable window check (on synthetic 3-year slice)
    d0_syn = dt.date(2024, 7, 1)
    syn_dates: List[str] = []
    syn_ice: List[np.ndarray] = []
    for yr_off, yr in enumerate([2024, 2025, 2026]):
        for d in range(153):
            cur = dt.date(yr, 7, 1) + dt.timedelta(days=d)
            syn_dates.append(cur.isoformat())
            # Open in Aug-Sep (d=35..100), closed early Jul & Nov
            open_fac = max(0.0, 1.0 - abs(d - 68) / 42.0)
            frame = np.where(ocean_ml, np.clip(0.85 - 0.80 * open_fac - 0.03 * yr_off, 0.0, 0.95), 0.0)
            syn_ice.append(frame.astype(np.float16))
    nav_res = analyze_navigable_windows(
        syn_dates, lat_ml, lon_ml, ocean_ml, np.stack(syn_ice, axis=0), cp_names, cp_masks
    )
    assert nav_res["num_years"] == 3
    assert nav_res["yearly"][-1]["solo_arc4_40"]["passable_days"] > 30
    print(
        f"[PASS] 5. Multi-Year Navigable Window Engine ({nav_res['num_years']} yrs in {nav_res['compute_seconds']}s, "
        f"2026 solo-Arc4 window={nav_res['yearly'][-1]['solo_arc4_40']['passable_days']}d, "
        f"verdict={nav_res['panstar_2026_verdict']['verdict_grade']})"
    )

    # 6. BEP & Port Economics unit test suite
    bep_analysis = bep_model.run_bep_unit_tests(verbose=True)
    # Verify JSON serializability with zero NaN/Inf
    serialized = json.dumps(_sanitize_json({"routing": comp, "windows": nav_res, "bep": bep_analysis}), allow_nan=False)
    assert len(serialized) > 5000
    print(f"[PASS] 6. Strict JSON serialization verified ({len(serialized)/1024:.1f} KB, allow_nan=False)")
    print("=================================================================")
    print("  ALL ROUTING, WINDOW, BEP & PORT ECONOMICS UNIT TESTS PASSED!   ")
    print("=================================================================")


def main() -> None:
    parser = argparse.ArgumentParser(description="ArcticNav-Busan 3D Time-Dependent Router & BEP Engine")
    parser.add_argument(
        "--unit-test",
        action="store_true",
        help="Run self-contained unit tests (synthetic 192x784 grid + BEP + Port Economics audit).",
    )
    args = parser.parse_args()
    if args.unit_test:
        run_unit_tests()
    else:
        run_full_pipeline()


if __name__ == "__main__":
    main()
