"""Stage 2: RTX 5060 GPU Physics Engine, 30,000-Track Monte Carlo, PyTorch AI Models & Web Data Bundle.

Run with the classroom CUDA venv (do NOT install extra packages into .venv):
    C:\\ocean-ai\\.venv\\Scripts\\python.exe C:\\ocean-ai\\work\\creations\\typhoon-fuel-map\\scripts\\02_gpu_analytics_and_ai.py
"""

from __future__ import annotations

import base64
import json
import math
import time
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import numpy as np
import pandas as pd
import psutil
import torch
import torch.nn as nn
import torch.nn.functional as F

# ---------------------------------------------------------------------------
# Paths & Reproducibility
# ---------------------------------------------------------------------------
SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_DIR = SCRIPT_DIR.parent
PROCESSED_DIR = PROJECT_DIR / "data" / "processed"
OUTPUTS_DIR = PROJECT_DIR / "outputs"
WEB_DATA_DIR = PROJECT_DIR / "web_data"

YEARS = [2023, 2024, 2025]
SEED = 42
np.random.seed(SEED)
torch.manual_seed(SEED)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)

DEVICE = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

# Quantization parameters for web_data uint8 grids
SST_Q_MIN, SST_Q_MAX, LAND_VAL = 0.0, 35.0, 255
AI_Q_MIN, AI_Q_MAX = 0.0, 1.0

# Canonical zones
ZONES = {
    "wnp_mdr": {"label": "WNP Main Dev. Region", "lat": (10.0, 30.0), "lon": (120.0, 160.0)},
    "korea_approach": {"label": "Korea Approach (Okinawa-Jeju-Strait)", "lat": (25.0, 36.0), "lon": (122.0, 134.0)},
    "korea_coastal": {"label": "Korea Coastal Waters", "lat": (32.0, 38.0), "lon": (124.0, 132.0)},
}

# Canonical approach corridors (waypoints lat, lon)
CORRIDORS = {
    "korea_strait": {
        "label_en": "Korea Strait (Busan/Jeju)",
        "label_ko": "대한해협 (필리핀해→오키나와→제주→부산)",
        "waypoints": [(18.0, 134.0), (26.0, 128.0), (33.0, 126.5), (35.2, 129.2)],
        "is_korea": True,
        "color": "#e11d48",
    },
    "west_sea": {
        "label_en": "West Sea (Yellow Sea)",
        "label_ko": "서해 북상 (필리핀해→동중국해→서해)",
        "waypoints": [(19.0, 130.0), (27.0, 125.0), (33.2, 125.0), (36.5, 125.2)],
        "is_korea": True,
        "color": "#f59e0b",
    },
    "east_sea": {
        "label_en": "East Sea (Kyushu)",
        "label_ko": "동해 관통 (오키나와 동쪽→규슈→동해)",
        "waypoints": [(23.0, 134.0), (31.0, 132.0), (35.2, 129.8), (38.5, 131.0)],
        "is_korea": True,
        "color": "#0284c7",
    },
    "taiwan_scs": {
        "label_en": "Taiwan / S. East China Sea",
        "label_ko": "대만/남중국해 (필리핀해→대만→동중국해 남부)",
        "waypoints": [(16.0, 136.0), (21.5, 123.0), (25.5, 120.5), (29.0, 122.5)],
        "is_korea": False,
        "color": "#10b981",
    },
}

# Configure matplotlib fonts (Korean-capable on Windows)
plt.rcParams["font.family"] = ["Malgun Gothic", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False


# ---------------------------------------------------------------------------
# Generic Helpers
# ---------------------------------------------------------------------------
def sanitize_for_json(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {str(k): sanitize_for_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [sanitize_for_json(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return sanitize_for_json(obj.tolist())
    if isinstance(obj, (np.floating, float)):
        val = float(obj)
        return None if (math.isnan(val) or math.isinf(val)) else val
    if isinstance(obj, (np.integer, int)):
        return int(obj)
    if isinstance(obj, (np.bool_, bool)):
        return bool(obj)
    return obj


def dump_json(path: Path, obj: Any, indent: int | None = None) -> None:
    clean = sanitize_for_json(obj)
    text = json.dumps(clean, ensure_ascii=False, allow_nan=False, indent=indent)
    path.write_text(text, encoding="utf-8")


def haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    r = 6371.0
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp = math.radians(lat2 - lat1)
    dl = math.radians(lon2 - lon1)
    a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2.0 * r * math.asin(math.sqrt(min(1.0, a)))


def interpolate_polyline(waypoints: list[tuple[float, float]], n_points: int) -> np.ndarray:
    """Arc-length parameterized interpolation of a list of (lat, lon) waypoints."""
    pts = np.asarray(waypoints, dtype=np.float64)
    diffs = np.diff(pts, axis=0)
    seg_lens = np.sqrt(np.sum(diffs**2, axis=1))
    cum = np.concatenate([[0.0], np.cumsum(seg_lens)])
    total = cum[-1]
    targets = np.linspace(0.0, total, n_points)
    lat_i = np.interp(targets, cum, pts[:, 0])
    lon_i = np.interp(targets, cum, pts[:, 1])
    return np.stack([lat_i, lon_i], axis=1)


def roc_auc_score_np(y_true: np.ndarray, y_score: np.ndarray) -> float:
    y_true = np.asarray(y_true, dtype=np.int64)
    y_score = np.asarray(y_score, dtype=np.float64)
    n_pos = int(np.sum(y_true == 1))
    n_neg = int(np.sum(y_true == 0))
    if n_pos == 0 or n_neg == 0:
        return 0.5
    order = np.argsort(y_score)
    ranks = np.empty_like(order, dtype=np.float64)
    ranks[order] = np.arange(1, len(y_score) + 1, dtype=np.float64)
    # Handle ties with average rank
    s_sorted = y_score[order]
    i = 0
    while i < len(s_sorted):
        j = i + 1
        while j < len(s_sorted) and s_sorted[j] == s_sorted[i]:
            j += 1
        if j - i > 1:
            avg = 0.5 * (i + 1 + j)
            ranks[order[i:j]] = avg
        i = j
    sum_pos = float(np.sum(ranks[y_true == 1]))
    return (sum_pos - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg)


def roc_curve_np(y_true: np.ndarray, y_score: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    order = np.argsort(-y_score)
    y_sorted = y_true[order]
    tps = np.cumsum(y_sorted == 1)
    fps = np.cumsum(y_sorted == 0)
    tpr = np.concatenate([[0.0], tps / max(1, tps[-1])])
    fpr = np.concatenate([[0.0], fps / max(1, fps[-1])])
    return fpr, tpr


def pr_auc_score_np(y_true: np.ndarray, y_score: np.ndarray) -> tuple[float, np.ndarray, np.ndarray]:
    order = np.argsort(-y_score)
    y_sorted = y_true[order]
    tps = np.cumsum(y_sorted == 1)
    fps = np.cumsum(y_sorted == 0)
    n_pos = max(1, int(np.sum(y_true == 1)))
    precision = tps / np.maximum(1, tps + fps)
    recall = tps / n_pos
    precision = np.concatenate([[1.0], precision])
    recall = np.concatenate([[0.0], recall])
    ap = float(np.sum((recall[1:] - recall[:-1]) * precision[1:]))
    return ap, recall, precision


def best_f1_threshold(y_true: np.ndarray, y_score: np.ndarray) -> tuple[float, float]:
    best_th, best_f1 = 0.5, 0.0
    for th in np.linspace(0.05, 0.95, 91):
        pred = (y_score >= th).astype(np.int64)
        tp = int(np.sum((pred == 1) & (y_true == 1)))
        fp = int(np.sum((pred == 1) & (y_true == 0)))
        fn = int(np.sum((pred == 0) & (y_true == 1)))
        denom = 2 * tp + fp + fn
        f1 = (2 * tp / denom) if denom > 0 else 0.0
        if f1 > best_f1:
            best_f1 = f1
            best_th = float(th)
    return best_th, best_f1


def f1_at_threshold(y_true: np.ndarray, y_score: np.ndarray, th: float) -> float:
    pred = (y_score >= th).astype(np.int64)
    tp = int(np.sum((pred == 1) & (y_true == 1)))
    fp = int(np.sum((pred == 1) & (y_true == 0)))
    fn = int(np.sum((pred == 0) & (y_true == 1)))
    denom = 2 * tp + fp + fn
    return (2 * tp / denom) if denom > 0 else 0.0


def brier_score_np(y_true: np.ndarray, y_score: np.ndarray) -> float:
    return float(np.mean((y_score - y_true) ** 2))


def regression_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    err = y_pred - y_true
    mae = float(np.mean(np.abs(err)))
    rmse = float(np.sqrt(np.mean(err**2)))
    ss_res = float(np.sum(err**2))
    ss_tot = float(np.sum((y_true - np.mean(y_true)) ** 2))
    r2 = (1.0 - ss_res / ss_tot) if ss_tot > 0 else 0.0
    sign_acc = float(np.mean((y_pred > 0) == (y_true > 0)))
    return {
        "mae_kt": round(mae, 3),
        "rmse_kt": round(rmse, 3),
        "r2": round(r2, 4),
        "sign_acc": round(sign_acc, 4),
    }


def fit_logistic_1d(x: np.ndarray, y: np.ndarray, epochs: int = 400, lr: float = 0.2) -> tuple[float, float, float, float]:
    """Fit simple SST-only logistic regression on CPU (mean/std normalized)."""
    mu, sd = float(np.mean(x)), float(np.std(x) + 1e-6)
    xn = torch.tensor((x - mu) / sd, dtype=torch.float32)
    yt = torch.tensor(y, dtype=torch.float32)
    w = torch.zeros(1, requires_grad=True)
    b = torch.zeros(1, requires_grad=True)
    pos_w = torch.tensor([float(np.sum(y == 0)) / max(1.0, float(np.sum(y == 1)))])
    opt = torch.optim.Adam([w, b], lr=lr)
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=pos_w)
    for _ in range(epochs):
        opt.zero_grad()
        loss = loss_fn(xn * w + b, yt)
        loss.backward()
        opt.step()
    return float(w.item()), float(b.item()), mu, sd


def fit_linear_np(X: np.ndarray, y: np.ndarray, ridge: float = 1e-3) -> dict[str, Any]:
    mu = np.mean(X, axis=0)
    sd = np.std(X, axis=0) + 1e-6
    Xn = (X - mu) / sd
    Xb = np.concatenate([Xn, np.ones((len(Xn), 1))], axis=1)
    I = np.eye(Xb.shape[1])
    I[-1, -1] = 0.0
    coef = np.linalg.solve(Xb.T @ Xb + ridge * I, Xb.T @ y)
    return {
        "weights": coef[:-1].tolist(),
        "intercept": float(coef[-1]),
        "mean": mu.tolist(),
        "std": sd.tolist(),
    }


def predict_linear_np(model: dict[str, Any], X: np.ndarray) -> np.ndarray:
    mu = np.asarray(model["mean"], dtype=np.float64)
    sd = np.asarray(model["std"], dtype=np.float64)
    w = np.asarray(model["weights"], dtype=np.float64)
    b = float(model["intercept"])
    return ((X - mu) / sd) @ w + b


# ---------------------------------------------------------------------------
# Section 1: GPU Physics Engine & Benchmark
# ---------------------------------------------------------------------------
def build_sobel_kernels(device: torch.device) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    kx = torch.tensor([[-1.0, 0.0, 1.0], [-2.0, 0.0, 2.0], [-1.0, 0.0, 1.0]], device=device, dtype=torch.float32) / 8.0
    ky = torch.tensor([[-1.0, -2.0, -1.0], [0.0, 0.0, 0.0], [1.0, 2.0, 1.0]], device=device, dtype=torch.float32) / 8.0
    ones = torch.ones((3, 3), device=device, dtype=torch.float32)
    return kx.view(1, 1, 3, 3), ky.view(1, 1, 3, 3), ones.view(1, 1, 3, 3)


def compute_physics_fields(
    sst_t: torch.Tensor,
    mask_f: torch.Tensor,
    eroded_mask_f: torch.Tensor,
    kx: torch.Tensor,
    ky: torch.Tensor,
    res_deg: float = 0.25,
) -> dict[str, torch.Tensor]:
    """Compute fuel, masked Sobel |grad SST|, and 3d/7d cold-wake fields on CPU or GPU."""
    # sst_t: (T, H, W), land already zeroed
    fuel265 = torch.clamp(sst_t - 26.5, min=0.0) * mask_f
    fuel280 = torch.clamp(sst_t - 28.0, min=0.0) * mask_f
    fuel290 = torch.clamp(sst_t - 29.0, min=0.0) * mask_f

    padded = F.pad(sst_t.unsqueeze(1), (1, 1, 1, 1), mode="replicate")
    gx = F.conv2d(padded, kx).squeeze(1) / res_deg
    gy = F.conv2d(padded, ky).squeeze(1) / res_deg
    grad_sst = torch.sqrt(gx * gx + gy * gy + 1e-12) * eroded_mask_f

    delta_3d = torch.zeros_like(sst_t)
    delta_3d[3:] = (sst_t[3:] - sst_t[:-3]) * mask_f
    delta_7d = torch.zeros_like(sst_t)
    delta_7d[7:] = (sst_t[7:] - sst_t[:-7]) * mask_f

    return {
        "fuel265": fuel265,
        "fuel280": fuel280,
        "fuel290": fuel290,
        "grad_sst": grad_sst,
        "delta_3d": delta_3d,
        "delta_7d": delta_7d,
    }


def make_grid_coords(
    t_idx: torch.Tensor,
    lat: torch.Tensor,
    lon: torch.Tensor,
    n_t: int,
    lat_min: float,
    lat_max: float,
    lon_min: float,
    lon_max: float,
) -> torch.Tensor:
    """Normalized 5D grid_sample coordinates (x=lon, y=lat, z=time) in [-1, 1]."""
    x = 2.0 * (lon - lon_min) / (lon_max - lon_min) - 1.0
    y = 2.0 * (lat - lat_min) / (lat_max - lat_min) - 1.0
    z = 2.0 * (t_idx / float(n_t - 1)) - 1.0
    return torch.stack([x, y, z], dim=-1)


def sample_3d_exact_day(
    field_thw: torch.Tensor,
    t_idx: torch.Tensor,
    lat: torch.Tensor,
    lon: torch.Tensor,
    lat_min: float,
    lat_max: float,
    lon_min: float,
    lon_max: float,
) -> torch.Tensor:
    """Sample (T, H, W) field at integer day t_idx and bilinear (lat, lon) via 5D grid_sample."""
    n_t = field_thw.shape[0]
    coords = make_grid_coords(t_idx.float(), lat, lon, n_t, lat_min, lat_max, lon_min, lon_max)
    # Reshape coords to (1, 1, N, L, 3)
    grid = coords.view(1, 1, coords.shape[0], coords.shape[1], 3)
    vol = field_thw.view(1, 1, n_t, field_thw.shape[1], field_thw.shape[2])
    out = F.grid_sample(vol, grid, mode="bilinear", padding_mode="border", align_corners=True)
    return out.view(coords.shape[0], coords.shape[1])


def sample_3d_exact_day_masked(
    sst_thw: torch.Tensor,
    mask_thw: torch.Tensor,
    t_idx: torch.Tensor,
    lat: torch.Tensor,
    lon: torch.Tensor,
    lat_min: float,
    lat_max: float,
    lon_min: float,
    lon_max: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Mask-normalized bilinear sampling on (T, H, W) so land=0 never drags down coastal SST."""
    sampled_sst = sample_3d_exact_day(sst_thw, t_idx, lat, lon, lat_min, lat_max, lon_min, lon_max)
    sampled_mask = sample_3d_exact_day(mask_thw, t_idx, lat, lon, lat_min, lat_max, lon_min, lon_max)
    sst_norm = sampled_sst / sampled_mask.clamp(min=1e-6)
    return sst_norm, sampled_mask


def benchmark_physics_and_mc(
    sst_np: np.ndarray,
    mask_np: np.ndarray,
    mc_t_np: np.ndarray,
    mc_lat_np: np.ndarray,
    mc_lon_np: np.ndarray,
    lat_min: float,
    lat_max: float,
    lon_min: float,
    lon_max: float,
) -> dict[str, Any]:
    print("=== Section 1: CPU vs RTX 5060 GPU Benchmark ===")
    cpu = torch.device("cpu")
    sst_clean = np.nan_to_num(sst_np, nan=0.0).astype(np.float32)

    # CPU physics
    sst_c = torch.from_numpy(sst_clean).to(cpu)
    mask_c = torch.from_numpy(mask_np.astype(np.float32)).to(cpu)
    mask_c_exp = mask_c.unsqueeze(0).expand_as(sst_c)
    kx_c, ky_c, ones_c = build_sobel_kernels(cpu)
    eroded_c = (F.conv2d(mask_c.view(1, 1, *mask_c.shape), ones_c, padding=1).squeeze() >= 8.999).float()
    # Warmup
    _ = compute_physics_fields(sst_c, mask_c, eroded_c, kx_c, ky_c)
    t0 = time.perf_counter()
    for _ in range(3):
        _ = compute_physics_fields(sst_c, mask_c, eroded_c, kx_c, ky_c)
    cpu_phys_ms = (time.perf_counter() - t0) * 1000.0 / 3.0

    # GPU physics
    sst_g = torch.from_numpy(sst_clean).to(DEVICE)
    torch.cuda.reset_peak_memory_stats(DEVICE)
    mask_g = torch.from_numpy(mask_np.astype(np.float32)).to(DEVICE)
    mask_g_exp = mask_g.unsqueeze(0).expand_as(sst_g)
    kx_g, ky_g, ones_g = build_sobel_kernels(DEVICE)
    eroded_g = (F.conv2d(mask_g.view(1, 1, *mask_g.shape), ones_g, padding=1).squeeze() >= 8.999).float()
    for _ in range(3):
        _ = compute_physics_fields(sst_g, mask_g, eroded_g, kx_g, ky_g)
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(10):
        _ = compute_physics_fields(sst_g, mask_g, eroded_g, kx_g, ky_g)
    torch.cuda.synchronize()
    gpu_phys_ms = (time.perf_counter() - t0) * 1000.0 / 10.0

    # CPU Monte Carlo 30,000-track mask-normalized sampling
    mc_t_c = torch.from_numpy(mc_t_np).to(cpu)
    mc_lat_c = torch.from_numpy(mc_lat_np).to(cpu)
    mc_lon_c = torch.from_numpy(mc_lon_np).to(cpu)
    _ = sample_3d_exact_day_masked(sst_c, mask_c_exp, mc_t_c, mc_lat_c, mc_lon_c, lat_min, lat_max, lon_min, lon_max)
    t0 = time.perf_counter()
    for _ in range(3):
        _ = sample_3d_exact_day_masked(sst_c, mask_c_exp, mc_t_c, mc_lat_c, mc_lon_c, lat_min, lat_max, lon_min, lon_max)
    cpu_mc_ms = (time.perf_counter() - t0) * 1000.0 / 3.0

    # GPU Monte Carlo 30,000-track mask-normalized sampling
    mc_t_g = torch.from_numpy(mc_t_np).to(DEVICE)
    mc_lat_g = torch.from_numpy(mc_lat_np).to(DEVICE)
    mc_lon_g = torch.from_numpy(mc_lon_np).to(DEVICE)
    for _ in range(5):
        _ = sample_3d_exact_day_masked(sst_g, mask_g_exp, mc_t_g, mc_lat_g, mc_lon_g, lat_min, lat_max, lon_min, lon_max)
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(20):
        _ = sample_3d_exact_day_masked(sst_g, mask_g_exp, mc_t_g, mc_lat_g, mc_lon_g, lat_min, lat_max, lon_min, lon_max)
    torch.cuda.synchronize()
    gpu_mc_ms = (time.perf_counter() - t0) * 1000.0 / 20.0

    peak_vram_mb = torch.cuda.max_memory_allocated(DEVICE) / (1024.0 * 1024.0)
    bench = {
        "device_name": torch.cuda.get_device_name(DEVICE),
        "torch_version": torch.__version__,
        "cuda_version": torch.version.cuda,
        "cpu_cores": int(psutil.cpu_count(logical=True) or 0),
        "physics_kernel": {
            "description": "Full (1096, 200, 280) fuel265/280/290 + masked Sobel |grad SST| + 3d/7d cold wake",
            "cpu_ms": round(cpu_phys_ms, 2),
            "gpu_ms": round(gpu_phys_ms, 2),
            "speedup_x": round(cpu_phys_ms / max(1e-6, gpu_phys_ms), 2),
        },
        "monte_carlo_30k": {
            "description": "30,000 tracks x 29 steps batched bilinear 3D grid_sample",
            "cpu_ms": round(cpu_mc_ms, 2),
            "gpu_ms": round(gpu_mc_ms, 2),
            "speedup_x": round(cpu_mc_ms / max(1e-6, gpu_mc_ms), 2),
        },
        "peak_vram_mb": round(peak_vram_mb, 1),
    }
    print(
        f"  Physics: CPU={bench['physics_kernel']['cpu_ms']} ms vs "
        f"GPU={bench['physics_kernel']['gpu_ms']} ms ({bench['physics_kernel']['speedup_x']}x)"
    )
    print(
        f"  MC 30k : CPU={bench['monte_carlo_30k']['cpu_ms']} ms vs "
        f"GPU={bench['monte_carlo_30k']['gpu_ms']} ms ({bench['monte_carlo_30k']['speedup_x']}x)"
    )
    print(f"  Peak VRAM (bench): {bench['peak_vram_mb']} MB")
    return bench


# ---------------------------------------------------------------------------
# Section 2: Fuel Highway Daily & Yearly/Monthly Summary
# ---------------------------------------------------------------------------
def compute_fuel_highway(
    sst_np: np.ndarray,
    mask_np: np.ndarray,
    lat_np: np.ndarray,
    lon_np: np.ndarray,
    dates: list[str],
    storms: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], dict[str, Any], list[dict[str, Any]]]:
    print("\n=== Section 2: Fuel Highway & Real Typhoon Reality-Check ===")
    n_t = len(dates)

    # Pre-index active storm activity per date
    active_by_date: dict[str, list[dict[str, Any]]] = {d: [] for d in dates}
    genesis_by_date: dict[str, list[str]] = {d: [] for d in dates}
    for s in storms:
        if s["start_date"] in genesis_by_date:
            genesis_by_date[s["start_date"]].append(s["sid"])
        for d_str, dp in s["daily_positions"].items():
            if d_str in active_by_date:
                active_by_date[d_str].append(
                    {
                        "sid": s["sid"],
                        "wind_kt": dp.get("wind_kt"),
                        "korea_impact": s["korea_impact"],
                    }
                )

    # Precompute zone masks
    zone_masks: dict[str, np.ndarray] = {}
    for zk, zcfg in ZONES.items():
        lm = (lat_np >= zcfg["lat"][0]) & (lat_np <= zcfg["lat"][1])
        om = (lon_np >= zcfg["lon"][0]) & (lon_np <= zcfg["lon"][1])
        zone_masks[zk] = mask_np & np.outer(lm, om)

    # Corridor 124E..132E for northernmost latitude >= 26.5 and >= 28.0 (min 3 ocean cells)
    corr_lon_mask = (lon_np >= 124.0) & (lon_np <= 132.0)
    corr_ocean = mask_np[:, corr_lon_mask]

    daily_records: list[dict[str, Any]] = []
    for t in range(n_t):
        d_str = dates[t]
        grid = sst_np[t]
        rec: dict[str, Any] = {
            "t": t,
            "date": d_str,
            "year": int(d_str[:4]),
            "month": int(d_str[5:7]),
        }
        for zk, zmask in zone_masks.items():
            vals = grid[zmask]
            rec[zk] = {
                "mean_sst": round(float(np.mean(vals)), 3),
                "max_sst": round(float(np.max(vals)), 3),
                "pct_ge265": round(float(np.mean(vals >= 26.5) * 100.0), 2),
                "pct_ge280": round(float(np.mean(vals >= 28.0) * 100.0), 2),
                "pct_ge290": round(float(np.mean(vals >= 29.0) * 100.0), 2),
                "mean_fuel265": round(float(np.mean(np.maximum(vals - 26.5, 0.0))), 3),
            }

        sub_corr = grid[:, corr_lon_mask]
        ge265_cnt = np.sum((sub_corr >= 26.5) & corr_ocean, axis=1)
        ge280_cnt = np.sum((sub_corr >= 28.0) & corr_ocean, axis=1)
        idx265 = np.where(ge265_cnt >= 3)[0]
        idx280 = np.where(ge280_cnt >= 3)[0]
        rec["north_lat_265"] = round(float(lat_np[idx265[-1]]), 3) if idx265.size > 0 else None
        rec["north_lat_280"] = round(float(lat_np[idx280[-1]]), 3) if idx280.size > 0 else None

        acts = active_by_date[d_str]
        winds = [a["wind_kt"] for a in acts if a["wind_kt"] is not None]
        rec["active_storm_sids"] = [a["sid"] for a in acts]
        rec["active_storm_count"] = len(acts)
        rec["active_max_wind_kt"] = round(float(max(winds)), 1) if winds else None
        rec["genesis_sids"] = genesis_by_date[d_str]
        rec["korea_impact_active"] = any(a["korea_impact"] for a in acts)
        daily_records.append(rec)

    # Yearly summaries
    yearly_summary: dict[str, Any] = {}
    for yr in YEARS:
        dr = [r for r in daily_records if r["year"] == yr]
        ys = [s for s in storms if s["season"] == yr]
        aug = [r for r in dr if r["month"] == 8]
        jjaso = [r for r in dr if 6 <= r["month"] <= 10]
        lats28 = [r["north_lat_280"] for r in dr if r["north_lat_280"] is not None]
        lats265 = [r["north_lat_265"] for r in dr if r["north_lat_265"] is not None]
        yearly_summary[str(yr)] = {
            "total_storms": len(ys),
            "named_storms": sum(1 for s in ys if s["named"]),
            "ty_sty_count": sum(1 for s in ys if s["category"] in ("TY", "STY")),
            "sty_count": sum(1 for s in ys if s["category"] == "STY"),
            "korea_impact_count": sum(1 for s in ys if s["korea_impact"]),
            "active_storm_days": sum(r["active_storm_count"] for r in dr),
            "days_with_active_storm": sum(1 for r in dr if r["active_storm_count"] > 0),
            "korea_approach_days_mean_ge265": sum(1 for r in dr if r["korea_approach"]["mean_sst"] >= 26.5),
            "korea_approach_days_mean_ge280": sum(1 for r in dr if r["korea_approach"]["mean_sst"] >= 28.0),
            "korea_approach_days_area50_ge265": sum(1 for r in dr if r["korea_approach"]["pct_ge265"] >= 50.0),
            "korea_approach_days_area50_ge280": sum(1 for r in dr if r["korea_approach"]["pct_ge280"] >= 50.0),
            "korea_coastal_aug_mean_sst": round(float(np.mean([r["korea_coastal"]["mean_sst"] for r in aug])), 2),
            "korea_approach_aug_mean_sst": round(float(np.mean([r["korea_approach"]["mean_sst"] for r in aug])), 2),
            "korea_approach_jjaso_mean_sst": round(float(np.mean([r["korea_approach"]["mean_sst"] for r in jjaso])), 2),
            "wnp_mdr_jjaso_mean_sst": round(float(np.mean([r["wnp_mdr"]["mean_sst"] for r in jjaso])), 2),
            "korea_approach_jjaso_pct_ge280": round(float(np.mean([r["korea_approach"]["pct_ge280"] for r in jjaso])), 2),
            "korea_approach_jjaso_pct_ge290": round(float(np.mean([r["korea_approach"]["pct_ge290"] for r in jjaso])), 2),
            "peak_north_lat_265": round(max(lats265), 3) if lats265 else None,
            "peak_north_lat_280": round(max(lats28), 3) if lats28 else None,
            "days_280_reaches_32n": sum(1 for la in lats28 if la >= 32.0),
        }
        ys_row = yearly_summary[str(yr)]
        print(
            f"  {yr}: KA mean>=26.5d={ys_row['korea_approach_days_mean_ge265']}, "
            f"mean>=28.0d={ys_row['korea_approach_days_mean_ge280']}, "
            f"peak28N={ys_row['peak_north_lat_280']}, Aug Coastal={ys_row['korea_coastal_aug_mean_sst']}C | "
            f"storms={ys_row['total_storms']} (TY+STY={ys_row['ty_sty_count']}, KR={ys_row['korea_impact_count']})"
        )

    # Monthly summary (year x month)
    monthly_summary: list[dict[str, Any]] = []
    for yr in YEARS:
        for mo in range(1, 13):
            dr = [r for r in daily_records if r["year"] == yr and r["month"] == mo]
            gen = sum(len(r["genesis_sids"]) for r in dr)
            monthly_summary.append(
                {
                    "year": yr,
                    "month": mo,
                    "wnp_mdr_mean_sst": round(float(np.mean([r["wnp_mdr"]["mean_sst"] for r in dr])), 2),
                    "korea_approach_mean_sst": round(float(np.mean([r["korea_approach"]["mean_sst"] for r in dr])), 2),
                    "korea_coastal_mean_sst": round(float(np.mean([r["korea_coastal"]["mean_sst"] for r in dr])), 2),
                    "korea_approach_pct_ge280": round(float(np.mean([r["korea_approach"]["pct_ge280"] for r in dr])), 1),
                    "active_storm_days": sum(r["active_storm_count"] for r in dr),
                    "genesis_count": gen,
                }
            )
    return daily_records, yearly_summary, monthly_summary


# ---------------------------------------------------------------------------
# Section 3: GPU Parallel Monte Carlo Corridor Simulation (30,000 Tracks)
# ---------------------------------------------------------------------------
def build_monte_carlo_tracks(dates: list[str], n_per_corridor_year: int = 2500) -> dict[str, np.ndarray]:
    """Generate 30,000 perturbed Jun-Oct tracks (2,500 x 4 corridors x 3 years)."""
    rng = np.random.default_rng(SEED)
    max_steps = 29  # 7 days * 4 (6-hourly) + 1
    corridor_names = list(CORRIDORS.keys())
    total_tracks = n_per_corridor_year * len(corridor_names) * len(YEARS)

    mc_t = np.zeros((total_tracks, max_steps), dtype=np.int32)
    mc_lat = np.zeros((total_tracks, max_steps), dtype=np.float32)
    mc_lon = np.zeros((total_tracks, max_steps), dtype=np.float32)
    mc_valid = np.zeros((total_tracks, max_steps), dtype=np.bool_)
    mc_year = np.zeros(total_tracks, dtype=np.int32)
    mc_month = np.zeros(total_tracks, dtype=np.int32)
    mc_corr = np.zeros(total_tracks, dtype=np.int32)

    date_to_idx = {d: i for i, d in enumerate(dates)}
    # Candidate start dates: Jun 1 .. Oct 24 of each year
    start_candidates: dict[int, list[int]] = {}
    for yr in YEARS:
        s0 = date_to_idx[f"{yr}-06-01"]
        s1 = date_to_idx[f"{yr}-10-24"]
        start_candidates[yr] = list(range(s0, s1 + 1))

    cursor = 0
    for ci, cname in enumerate(corridor_names):
        wps = CORRIDORS[cname]["waypoints"]
        for yr in YEARS:
            cands = np.array(start_candidates[yr], dtype=np.int32)
            for _ in range(n_per_corridor_year):
                t0 = int(rng.choice(cands))
                dur_days = float(rng.uniform(4.0, 7.0))
                n_steps = int(round(dur_days * 4.0)) + 1
                n_steps = min(max_steps, max(17, n_steps))
                base = interpolate_polyline(wps, n_steps)
                # Gaussian lateral jitter (smooth start-to-end offset + slight wiggle)
                lat_off = rng.normal(0.0, 1.0)
                lon_off = rng.normal(0.0, 1.5)
                wiggle_lat = np.cumsum(rng.normal(0.0, 0.12, size=n_steps))
                wiggle_lon = np.cumsum(rng.normal(0.0, 0.15, size=n_steps))
                lat_tr = np.clip(base[:, 0] + lat_off + wiggle_lat, 0.125, 49.875)
                lon_tr = np.clip(base[:, 1] + lon_off + wiggle_lon, 105.125, 174.875)
                t_steps = t0 + (np.arange(n_steps) // 4)
                t_steps = np.clip(t_steps, 0, len(dates) - 1)

                mc_t[cursor, :n_steps] = t_steps
                mc_lat[cursor, :n_steps] = lat_tr
                mc_lon[cursor, :n_steps] = lon_tr
                mc_valid[cursor, :n_steps] = True
                # Pad remaining steps safely
                mc_t[cursor, n_steps:] = t_steps[-1]
                mc_lat[cursor, n_steps:] = lat_tr[-1]
                mc_lon[cursor, n_steps:] = lon_tr[-1]

                mc_year[cursor] = yr
                mc_month[cursor] = int(dates[t0][5:7])
                mc_corr[cursor] = ci
                cursor += 1

    return {
        "t": mc_t,
        "lat": mc_lat,
        "lon": mc_lon,
        "valid": mc_valid,
        "year": mc_year,
        "month": mc_month,
        "corr": mc_corr,
    }


def run_monte_carlo_gpu(
    sst_g: torch.Tensor,
    mask_g: torch.Tensor,
    mc: dict[str, np.ndarray],
    lat_min: float,
    lat_max: float,
    lon_min: float,
    lon_max: float,
) -> tuple[dict[str, Any], np.ndarray]:
    print("\n=== Section 3: GPU Parallel Monte Carlo Corridor Simulation (30,000 Tracks) ===")
    t_g = torch.from_numpy(mc["t"]).to(DEVICE)
    lat_g = torch.from_numpy(mc["lat"]).to(DEVICE)
    lon_g = torch.from_numpy(mc["lon"]).to(DEVICE)
    valid_g = torch.from_numpy(mc["valid"]).to(DEVICE)

    with torch.no_grad():
        mask_exp = mask_g.unsqueeze(0).expand_as(sst_g)
        sampled_sst, sampled_mask = sample_3d_exact_day_masked(
            sst_g, mask_exp, t_g, lat_g, lon_g, lat_min, lat_max, lon_min, lon_max
        )
        ocean_valid = valid_g & (sampled_mask >= 0.25)
        f265 = torch.clamp(sampled_sst - 26.5, min=0.0) * ocean_valid.float()
        f280 = torch.clamp(sampled_sst - 28.0, min=0.0) * ocean_valid.float()
        # Accumulated excess fuel (degC * days), dt = 0.25 day (6-hourly)
        acc_f265 = (f265.sum(dim=1) * 0.25).cpu().numpy()
        acc_f280 = (f280.sum(dim=1) * 0.25).cpu().numpy()
        sst_np_s = sampled_sst.cpu().numpy()
        ocean_np_s = ocean_valid.cpu().numpy()

    corridor_names = list(CORRIDORS.keys())
    results: dict[str, Any] = {"by_corridor_year": {}, "by_corridor_year_month": {}}

    for ci, cname in enumerate(corridor_names):
        is_kr = CORRIDORS[cname]["is_korea"]
        results["by_corridor_year"][cname] = {}
        results["by_corridor_year_month"][cname] = {}
        for yr in YEARS:
            sel = (mc["corr"] == ci) & (mc["year"] == yr)
            idxs = np.where(sel)[0]
            f265_s = acc_f265[idxs]
            f280_s = acc_f280[idxs]

            # Retention at final/Jeju approach segment
            ret265_list, ret280_list = [], []
            for k in idxs:
                ov = ocean_np_s[k]
                if not np.any(ov):
                    continue
                if is_kr:
                    app = ov & (mc["lat"][k] >= 32.0)
                    if not np.any(app):
                        app = ov
                else:
                    n_v = int(np.sum(mc["valid"][k]))
                    start_app = max(0, int(0.75 * n_v))
                    app = ov.copy()
                    app[:start_app] = False
                    if not np.any(app):
                        app = ov
                end_mean = float(np.mean(sst_np_s[k, app]))
                ret265_list.append(1.0 if end_mean >= 26.5 else 0.0)
                ret280_list.append(1.0 if end_mean >= 28.0 else 0.0)

            entry = {
                "n_tracks": int(len(idxs)),
                "fuel265_mean": round(float(np.mean(f265_s)), 3),
                "fuel265_median": round(float(np.median(f265_s)), 3),
                "fuel265_p90": round(float(np.percentile(f265_s, 90)), 3),
                "fuel280_mean": round(float(np.mean(f280_s)), 3),
                "fuel280_median": round(float(np.median(f280_s)), 3),
                "fuel280_p90": round(float(np.percentile(f280_s, 90)), 3),
                "retain_265_pct": round(float(np.mean(ret265_list) * 100.0), 2),
                "retain_280_pct": round(float(np.mean(ret280_list) * 100.0), 2),
            }
            results["by_corridor_year"][cname][str(yr)] = entry
            print(
                f"  {cname:13s} {yr}: fuel265 mean={entry['fuel265_mean']:5.2f} (P90={entry['fuel265_p90']:5.2f}), "
                f"retain>=26.5={entry['retain_265_pct']:5.1f}%, retain>=28.0={entry['retain_280_pct']:5.1f}%"
            )

            # By month (Jun..Oct)
            ym_dict: dict[str, Any] = {}
            for mo in [6, 7, 8, 9, 10]:
                msel = sel & (mc["month"] == mo)
                midx = np.where(msel)[0]
                if len(midx) == 0:
                    continue
                ym_dict[str(mo)] = {
                    "n_tracks": int(len(midx)),
                    "fuel265_mean": round(float(np.mean(acc_f265[midx])), 3),
                    "fuel280_mean": round(float(np.mean(acc_f280[midx])), 3),
                }
            results["by_corridor_year_month"][cname][str(yr)] = ym_dict

    return results, acc_f265


# ---------------------------------------------------------------------------
# Section 4: Real Typhoon Along-Track Physics + Counterfactuals
# ---------------------------------------------------------------------------
def enrich_storms_with_physics(
    storms: list[dict[str, Any]],
    sst_np: np.ndarray,
    mask_np: np.ndarray,
    grad_np: np.ndarray,
    d3d_np: np.ndarray,
    lat_np: np.ndarray,
    lon_np: np.ndarray,
    dates: list[str],
) -> list[dict[str, Any]]:
    print("\n=== Section 4: Real Typhoon Along-Track Physics & 2023/2024/2025 Counterfactuals ===")
    date_to_idx = {d: i for i, d in enumerate(dates)}
    lat_min, lat_max = float(lat_np[0]), float(lat_np[-1])
    lon_min, lon_max = float(lon_np[0]), float(lon_np[-1])
    n_t = len(dates)

    def map_to_year(d_str: str, target_yr: int) -> int:
        mmdd = d_str[5:]
        if mmdd == "02-29" and target_yr != 2024:
            mmdd = "02-28"
        key = f"{target_yr}-{mmdd}"
        return date_to_idx.get(key, 0)

    def bilinear_at(field2d: np.ndarray, la: float, lo: float) -> float | None:
        fy = (la - lat_min) / 0.25
        fx = (lo - lon_min) / 0.25
        y0 = int(math.floor(fy))
        x0 = int(math.floor(fx))
        y1 = min(field2d.shape[0] - 1, max(0, y0 + 1))
        x1 = min(field2d.shape[1] - 1, max(0, x0 + 1))
        y0 = min(field2d.shape[0] - 1, max(0, y0))
        x0 = min(field2d.shape[1] - 1, max(0, x0))
        wy = fy - y0
        wx = fx - x0
        vals = [field2d[y0, x0], field2d[y0, x1], field2d[y1, x0], field2d[y1, x1]]
        wts = [(1 - wy) * (1 - wx), (1 - wy) * wx, wy * (1 - wx), wy * wx]
        num, den = 0.0, 0.0
        for v, w in zip(vals, wts):
            if np.isfinite(v):
                num += float(v) * w
                den += w
        return (num / den) if den > 1e-6 else None

    enriched: list[dict[str, Any]] = []
    for s in storms:
        new_s = {k: v for k, v in s.items() if k != "track"}
        new_track: list[dict[str, Any]] = []
        sst_vals, f265_vals, f280_vals, cw_vals = [], [], [], []
        cf_vals: dict[str, list[float]] = {str(y): [] for y in YEARS}

        for p in s["track"]:
            la, lo = float(p["lat"]), float(p["lon"])
            d_str = p["date"]
            in_dom = (lat_min <= la <= lat_max) and (lon_min <= lo <= lon_max) and (d_str in date_to_idx)
            np_pt = dict(p)
            np_pt["in_sst_domain"] = bool(in_dom)
            if in_dom:
                ti = date_to_idx[d_str]
                sst_v = bilinear_at(sst_np[ti], la, lo)
                if sst_v is not None:
                    f265 = max(0.0, sst_v - 26.5)
                    f280 = max(0.0, sst_v - 28.0)
                    grad_v = bilinear_at(grad_np[ti], la, lo)
                    d3d_v = bilinear_at(d3d_np[ti], la, lo)

                    # Local cold wake caused: mean SST (D+1..D+3) minus (D-3..D-1) in ±1.25° ocean box
                    iy = int(round((la - lat_min) / 0.25))
                    ix = int(round((lo - lon_min) / 0.25))
                    y0, y1 = max(0, iy - 5), min(len(lat_np), iy + 6)
                    x0, x1 = max(0, ix - 5), min(len(lon_np), ix + 6)
                    bm = mask_np[y0:y1, x0:x1]
                    cw_v = None
                    if np.any(bm):
                        pre_s, pre_e = max(0, ti - 3), max(1, ti)
                        post_s, post_e = min(n_t - 1, ti + 1), min(n_t, ti + 4)
                        pre_vals = sst_np[pre_s:pre_e, y0:y1, x0:x1][:, bm]
                        post_vals = sst_np[post_s:post_e, y0:y1, x0:x1][:, bm]
                        if pre_vals.size > 0 and post_vals.size > 0:
                            cw_v = float(np.nanmean(post_vals) - np.nanmean(pre_vals))

                    np_pt["sst_c"] = round(sst_v, 2)
                    np_pt["fuel265"] = round(f265, 2)
                    np_pt["fuel280"] = round(f280, 2)
                    np_pt["grad_sst"] = round(grad_v, 3) if grad_v is not None else None
                    np_pt["delta_sst_3d"] = round(d3d_v, 2) if d3d_v is not None else None
                    np_pt["cold_wake_c"] = round(cw_v, 2) if cw_v is not None else None

                    sst_vals.append(sst_v)
                    f265_vals.append(f265)
                    f280_vals.append(f280)
                    if cw_v is not None:
                        cw_vals.append(cw_v)

                    for yr in YEARS:
                        tyi = map_to_year(d_str, yr)
                        cf_v = bilinear_at(sst_np[tyi], la, lo)
                        if cf_v is not None:
                            cf_vals[str(yr)].append(cf_v)
                else:
                    np_pt["sst_c"] = None
                    np_pt["fuel265"] = None
                    np_pt["fuel280"] = None
                    np_pt["grad_sst"] = None
                    np_pt["delta_sst_3d"] = None
                    np_pt["cold_wake_c"] = None
            else:
                np_pt["sst_c"] = None
                np_pt["fuel265"] = None
                np_pt["fuel280"] = None
                np_pt["grad_sst"] = None
                np_pt["delta_sst_3d"] = None
                np_pt["cold_wake_c"] = None
            new_track.append(np_pt)

        # Peak point SST
        peak_pt_sst = None
        for pt in new_track:
            if pt["time"] == s["peak_time"] and pt["sst_c"] is not None:
                peak_pt_sst = pt["sst_c"]
                break

        counterfactual: dict[str, Any] = {}
        for yr in YEARS:
            vals = cf_vals[str(yr)]
            if vals:
                arr = np.array(vals, dtype=np.float64)
                counterfactual[str(yr)] = {
                    "mean_sst_c": round(float(np.mean(arr)), 2),
                    "total_fuel265": round(float(np.sum(np.maximum(arr - 26.5, 0.0)) * 0.25), 2),
                    "total_fuel280": round(float(np.sum(np.maximum(arr - 28.0, 0.0)) * 0.25), 2),
                    "pct_ge28": round(float(np.mean(arr >= 28.0) * 100.0), 1),
                }
            else:
                counterfactual[str(yr)] = None

        new_s["in_domain_points"] = len(sst_vals)
        new_s["mean_track_sst_c"] = round(float(np.mean(sst_vals)), 2) if sst_vals else None
        new_s["max_track_sst_c"] = round(float(np.max(sst_vals)), 2) if sst_vals else None
        new_s["total_fuel265_deg_days"] = round(float(np.sum(f265_vals) * 0.25), 2) if f265_vals else 0.0
        new_s["total_fuel280_deg_days"] = round(float(np.sum(f280_vals) * 0.25), 2) if f280_vals else 0.0
        new_s["max_cold_wake_c"] = round(float(min(cw_vals)), 2) if cw_vals else None
        new_s["peak_point_sst_c"] = peak_pt_sst
        new_s["counterfactual"] = counterfactual
        new_s["track"] = new_track
        enriched.append(new_s)

    kr = [s for s in enriched if s["korea_impact"] and s["counterfactual"]["2023"] is not None]
    print(f"  Enriched {len(enriched)} storms ({len(kr)} Korea-impact with full counterfactuals).")
    return enriched


# ---------------------------------------------------------------------------
# Section 5: PyTorch GPU Deep Learning Models
# ---------------------------------------------------------------------------
def extract_patch(cube_ch_thw: np.ndarray, t: int, iy: int, ix: int, r: int = 10) -> np.ndarray:
    """Extract (C, 2r+1, 2r+1) patch with zero padding at domain edges."""
    c, _, h, w = cube_ch_thw.shape
    patch = np.zeros((c, 2 * r + 1, 2 * r + 1), dtype=np.float32)
    y0, y1 = iy - r, iy + r + 1
    x0, x1 = ix - r, ix + r + 1
    sy0, sy1 = max(0, y0), min(h, y1)
    sx0, sx1 = max(0, x0), min(w, x1)
    if sy1 > sy0 and sx1 > sx0:
        patch[:, sy0 - y0 : sy1 - y0, sx0 - x0 : sx1 - x0] = cube_ch_thw[:, t, sy0:sy1, sx0:sx1]
    return patch


class FuelNetFusion(nn.Module):
    """Compact 2D-CNN + Tabular Fusion network for RTX 5060."""

    def __init__(self, in_ch: int, tab_dim: int, out_dim: int = 1, dropout: float = 0.2):
        super().__init__()
        self.cnn = nn.Sequential(
            nn.Conv2d(in_ch, 24, kernel_size=3, padding=1),
            nn.BatchNorm2d(24),
            nn.SiLU(),
            nn.MaxPool2d(2),  # 21 -> 10
            nn.Conv2d(24, 48, kernel_size=3, padding=1),
            nn.BatchNorm2d(48),
            nn.SiLU(),
            nn.MaxPool2d(2),  # 10 -> 5
            nn.Conv2d(48, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.SiLU(),
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
        )
        self.tab = nn.Sequential(
            nn.Linear(tab_dim, 32),
            nn.LayerNorm(32),
            nn.SiLU(),
        )
        self.head = nn.Sequential(
            nn.Linear(64 + 32, 48),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(48, out_dim),
        )

    def forward(self, patch: torch.Tensor, tab: torch.Tensor) -> torch.Tensor:
        z_img = self.cnn(patch)
        z_tab = self.tab(tab)
        return self.head(torch.cat([z_img, z_tab], dim=1)).squeeze(-1)


def train_fuelnet_activity(
    sst_np: np.ndarray,
    mask_np: np.ndarray,
    grad_np: np.ndarray,
    d3d_np: np.ndarray,
    lat_np: np.ndarray,
    lon_np: np.ndarray,
    dates: list[str],
    storms: list[dict[str, Any]],
) -> tuple[dict[str, Any], np.ndarray, dict[str, Any]]:
    print("\n=== Section 5A: Training FuelNet-Activity (2023-2024 -> 2025 Holdout) ===")
    rng = np.random.default_rng(SEED)
    date_to_idx = {d: i for i, d in enumerate(dates)}
    h, w = mask_np.shape
    lat_min, lat_max = float(lat_np[0]), float(lat_np[-1])
    lon_min, lon_max = float(lon_np[0]), float(lon_np[-1])

    # Normalized 5-channel cube: (5, T, H, W)
    sst_clean = np.nan_to_num(sst_np, nan=0.0).astype(np.float32)
    f265 = np.maximum(sst_clean - 26.5, 0.0) * mask_np
    cube5 = np.stack(
        [
            ((sst_clean - 24.0) / 8.0) * mask_np,
            (f265 / 4.0) * mask_np,
            (np.clip(grad_np, 0.0, 5.0) / 2.0),
            (np.clip(d3d_np, -4.0, 4.0) / 1.5),
            np.broadcast_to(mask_np.astype(np.float32), sst_clean.shape),
        ],
        axis=0,
    ).astype(np.float32)

    # Active storm centers per day for negative separation
    centers_by_t: dict[int, list[tuple[float, float]]] = {}
    pos_items: list[dict[str, Any]] = []
    for s in storms:
        for d_str, dp in s["daily_positions"].items():
            if d_str not in date_to_idx:
                continue
            la, lo = float(dp["lat"]), float(dp["lon"])
            ti = date_to_idx[d_str]
            centers_by_t.setdefault(ti, []).append((la, lo))
            if lat_min <= la <= lat_max and lon_min <= lo <= lon_max:
                iy = int(np.clip(round((la - lat_min) / 0.25), 0, h - 1))
                ix = int(np.clip(round((lo - lon_min) / 0.25), 0, w - 1))
                # Fix 1: restrict positive storm-day centers to valid ocean cells only
                if not mask_np[iy, ix] or not np.isfinite(sst_np[ti, iy, ix]):
                    continue
                doy = datetime.strptime(d_str, "%Y-%m-%d").timetuple().tm_yday
                pos_items.append(
                    {
                        "t": ti,
                        "iy": iy,
                        "ix": ix,
                        "lat": la,
                        "lon": lo,
                        "doy": doy,
                        "year": int(d_str[:4]),
                        "month": int(d_str[5:7]),
                        "sst_c": float(sst_np[ti, iy, ix]),
                    }
                )

    # Strict split: 2023-2024 split 80/20 by (year, month) block; 2025 completely held out
    ym_2324 = sorted({(p["year"], p["month"]) for p in pos_items if p["year"] in (2023, 2024)})
    # Deterministic spread validation months across seasons (every 5th block)
    val_blocks = {ym for i, ym in enumerate(ym_2324) if i % 5 == 2}

    def split_label(yr: int, mo: int) -> str:
        if yr == 2025:
            return "test"
        return "val" if (yr, mo) in val_blocks else "train"

    # Precompute ocean coords >= 5N (exclude Coriolis-free equatorial band 0-5N for unbiased background)
    oc_y, oc_x = np.where(mask_np & (lat_np[:, None] >= 5.0))
    oc_lat, oc_lon = lat_np[oc_y], lon_np[oc_x]

    def sample_negatives_for_days(t_list: list[int], n_per_day: int) -> list[dict[str, Any]]:
        negs: list[dict[str, Any]] = []
        all_idxs = np.arange(len(oc_y))
        for ti in t_list:
            d_str = dates[ti]
            yr, mo = int(d_str[:4]), int(d_str[5:7])
            doy = datetime.strptime(d_str, "%Y-%m-%d").timetuple().tm_yday
            storm_pts = centers_by_t.get(ti, [])
            collected = 0
            attempts = 0
            while collected < n_per_day and attempts < n_per_day * 15:
                attempts += 1
                # Fix 1: unbiased uniform random ocean negatives (>= 5N, >= 5 deg from active storms)
                idx = int(rng.choice(all_idxs))
                la, lo = float(oc_lat[idx]), float(oc_lon[idx])
                if any((abs(la - sla) < 5.0 and abs(lo - slo) < 5.0) for sla, slo in storm_pts):
                    continue
                negs.append(
                    {
                        "t": ti,
                        "iy": int(oc_y[idx]),
                        "ix": int(oc_x[idx]),
                        "lat": la,
                        "lon": lo,
                        "doy": doy,
                        "year": yr,
                        "month": mo,
                        "sst_c": float(sst_np[ti, oc_y[idx], oc_x[idx]]),
                    }
                )
                collected += 1
        return negs

    # Build train/val/test samples (positive jitter augmentation ONLY in train)
    samples: dict[str, list[tuple[dict[str, Any], int]]] = {"train": [], "val": [], "test": []}
    for p in pos_items:
        sp = split_label(p["year"], p["month"])
        samples[sp].append((p, 1))
        if sp == "train":
            # ±1 cell jitter augmentation (2 extra copies)
            for _ in range(2):
                jy = int(np.clip(p["iy"] + rng.integers(-1, 2), 0, h - 1))
                jx = int(np.clip(p["ix"] + rng.integers(-1, 2), 0, w - 1))
                if mask_np[jy, jx]:
                    p2 = dict(p)
                    p2["iy"], p2["ix"] = jy, jx
                    p2["lat"], p2["lon"] = float(lat_np[jy]), float(lon_np[jx])
                    samples["train"].append((p2, 1))

    # Year-round unbiased ocean negatives (3 per day across ALL days of each split)
    for ti in range(len(dates)):
        d_str = dates[ti]
        yr, mo = int(d_str[:4]), int(d_str[5:7])
        sp = split_label(yr, mo)
        for n in sample_negatives_for_days([ti], n_per_day=3):
            samples[sp].append((n, 0))

    def pack(items: list[tuple[dict[str, Any], int]]):
        patches = np.stack([extract_patch(cube5, it["t"], it["iy"], it["ix"], r=10) for it, _ in items], axis=0)
        tabs = np.array(
            [
                [
                    (it["lat"] - 25.0) / 15.0,
                    (it["lon"] - 140.0) / 20.0,
                    math.sin(2.0 * math.pi * it["doy"] / 365.25),
                    math.cos(2.0 * math.pi * it["doy"] / 365.25),
                ]
                for it, _ in items
            ],
            dtype=np.float32,
        )
        ys = np.array([y for _, y in items], dtype=np.float32)
        ssts = np.array([it["sst_c"] for it, _ in items], dtype=np.float32)
        return patches, tabs, ys, ssts

    tr_p, tr_t, tr_y, tr_sst = pack(samples["train"])
    va_p, va_t, va_y, va_sst = pack(samples["val"])
    te_p, te_t, te_y, te_sst = pack(samples["test"])
    print(f"  Samples: train={len(tr_y)} (pos={int(tr_y.sum())}), val={len(va_y)} (pos={int(va_y.sum())}), test2025={len(te_y)} (pos={int(te_y.sum())})")

    # SST-only Logistic Regression Baseline (trained on 2023-2024 train)
    bw, bb, bmu, bsd = fit_logistic_1d(tr_sst, tr_y)
    print(f"  SST-only LogReg weight bw={bw:.4f}, b={bb:.4f} (pos_mean_sst={tr_sst[tr_y==1].mean():.2f}C, neg_mean_sst={tr_sst[tr_y==0].mean():.2f}C)")
    assert bw > 0.0, f"Expected positive SST-only LogReg slope (bw > 0), got {bw}"
    va_base_prob = 1.0 / (1.0 + np.exp(-((va_sst - bmu) / bsd * bw + bb)))
    te_base_prob = 1.0 / (1.0 + np.exp(-((te_sst - bmu) / bsd * bw + bb)))
    base_th, _ = best_f1_threshold(va_y.astype(np.int64), va_base_prob)
    base_ap, base_rec, base_prec = pr_auc_score_np(te_y.astype(np.int64), te_base_prob)
    base_fpr, base_tpr = roc_curve_np(te_y.astype(np.int64), te_base_prob)
    base_metrics = {
        "roc_auc": round(roc_auc_score_np(te_y.astype(np.int64), te_base_prob), 4),
        "pr_auc": round(base_ap, 4),
        "f1": round(f1_at_threshold(te_y.astype(np.int64), te_base_prob, base_th), 4),
        "brier": round(brier_score_np(te_y, te_base_prob), 4),
        "val_threshold": round(base_th, 3),
        "slope_bw": round(bw, 4),
    }
    assert base_metrics["roc_auc"] > 0.65, f"Expected SST-only LogReg ROC-AUC > 0.65, got {base_metrics['roc_auc']}"

    # Train FuelNet-Activity on RTX 5060 GPU
    model = FuelNetFusion(in_ch=5, tab_dim=4, out_dim=1, dropout=0.25).to(DEVICE)
    pos_weight = torch.tensor([(len(tr_y) - tr_y.sum()) / max(1.0, tr_y.sum())], device=DEVICE, dtype=torch.float32)
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    opt = torch.optim.AdamW(model.parameters(), lr=1.5e-3, weight_decay=2e-4)
    epochs = 22
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

    tr_ds = torch.utils.data.TensorDataset(torch.from_numpy(tr_p), torch.from_numpy(tr_t), torch.from_numpy(tr_y))
    tr_loader = torch.utils.data.DataLoader(tr_ds, batch_size=128, shuffle=True)
    va_pt = torch.from_numpy(va_p).to(DEVICE)
    va_tt = torch.from_numpy(va_t).to(DEVICE)
    te_pt = torch.from_numpy(te_p).to(DEVICE)
    te_tt = torch.from_numpy(te_t).to(DEVICE)

    best_auc, best_state = -1.0, None
    t_start = time.perf_counter()
    for ep in range(1, epochs + 1):
        model.train()
        for bp, bt, by in tr_loader:
            bp, bt, by = bp.to(DEVICE), bt.to(DEVICE), by.to(DEVICE)
            opt.zero_grad()
            with torch.amp.autocast("cuda", enabled=DEVICE.type == "cuda"):
                logits = model(bp, bt)
                loss = criterion(logits, by)
            loss.backward()
            opt.step()
        sched.step()

        model.eval()
        with torch.no_grad():
            va_prob = torch.sigmoid(model(va_pt, va_tt)).cpu().numpy()
        va_auc = roc_auc_score_np(va_y.astype(np.int64), va_prob)
        if va_auc > best_auc:
            best_auc = va_auc
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    train_sec = time.perf_counter() - t_start

    assert best_state is not None
    model.load_state_dict(best_state)
    torch.save({"state_dict": best_state, "val_roc_auc": best_auc}, OUTPUTS_DIR / "fuelnet_activity.pt")

    model.eval()
    with torch.no_grad():
        va_prob = torch.sigmoid(model(va_pt, va_tt)).cpu().numpy()
        te_prob = torch.sigmoid(model(te_pt, te_tt)).cpu().numpy()

    th_opt, _ = best_f1_threshold(va_y.astype(np.int64), va_prob)
    ai_ap, ai_rec, ai_prec = pr_auc_score_np(te_y.astype(np.int64), te_prob)
    ai_fpr, ai_tpr = roc_curve_np(te_y.astype(np.int64), te_prob)
    ai_metrics = {
        "roc_auc": round(roc_auc_score_np(te_y.astype(np.int64), te_prob), 4),
        "pr_auc": round(ai_ap, 4),
        "f1": round(f1_at_threshold(te_y.astype(np.int64), te_prob, th_opt), 4),
        "brier": round(brier_score_np(te_y, te_prob), 4),
        "val_threshold": round(th_opt, 3),
        "train_seconds": round(train_sec, 2),
        "epochs": epochs,
    }
    print(f"  2025 Holdout FuelNet-Activity: ROC-AUC={ai_metrics['roc_auc']}, PR-AUC={ai_metrics['pr_auc']}, F1={ai_metrics['f1']}, Brier={ai_metrics['brier']} ({train_sec:.1f}s)")
    print(f"  2025 Holdout SST-only LogReg : ROC-AUC={base_metrics['roc_auc']}, PR-AUC={base_metrics['pr_auc']}, F1={base_metrics['f1']}, Brier={base_metrics['brier']}")

    # Full 3-year daily GPU inference on 1.0° grid (50 x 70, stride 4 from 200 x 280)
    print("  Running full 1096-day GPU inference on 1.0° grid (50 x 70)...")
    t_inf = time.perf_counter()
    # Center indices of stride-4 blocks: 1, 5, 9, ..., 197 (50) and 1, 5, 9, ..., 277 (70)
    gy = np.arange(1, h, 4)  # len 50
    gx = np.arange(1, w, 4)  # len 70
    ai_lat = lat_np[gy]
    ai_lon = lon_np[gx]
    ai_mask = mask_np[np.ix_(gy, gx)]
    ai_cube = np.full((len(dates), len(gy), len(gx)), np.nan, dtype=np.float32)

    lat_mesh, lon_mesh = np.meshgrid(ai_lat, ai_lon, indexing="ij")
    tab_static = np.stack(
        [(lat_mesh.ravel() - 25.0) / 15.0, (lon_mesh.ravel() - 140.0) / 20.0], axis=1
    ).astype(np.float32)
    tab_static_g = torch.from_numpy(tab_static).to(DEVICE)

    # Precompute patch index offsets on GPU for instant gathering
    dy_off, dx_off = np.meshgrid(np.arange(-10, 11), np.arange(-10, 11), indexing="ij")
    gy_mesh, gx_mesh = np.meshgrid(gy, gx, indexing="ij")
    py_idx = gy_mesh.ravel()[:, None, None] + dy_off[None, :, :] + 10  # padded by 10
    px_idx = gx_mesh.ravel()[:, None, None] + dx_off[None, :, :] + 10
    py_idx_g = torch.from_numpy(py_idx.reshape(-1)).long().to(DEVICE)
    px_idx_g = torch.from_numpy(px_idx.reshape(-1)).long().to(DEVICE)
    oc_flat = ai_mask.ravel()

    model.eval()
    with torch.no_grad():
        for ti, d_str in enumerate(dates):
            doy = datetime.strptime(d_str, "%Y-%m-%d").timetuple().tm_yday
            day_arr = torch.from_numpy(cube5[:, ti]).to(DEVICE)  # (5, H, W)
            day_pad = F.pad(day_arr, (10, 10, 10, 10), mode="constant", value=0.0)
            # Gather (3500, 5, 21, 21) directly on GPU
            patches_all = day_pad[:, py_idx_g, px_idx_g].view(5, len(gy) * len(gx), 21, 21).permute(1, 0, 2, 3)
            sin_c = torch.full((tab_static_g.shape[0], 1), math.sin(2.0 * math.pi * doy / 365.25), device=DEVICE)
            cos_c = torch.full((tab_static_g.shape[0], 1), math.cos(2.0 * math.pi * doy / 365.25), device=DEVICE)
            tabs_all = torch.cat([tab_static_g, sin_c, cos_c], dim=1)
            with torch.amp.autocast("cuda", enabled=DEVICE.type == "cuda"):
                probs = torch.sigmoid(model(patches_all, tabs_all)).float().cpu().numpy()
            probs[~oc_flat] = np.nan
            ai_cube[ti] = probs.reshape(len(gy), len(gx))

    inf_sec = time.perf_counter() - t_inf
    print(f"  Full 1096-day AI inference completed in {inf_sec:.2f}s (cube={ai_cube.shape})")
    ai_metrics["full_inference_seconds"] = round(inf_sec, 2)

    # Physical sanity check of daily AI probability cube: Jan winter vs Aug summer
    mo_arr = np.array([int(d[5:7]) for d in dates])
    ka_ai_mask = np.outer((ai_lat >= 25.0) & (ai_lat <= 36.0), (ai_lon >= 122.0) & (ai_lon <= 134.0))
    jan_mean = float(np.nanmean(ai_cube[mo_arr == 1]))
    aug_wnp_mean = float(np.nanmean(ai_cube[mo_arr == 8]))
    aug_ka_mean = float(np.nanmean(ai_cube[mo_arr == 8][:, ka_ai_mask]))
    print(f"  AI cube sanity: Jan WNP mean={jan_mean:.3f}, Aug WNP mean={aug_wnp_mean:.3f}, Aug Korea Approach mean={aug_ka_mean:.3f}")
    ai_metrics["cube_sanity"] = {
        "jan_wnp_mean_prob": round(jan_mean, 4),
        "aug_wnp_mean_prob": round(aug_wnp_mean, 4),
        "aug_korea_approach_mean_prob": round(aug_ka_mean, 4),
    }

    # Subsample ROC/PR curves for plotting
    def sub_curve(x: np.ndarray, y: np.ndarray, k: int = 120):
        idx = np.linspace(0, len(x) - 1, min(k, len(x))).astype(int)
        return x[idx], y[idx]

    curves = {
        "ai_fpr": sub_curve(ai_fpr, ai_tpr)[0],
        "ai_tpr": sub_curve(ai_fpr, ai_tpr)[1],
        "base_fpr": sub_curve(base_fpr, base_tpr)[0],
        "base_tpr": sub_curve(base_fpr, base_tpr)[1],
        "ai_rec": sub_curve(ai_rec, ai_prec)[0],
        "ai_prec": sub_curve(ai_rec, ai_prec)[1],
        "base_rec": sub_curve(base_rec, base_prec)[0],
        "base_prec": sub_curve(base_rec, base_prec)[1],
    }

    report = {
        "model": ai_metrics,
        "baseline_sst_logreg": base_metrics,
        "split_counts": {
            "train": int(len(tr_y)),
            "train_pos": int(tr_y.sum()),
            "val": int(len(va_y)),
            "val_pos": int(va_y.sum()),
            "test_2025": int(len(te_y)),
            "test_2025_pos": int(te_y.sum()),
        },
        "inference_grid": {
            "shape": list(ai_cube.shape),
            "lat": [round(float(v), 3) for v in ai_lat],
            "lon": [round(float(v), 3) for v in ai_lon],
        },
    }
    return report, ai_cube, curves


def train_fuelnet_deltav(
    sst_np: np.ndarray,
    mask_np: np.ndarray,
    d3d_np: np.ndarray,
    lat_np: np.ndarray,
    lon_np: np.ndarray,
    dates: list[str],
    storms: list[dict[str, Any]],
) -> tuple[dict[str, Any], dict[str, Any], np.ndarray, np.ndarray]:
    print("\n=== Section 5B: Training FuelNet-DeltaV (2023-2024 -> 2025 Holdout Storms) ===")
    date_to_idx = {d: i for i, d in enumerate(dates)}
    h, w = mask_np.shape
    lat_min, lat_max = float(lat_np[0]), float(lat_np[-1])
    lon_min, lon_max = float(lon_np[0]), float(lon_np[-1])

    sst_clean = np.nan_to_num(sst_np, nan=0.0).astype(np.float32)
    f265 = np.maximum(sst_clean - 26.5, 0.0) * mask_np
    f280 = np.maximum(sst_clean - 28.0, 0.0) * mask_np
    cube5 = np.stack(
        [
            ((sst_clean - 24.0) / 8.0) * mask_np,
            (f265 / 4.0) * mask_np,
            (f280 / 3.0) * mask_np,
            (np.clip(d3d_np, -4.0, 4.0) / 1.5),
            np.broadcast_to(mask_np.astype(np.float32), sst_clean.shape),
        ],
        axis=0,
    ).astype(np.float32)

    records: list[dict[str, Any]] = []
    for s in storms:
        pts = s["track"]
        by_time = {datetime.strptime(p["time"], "%Y-%m-%d %H:%M:%S"): p for p in pts}
        for i, p in enumerate(pts):
            if not p.get("in_sst_domain", False):
                continue
            if p["wind_kt"] is None or p["date"] not in date_to_idx:
                continue
            dt_now = datetime.strptime(p["time"], "%Y-%m-%d %H:%M:%S")
            dt_fut = dt_now + timedelta(hours=24)
            pf = by_time.get(dt_fut)
            if pf is None or pf["wind_kt"] is None:
                continue
            dt_prev = dt_now - timedelta(hours=6)
            pp = by_time.get(dt_prev)
            if pp is not None:
                trans_kmh = haversine_km(pp["lat"], pp["lon"], p["lat"], p["lon"]) / 6.0
                prev_dw = (p["wind_kt"] - pp["wind_kt"]) if pp["wind_kt"] is not None else 0.0
            else:
                trans_kmh = 18.0
                prev_dw = 0.0

            # Fix 3: skip track points where sst_c is None (no land 0.0°C fallback)
            if p.get("sst_c") is None:
                continue
            ti = date_to_idx[p["date"]]
            iy = int(np.clip(round((p["lat"] - lat_min) / 0.25), 0, h - 1))
            ix = int(np.clip(round((p["lon"] - lon_min) / 0.25), 0, w - 1))
            pres_miss = 1.0 if p["pres_hpa"] is None else 0.0
            pres_val = float(p["pres_hpa"]) if p["pres_hpa"] is not None else 1000.0
            doy = dt_now.timetuple().tm_yday
            sst_here = float(p["sst_c"])

            records.append(
                {
                    "sid": s["sid"],
                    "name": s["name"],
                    "season": s["season"],
                    "time": p["time"],
                    "t": ti,
                    "iy": iy,
                    "ix": ix,
                    "wind_kt": float(p["wind_kt"]),
                    "pres_hpa": pres_val,
                    "pres_miss": pres_miss,
                    "lat": float(p["lat"]),
                    "lon": float(p["lon"]),
                    "trans_kmh": float(trans_kmh),
                    "prev_dw": float(prev_dw),
                    "doy": doy,
                    "sst_c": sst_here,
                    "fuel265": max(0.0, sst_here - 26.5),
                    "fuel280": max(0.0, sst_here - 28.0),
                    "d3d": float(p["delta_sst_3d"]) if p["delta_sst_3d"] is not None else 0.0,
                    "target_dv": float(pf["wind_kt"] - p["wind_kt"]),
                }
            )

    # Strict split by storm SID: 2023-2024 -> 80/20 train/val; 2025 -> test
    sids_2324 = sorted({r["sid"] for r in records if r["season"] in (2023, 2024)})
    val_sids = {sid for i, sid in enumerate(sids_2324) if i % 5 == 2}

    tr_rec = [r for r in records if r["season"] in (2023, 2024) and r["sid"] not in val_sids]
    va_rec = [r for r in records if r["season"] in (2023, 2024) and r["sid"] in val_sids]
    te_rec = [r for r in records if r["season"] == 2025]
    print(f"  Pairs: train={len(tr_rec)}, val={len(va_rec)}, test2025={len(te_rec)} (val_sids={len(val_sids)})")

    def pack_dv(recs: list[dict[str, Any]]):
        patches = np.stack([extract_patch(cube5, r["t"], r["iy"], r["ix"], r=10) for r in recs], axis=0)
        tabs = np.array(
            [
                [
                    (r["wind_kt"] - 55.0) / 30.0,
                    (r["pres_hpa"] - 980.0) / 25.0,
                    r["pres_miss"],
                    (r["lat"] - 22.0) / 10.0,
                    (r["lon"] - 135.0) / 18.0,
                    (r["trans_kmh"] - 20.0) / 12.0,
                    r["prev_dw"] / 10.0,
                    math.sin(2.0 * math.pi * r["doy"] / 365.25),
                    math.cos(2.0 * math.pi * r["doy"] / 365.25),
                ]
                for r in recs
            ],
            dtype=np.float32,
        )
        ys = np.array([r["target_dv"] for r in recs], dtype=np.float32)
        return patches, tabs, ys

    tr_p, tr_t, tr_y = pack_dv(tr_rec)
    va_p, va_t, va_y = pack_dv(va_rec)
    te_p, te_t, te_y = pack_dv(te_rec)

    # Baselines
    pers_metrics = regression_metrics(te_y, np.zeros_like(te_y))
    X_lin_tr = np.array([[r["wind_kt"], r["sst_c"], r["lat"]] for r in tr_rec], dtype=np.float64)
    X_lin_te = np.array([[r["wind_kt"], r["sst_c"], r["lat"]] for r in te_rec], dtype=np.float64)
    lin_model = fit_linear_np(X_lin_tr, tr_y.astype(np.float64))
    lin_pred_te = predict_linear_np(lin_model, X_lin_te)
    lin_metrics = regression_metrics(te_y, lin_pred_te)

    # Full Tabular Baseline (exact same 9 tabular features as FuelNet-DeltaV, no 2D-CNN patch)
    full_tab_model = fit_linear_np(tr_t.astype(np.float64), tr_y.astype(np.float64), ridge=1.0)
    full_tab_pred_te = predict_linear_np(full_tab_model, te_t.astype(np.float64))
    full_tab_metrics = regression_metrics(te_y, full_tab_pred_te)

    # Compact surrogate model for real-time Stage 3 virtual-track scoring
    surr_features = ["wind_kt", "sst_c", "fuel265", "fuel280", "delta_sst_3d", "lat", "lon", "trans_kmh", "sin_doy", "cos_doy"]
    def surr_X(recs: list[dict[str, Any]]) -> np.ndarray:
        return np.array(
            [
                [
                    r["wind_kt"],
                    r["sst_c"],
                    r["fuel265"],
                    r["fuel280"],
                    r["d3d"],
                    r["lat"],
                    r["lon"],
                    r["trans_kmh"],
                    math.sin(2.0 * math.pi * r["doy"] / 365.25),
                    math.cos(2.0 * math.pi * r["doy"] / 365.25),
                ]
                for r in recs
            ],
            dtype=np.float64,
        )
    surr_model = fit_linear_np(surr_X(tr_rec), tr_y.astype(np.float64), ridge=1.0)
    surr_pred_te = predict_linear_np(surr_model, surr_X(te_rec))
    surr_metrics = regression_metrics(te_y, surr_pred_te)
    surrogate_export = {"features": surr_features, **surr_model, "test_2025_metrics": surr_metrics}

    # Train FuelNet-DeltaV on RTX 5060 GPU
    model = FuelNetFusion(in_ch=5, tab_dim=9, out_dim=1, dropout=0.2).to(DEVICE)
    criterion = nn.SmoothL1Loss(beta=10.0)
    opt = torch.optim.AdamW(model.parameters(), lr=1.2e-3, weight_decay=3e-4)
    max_epochs = 45
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max_epochs)

    tr_ds = torch.utils.data.TensorDataset(torch.from_numpy(tr_p), torch.from_numpy(tr_t), torch.from_numpy(tr_y))
    tr_loader = torch.utils.data.DataLoader(tr_ds, batch_size=64, shuffle=True)
    va_pt = torch.from_numpy(va_p).to(DEVICE)
    va_tt = torch.from_numpy(va_t).to(DEVICE)
    te_pt = torch.from_numpy(te_p).to(DEVICE)
    te_tt = torch.from_numpy(te_t).to(DEVICE)

    best_mae, best_state, patience, bad_ep = 1e9, None, 10, 0
    t_start = time.perf_counter()
    for ep in range(1, max_epochs + 1):
        model.train()
        for bp, bt, by in tr_loader:
            bp, bt, by = bp.to(DEVICE), bt.to(DEVICE), by.to(DEVICE)
            opt.zero_grad()
            with torch.amp.autocast("cuda", enabled=DEVICE.type == "cuda"):
                pred = model(bp, bt)
                loss = criterion(pred, by)
            loss.backward()
            opt.step()
        sched.step()

        model.eval()
        with torch.no_grad():
            va_pred = model(va_pt, va_tt).cpu().numpy()
        va_mae = float(np.mean(np.abs(va_pred - va_y)))
        if va_mae < best_mae:
            best_mae = va_mae
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            bad_ep = 0
        else:
            bad_ep += 1
            if bad_ep >= patience:
                break
    train_sec = time.perf_counter() - t_start

    assert best_state is not None
    model.load_state_dict(best_state)
    torch.save({"state_dict": best_state, "val_mae_kt": best_mae}, OUTPUTS_DIR / "fuelnet_deltav.pt")

    model.eval()
    with torch.no_grad():
        te_pred = model(te_pt, te_tt).cpu().numpy()

    ai_metrics = regression_metrics(te_y, te_pred)
    ai_metrics["train_seconds"] = round(train_sec, 2)
    ai_metrics["best_val_mae_kt"] = round(best_mae, 3)

    print(f"  2025 Holdout FuelNet-DeltaV : MAE={ai_metrics['mae_kt']} kt, RMSE={ai_metrics['rmse_kt']} kt, R2={ai_metrics['r2']}, SignAcc={ai_metrics['sign_acc']}")
    print(f"  2025 Holdout Full Tabular   : MAE={full_tab_metrics['mae_kt']} kt, RMSE={full_tab_metrics['rmse_kt']} kt, R2={full_tab_metrics['r2']}, SignAcc={full_tab_metrics['sign_acc']}")
    print(f"  2025 Holdout Linear Baseline: MAE={lin_metrics['mae_kt']} kt, RMSE={lin_metrics['rmse_kt']} kt, R2={lin_metrics['r2']}, SignAcc={lin_metrics['sign_acc']}")
    print(f"  2025 Holdout Persistence (0): MAE={pers_metrics['mae_kt']} kt, RMSE={pers_metrics['rmse_kt']} kt, R2={pers_metrics['r2']}, SignAcc={pers_metrics['sign_acc']}")

    # Aggregate per-storm 2025 test predictions
    by_sid: dict[str, list[tuple[dict[str, Any], float]]] = {}
    for r, pr in zip(te_rec, te_pred):
        by_sid.setdefault(r["sid"], []).append((r, float(pr)))
    storm_preds_2025 = []
    for sid, items in sorted(by_sid.items()):
        act = np.array([x[0]["target_dv"] for x in items])
        prd = np.array([x[1] for x in items])
        storm_preds_2025.append(
            {
                "sid": sid,
                "name": items[0][0]["name"],
                "n_pairs": len(items),
                "mae_kt": round(float(np.mean(np.abs(prd - act))), 2),
                "actual_mean_dv": round(float(np.mean(act)), 2),
                "pred_mean_dv": round(float(np.mean(prd)), 2),
                "actual_max_dv": round(float(np.max(act)), 2),
                "pred_max_dv": round(float(np.max(prd)), 2),
            }
        )

    report = {
        "model": ai_metrics,
        "baseline_full_tabular": full_tab_metrics,
        "baseline_linear": lin_metrics,
        "baseline_persistence": pers_metrics,
        "surrogate_linear": surrogate_export,
        "split_counts": {"train": len(tr_rec), "val": len(va_rec), "test_2025": len(te_rec)},
        "storm_predictions_2025": storm_preds_2025,
    }
    return report, surrogate_export, te_y, te_pred


# ---------------------------------------------------------------------------
# Section 6: Publication-Quality Charts & Web Data Bundle
# ---------------------------------------------------------------------------
def make_charts(
    sst_np: np.ndarray,
    mask_np: np.ndarray,
    lat_np: np.ndarray,
    lon_np: np.ndarray,
    dates: list[str],
    daily_records: list[dict[str, Any]],
    storms: list[dict[str, Any]],
    mc_results: dict[str, Any],
    mc_corr: np.ndarray,
    mc_year: np.ndarray,
    mc_fuel265: np.ndarray,
    act_curves: dict[str, np.ndarray],
    act_report: dict[str, Any],
    dv_y_te: np.ndarray,
    dv_p_te: np.ndarray,
    dv_report: dict[str, Any],
    bench: dict[str, Any],
) -> None:
    print("\n=== Section 6: Generating 4 Publication-Quality Charts ===")
    month_arr = np.array([int(d[5:7]) for d in dates])
    year_arr = np.array([int(d[:4]) for d in dates])

    # 1. Fuel Highway Aug Mean SST + 26.5/28/29 contours + Korea-impact tracks
    fig, axes = plt.subplots(1, 3, figsize=(16.5, 5.2), dpi=180, constrained_layout=True)
    for ax, yr in zip(axes, YEARS):
        aug_mean = np.nanmean(sst_np[(year_arr == yr) & (month_arr == 8)], axis=0)
        im = ax.pcolormesh(lon_np, lat_np, aug_mean, vmin=18, vmax=31.5, cmap="RdYlBu_r", shading="auto")
        cs = ax.contour(lon_np, lat_np, aug_mean, levels=[26.5, 28.0, 29.0], colors=["#111827", "#f97316", "#7f1d1d"], linewidths=[1.1, 1.5, 1.4])
        ax.clabel(cs, fmt="%.1f°C", fontsize=7.5)
        for s in storms:
            if s["season"] == yr and s["korea_impact"]:
                tr_la = [p["lat"] for p in s["track"] if p["in_sst_domain"]]
                tr_lo = [p["lon"] for p in s["track"] if p["in_sst_domain"]]
                if len(tr_la) > 1:
                    ax.plot(tr_lo, tr_la, color="#ffffff", linewidth=2.2, alpha=0.9)
                    ax.plot(tr_lo, tr_la, color="#0f172a", linewidth=1.2, alpha=0.9, label=s["name"])
        ax.set_xlim(115, 155)
        ax.set_ylim(10, 45)
        ax.set_title(f"{yr}년 8월 평균 SST & 한반도 영향 태풍", fontsize=11, fontweight="bold")
        ax.set_xlabel("경도 (°E)")
        if yr == 2023:
            ax.set_ylabel("위도 (°N)")
        ax.plot(129.07, 35.18, "k*", markersize=7)
        ax.text(129.6, 35.4, "부산", fontsize=7.5, color="#111827", fontweight="bold")
    cbar = fig.colorbar(im, ax=axes, orientation="vertical", shrink=0.85, pad=0.02)
    cbar.set_label("해수면온도 SST (°C)")
    fig.suptitle("서태평양 태풍 연료 고속도로 (2023–2025 8월 평균) 및 실제 한반도 영향 태풍 경로", fontsize=13, fontweight="bold")
    fig.savefig(OUTPUTS_DIR / "01_fuel_highway_2023_2025.png")
    plt.close(fig)

    # 2. Daily Korea Approach SST & 28°C northernmost latitude vs typhoon activity
    d_objs = [datetime.strptime(d, "%Y-%m-%d") for d in dates]
    ka_sst = np.array([r["korea_approach"]["mean_sst"] for r in daily_records])
    nlat28 = np.array([r["north_lat_280"] if r["north_lat_280"] is not None else np.nan for r in daily_records])
    act_cnt = np.array([r["active_storm_count"] for r in daily_records])

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(13.5, 6.8), dpi=180, sharex=True, constrained_layout=True)
    ax1.plot(d_objs, ka_sst, color="#dc2626", linewidth=1.2, label="Korea Approach 평균 SST")
    ax1.axhline(26.5, color="#0284c7", linestyle="--", linewidth=1.0, label="26.5°C 기준선")
    ax1.axhline(28.0, color="#ea580c", linestyle="--", linewidth=1.0, label="28.0°C 고에너지선")
    ax1.set_ylabel("SST (°C)")
    ax1.legend(loc="upper left", ncol=3, fontsize=8.5)
    ax1.set_title("일별 한반도 접근해역(25–36°N, 122–134°E) SST & 실제 태풍 활동 (2023–2025)", fontsize=12, fontweight="bold")
    ax1.grid(alpha=0.25)

    ax2.bar(d_objs, act_cnt, width=1.2, color="#334155", alpha=0.55, label="동시 활동 WNP 태풍 수")
    ax2.set_ylabel("활동 태풍 수")
    ax2.set_ylim(0, max(6, int(act_cnt.max()) + 1))
    ax2b = ax2.twinx()
    ax2b.plot(d_objs, nlat28, color="#ea580c", linewidth=1.2, alpha=0.9, label="28°C 최북단 위도 (124–132°E)")
    ax2b.set_ylabel("위도 (°N)", color="#ea580c")
    ax2b.set_ylim(5, 42)
    ax2.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
    ax2.grid(alpha=0.25)
    l1, lb1 = ax2.get_legend_handles_labels()
    l2, lb2 = ax2b.get_legend_handles_labels()
    ax2.legend(l1 + l2, lb1 + lb2, loc="upper left", ncol=2, fontsize=8.5)
    fig.savefig(OUTPUTS_DIR / "02_fuel_vs_typhoons_timeline.png")
    plt.close(fig)

    # 3. Monte Carlo 30,000-track fuel distributions by corridor and year
    corridor_names = list(CORRIDORS.keys())
    fig, axes = plt.subplots(2, 2, figsize=(13, 8), dpi=180, constrained_layout=True)
    ycols = {2023: "#2563eb", 2024: "#dc2626", 2025: "#059669"}
    for ax, (ci, cname) in zip(axes.ravel(), enumerate(corridor_names)):
        for yr in YEARS:
            vals = mc_fuel265[(mc_corr == ci) & (mc_year == yr)]
            ax.hist(vals, bins=40, density=True, alpha=0.45, color=ycols[yr], label=f"{yr} (평균 {vals.mean():.1f}, P90 {np.percentile(vals,90):.1f})")
        ax.set_title(CORRIDORS[cname]["label_ko"], fontsize=10.5, fontweight="bold")
        ax.set_xlabel("누적 초과 열용량 Σmax(SST-26.5, 0)·dt (°C·day)")
        ax.set_ylabel("밀도")
        ax.legend(fontsize=8.2)
        ax.grid(alpha=0.25)
    fig.suptitle("RTX 5060 GPU 30,000-트랙 몬테카를로 회랑별 연료 분포 (6–10월)", fontsize=13, fontweight="bold")
    fig.savefig(OUTPUTS_DIR / "03_monte_carlo_corridors.png")
    plt.close(fig)

    # 4. GPU AI evaluation + speedup
    fig, axes = plt.subplots(1, 3, figsize=(16.5, 4.9), dpi=180, constrained_layout=True)
    ax = axes[0]
    ax.plot(act_curves["ai_fpr"], act_curves["ai_tpr"], color="#dc2626", linewidth=2.0, label=f"FuelNet-Activity (AUC={act_report['model']['roc_auc']:.3f})")
    ax.plot(act_curves["base_fpr"], act_curves["base_tpr"], color="#2563eb", linestyle="--", linewidth=1.6, label=f"SST-only LogReg (AUC={act_report['baseline_sst_logreg']['roc_auc']:.3f})")
    ax.plot([0, 1], [0, 1], "k:", linewidth=0.9)
    ax.set_title("2025 Holdout ROC (FuelNet-Activity)", fontsize=10.5, fontweight="bold")
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.legend(fontsize=8.2, loc="lower right")
    ax.grid(alpha=0.25)

    ax = axes[1]
    ax.scatter(dv_y_te, dv_p_te, alpha=0.45, s=16, color="#0284c7", edgecolor="none")
    lim = max(35.0, float(max(np.max(np.abs(dv_y_te)), np.max(np.abs(dv_p_te)))))
    ax.plot([-lim, lim], [-lim, lim], "r--", linewidth=1.2)
    ax.set_title(f"2025 Holdout ΔV₂₄ₕ (MAE={dv_report['model']['mae_kt']:.1f} kt)", fontsize=10.5, fontweight="bold")
    ax.set_xlabel("관측 ΔV₂₄ₕ (kt)")
    ax.set_ylabel("예측 ΔV₂₄ₕ (kt)")
    ax.set_xlim(-lim, lim)
    ax.set_ylim(-lim, lim)
    ax.grid(alpha=0.25)

    ax = axes[2]
    labels = ["물리 커널\n(1096×200×280)", "몬테카를로 30k\n(grid_sample)"]
    cpu_vals = [bench["physics_kernel"]["cpu_ms"], bench["monte_carlo_30k"]["cpu_ms"]]
    gpu_vals = [bench["physics_kernel"]["gpu_ms"], bench["monte_carlo_30k"]["gpu_ms"]]
    xp = np.arange(len(labels))
    ax.bar(xp - 0.18, cpu_vals, width=0.35, color="#64748b", label="CPU")
    ax.bar(xp + 0.18, gpu_vals, width=0.35, color="#16a34a", label="RTX 5060 GPU")
    for i in range(len(labels)):
        sp = cpu_vals[i] / max(1e-6, gpu_vals[i])
        ax.text(xp[i], max(cpu_vals[i], gpu_vals[i]) * 1.05, f"{sp:.1f}x", ha="center", fontweight="bold", color="#15803d")
    ax.set_xticks(xp)
    ax.set_xticklabels(labels)
    ax.set_ylim(0, max(cpu_vals) * 1.18)
    ax.set_ylabel("실행 시간 (ms)")
    ax.set_title("CPU vs RTX 5060 GPU 가속 비교", fontsize=10.5, fontweight="bold")
    ax.legend(fontsize=8.5)
    ax.grid(alpha=0.25, axis="y")

    fig.suptitle("PyTorch GPU AI 모델 2025 검증 및 RTX 5060 가속 성능", fontsize=13, fontweight="bold")
    fig.savefig(OUTPUTS_DIR / "04_gpu_ai_evaluation.png")
    plt.close(fig)
    print("  Saved 4 PNG charts to outputs/.")


def export_web_data(
    sst_np: np.ndarray,
    ai_cube: np.ndarray,
    lat_np: np.ndarray,
    lon_np: np.ndarray,
    dates: list[str],
    year_slices: dict[str, list[int]],
    daily_records: list[dict[str, Any]],
    yearly_summary: dict[str, Any],
    monthly_summary: list[dict[str, Any]],
    mc_results: dict[str, Any],
    enriched_storms: list[dict[str, Any]],
    bench: dict[str, Any],
    act_report: dict[str, Any],
    dv_report: dict[str, Any],
    surrogate_export: dict[str, Any],
) -> None:
    print("\n=== Exporting Compact web_data/ Bundle ===")
    WEB_DATA_DIR.mkdir(parents=True, exist_ok=True)

    # 2x2 nanmean pool from (1096, 200, 280) -> (1096, 100, 140)
    t_len = sst_np.shape[0]
    sst_pool = np.nanmean(sst_np.reshape(t_len, 100, 2, 140, 2), axis=(2, 4))
    sst_lat = lat_np.reshape(100, 2).mean(axis=1)
    sst_lon = lon_np.reshape(140, 2).mean(axis=1)

    def quantize_u8(arr: np.ndarray, vmin: float, vmax: float) -> np.ndarray:
        out = np.full(arr.shape, LAND_VAL, dtype=np.uint8)
        fin = np.isfinite(arr)
        scaled = np.clip((arr[fin] - vmin) / (vmax - vmin), 0.0, 1.0) * 254.0
        out[fin] = np.round(scaled).astype(np.uint8)
        return out

    sst_u8 = quantize_u8(sst_pool, SST_Q_MIN, SST_Q_MAX)
    ai_u8 = quantize_u8(ai_cube, AI_Q_MIN, AI_Q_MAX)

    # Save per-year grid_<YEAR>.js
    for yr_str, (s0, s1) in year_slices.items():
        yr_dates = dates[s0:s1]
        sst_b64 = base64.b64encode(sst_u8[s0:s1].tobytes(order="C")).decode("ascii")
        ai_b64 = base64.b64encode(ai_u8[s0:s1].tobytes(order="C")).decode("ascii")
        payload = {
            "year": int(yr_str),
            "dates": yr_dates,
            "sst_shape": [s1 - s0, 100, 140],
            "sst_b64": sst_b64,
            "ai_shape": [s1 - s0, 50, 70],
            "ai_b64": ai_b64,
        }
        js_path = WEB_DATA_DIR / f"grid_{yr_str}.js"
        js_text = (
            "window.TYPHOON_FUEL_GRIDS = window.TYPHOON_FUEL_GRIDS || {};\n"
            f'window.TYPHOON_FUEL_GRIDS["{yr_str}"] = {json.dumps(payload, separators=(",", ":"))};\n'
        )
        js_path.write_text(js_text, encoding="utf-8")
        print(f"  Saved {js_path.name}: {js_path.stat().st_size / (1024*1024):.2f} MB")

    # Summary JSON & JS (no NaNs allowed)
    summary_payload = {
        "generated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "grids": {
            "sst": {
                "shape": [100, 140],
                "lat": [round(float(v), 3) for v in sst_lat],
                "lon": [round(float(v), 3) for v in sst_lon],
                "min": SST_Q_MIN,
                "max": SST_Q_MAX,
                "land_val": LAND_VAL,
            },
            "ai": {
                "shape": [50, 70],
                "lat": act_report["inference_grid"]["lat"],
                "lon": act_report["inference_grid"]["lon"],
                "min": AI_Q_MIN,
                "max": AI_Q_MAX,
                "land_val": LAND_VAL,
            },
        },
        "year_slices": year_slices,
        "zones": ZONES,
        "preset_corridors": CORRIDORS,
        "daily": daily_records,
        "yearly_summary": yearly_summary,
        "monthly_summary": monthly_summary,
        "monte_carlo": mc_results,
        "storms": enriched_storms,
        "benchmark": bench,
        "ai_evaluation": {
            "fuelnet_activity": act_report,
            "fuelnet_deltav": dv_report,
        },
        "virtual_track_surrogate": surrogate_export,
    }
    clean_summary = sanitize_for_json(summary_payload)
    sum_json = WEB_DATA_DIR / "summary_data.json"
    sum_js = WEB_DATA_DIR / "summary_data.js"
    json_str = json.dumps(clean_summary, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
    sum_json.write_text(json_str, encoding="utf-8")
    sum_js.write_text(f"window.TYPHOON_FUEL_SUMMARY = {json_str};\n", encoding="utf-8")
    print(f"  Saved {sum_json.name}: {sum_json.stat().st_size / (1024*1024):.2f} MB")
    print(f"  Saved {sum_js.name}: {sum_js.stat().st_size / (1024*1024):.2f} MB")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main() -> None:
    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
    WEB_DATA_DIR.mkdir(parents=True, exist_ok=True)

    meta = json.loads((PROCESSED_DIR / "wnp_meta.json").read_text(encoding="utf-8"))
    typhoon_data = json.loads((PROCESSED_DIR / "wnp_typhoons_2023_2025.json").read_text(encoding="utf-8"))
    storms = typhoon_data["storms"]
    dates = meta["dates"]
    lat_np = np.array(meta["lat"], dtype=np.float32)
    lon_np = np.array(meta["lon"], dtype=np.float32)
    year_slices = meta["year_slices"]
    lat_min, lat_max = float(lat_np[0]), float(lat_np[-1])
    lon_min, lon_max = float(lon_np[0]), float(lon_np[-1])

    sst_np = np.load(PROCESSED_DIR / "wnp_sst_2023_2025.npy")
    mask_np = np.load(PROCESSED_DIR / "wnp_ocean_mask.npy").astype(bool)

    # Build 30,000 Monte Carlo tracks once (reused for benchmark + simulation)
    mc = build_monte_carlo_tracks(dates, n_per_corridor_year=2500)

    # 1. Benchmark
    bench = benchmark_physics_and_mc(
        sst_np, mask_np, mc["t"], mc["lat"], mc["lon"], lat_min, lat_max, lon_min, lon_max
    )

    # Compute GPU physics fields once for downstream stages
    sst_clean = np.nan_to_num(sst_np, nan=0.0).astype(np.float32)
    sst_g = torch.from_numpy(sst_clean).to(DEVICE)
    mask_g = torch.from_numpy(mask_np.astype(np.float32)).to(DEVICE)
    kx_g, ky_g, ones_g = build_sobel_kernels(DEVICE)
    eroded_g = (F.conv2d(mask_g.view(1, 1, *mask_g.shape), ones_g, padding=1).squeeze() >= 8.999).float()
    phys_g = compute_physics_fields(sst_g, mask_g, eroded_g, kx_g, ky_g)
    grad_np = phys_g["grad_sst"].cpu().numpy()
    d3d_np = phys_g["delta_3d"].cpu().numpy()

    # 2. Fuel Highway & Reality-Check
    daily_records, yearly_summary, monthly_summary = compute_fuel_highway(
        sst_np, mask_np, lat_np, lon_np, dates, storms
    )

    # 3. 30,000-track Monte Carlo on GPU
    mc_results, mc_fuel265 = run_monte_carlo_gpu(
        sst_g, mask_g, mc, lat_min, lat_max, lon_min, lon_max
    )

    # 4. Real Typhoon Along-Track Physics + Counterfactuals
    enriched_storms = enrich_storms_with_physics(
        storms, sst_np, mask_np, grad_np, d3d_np, lat_np, lon_np, dates
    )

    # 5. PyTorch GPU Deep Learning Models
    act_report, ai_cube, act_curves = train_fuelnet_activity(
        sst_np, mask_np, grad_np, d3d_np, lat_np, lon_np, dates, enriched_storms
    )
    dv_report, surrogate_export, dv_y_te, dv_p_te = train_fuelnet_deltav(
        sst_np, mask_np, d3d_np, lat_np, lon_np, dates, enriched_storms
    )

    # Update peak VRAM after training & inference
    bench["peak_vram_mb_total"] = round(torch.cuda.max_memory_allocated(DEVICE) / (1024.0 * 1024.0), 1)
    print(f"\nPeak RTX 5060 VRAM across entire pipeline: {bench['peak_vram_mb_total']} MB")

    # 6. Charts, Metrics JSON & web_data bundle
    make_charts(
        sst_np, mask_np, lat_np, lon_np, dates, daily_records, enriched_storms,
        mc_results, mc["corr"], mc["year"], mc_fuel265,
        act_curves, act_report, dv_y_te, dv_p_te, dv_report, bench,
    )

    metrics_out = {
        "benchmark": bench,
        "yearly_summary": yearly_summary,
        "monte_carlo": mc_results["by_corridor_year"],
        "fuelnet_activity": act_report,
        "fuelnet_deltav": dv_report,
    }
    dump_json(OUTPUTS_DIR / "gpu_experiment_metrics.json", metrics_out, indent=2)

    export_web_data(
        sst_np, ai_cube, lat_np, lon_np, dates, year_slices,
        daily_records, yearly_summary, monthly_summary,
        mc_results, enriched_storms, bench, act_report, dv_report, surrogate_export,
    )

    # Print top counterfactual storm differences
    print("\n=== Top Counterfactual Storm Fuel Differences (Korea-impact) ===")
    kr_cf = [s for s in enriched_storms if s["korea_impact"] and s["counterfactual"]["2023"] is not None]
    for s in kr_cf:
        c23 = s["counterfactual"]["2023"]["total_fuel265"]
        c24 = s["counterfactual"]["2024"]["total_fuel265"]
        c25 = s["counterfactual"]["2025"]["total_fuel265"]
        print(f"  {s['season']} {s['name']:10s}: 2023={c23:5.2f}, 2024={c24:5.2f}, 2025={c25:5.2f} degC·day")

    print("\nStage 2 completed successfully.")


if __name__ == "__main__":
    main()
