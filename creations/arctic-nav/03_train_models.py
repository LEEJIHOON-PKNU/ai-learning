"""
ArcticNav-Busan GPU Training, Calibration, Ablation & 2026 Forecast Pipeline
============================================================================

Trains and benchmarks **6 models** on the NOAA OISST Arctic sea-ice dataset
(``data/processed/arctic_ml.npz``) using NVIDIA RTX 5060 (8 GB VRAM, bf16 AMP):
  1. ``persistence``         — Exact persistence baseline icec(t)
  2. ``climatology``         — Exact DOY climatology baseline (computed strictly <= 2022)
  3. ``resunet_se``          — 2D Spatial-Temporal ResUNet + SE + Anisotropic ASPP
  4. ``convgru_unet``        — Hierarchical 3-Scale Recurrent ConvGRU U-Net
  5. ``dual_convnext_unet``  — Dual-Stream Cryosphere/Ocean-Thermal ConvNeXt + Axial Attn U-Net
  6. ``ensemble``            — Validation-optimal convex blend (w1, w2, w3) + MC Dropout (K=6)
                               + post-hoc calibrated aleatoric+epistemic uncertainty

Additional Scientific Rigor
---------------------------
- Strict calendar-gap verification (14 history days t-13..t, horizons +3/+7/+10/+14d).
- Leakage-free splits: train (<=2022), val (2023..2024), test_2025, test_2026_all,
  pilot_2026_aug_oct (2026-08-22..2026-10-11, Panstar Acro pilot voyage).
- Composite physics loss with Sobel 3x3 + narrow-strait Ice-Edge Gradient Loss +
  Beta-NLL heteroscedastic uncertainty + MIZ/NSR/Chokepoint weighting.
- Diagnostic & Ablation metrics in ``eval_metrics.json``:
    * Optimal per-horizon convex ensemble weights ``ensemble_weights``
    * Per-horizon degradation curves ``horizon_degradation`` (+3d/+7d/+10d/+14d)
    * **SST Feature-Ablation Check** (``sst_ablation``) on ``test_2026_all`` &
      ``pilot_2026_aug_oct`` quantifying exact RMSE/IoU/Brier gain from coupling
      NOAA OISST Sea Surface Temperature with Sea Ice Concentration!

Usage
-----
GPU smoke test (synthetic 96x736 benchmark for all 3 architectures):
    python 03_train_models.py --smoke-test

Full training, evaluation, ablation & 2026 forecast export:
    python 03_train_models.py --epochs 35 --batch-size 16 --season-weight 1.5
"""

from __future__ import annotations

import argparse
import concurrent.futures
import datetime as dt
import json
import math
import random
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import minimize, minimize_scalar
import torch
import torch.nn as nn

from models import (
    CONVGRU_OFFSETS,
    GRID_H,
    GRID_W,
    HORIZON_LABELS,
    HORIZONS,
    INPUT_WINDOW_DAYS,
    RESUNET_ICEC_OFFSETS,
    RESUNET_SST_OFFSETS,
    ArcticSeaIceLoss,
    build_convgru_features_gpu,
    build_model,
    build_resunet_features_gpu,
    count_parameters,
    gaussian_exceedance_prob,
    set_mc_dropout,
)

PROJECT_DIR = Path(__file__).resolve().parent
DEFAULT_DATA_PATH = PROJECT_DIR / "data" / "processed" / "arctic_ml.npz"
DEFAULT_OUTPUT_DIR = PROJECT_DIR / "outputs"

PILOT_START = dt.date(2026, 8, 22)
PILOT_END = dt.date(2026, 10, 11)
NAV_SEASON_MONTHS = {5, 6, 7, 8, 9, 10, 11}

DL_MODELS: Tuple[str, ...] = ("resunet_se", "convgru_unet", "dual_convnext_unet")
ALL_MODELS: Tuple[str, ...] = (
    "persistence",
    "climatology",
    "resunet_se",
    "convgru_unet",
    "dual_convnext_unet",
    "ensemble",
)


# ---------------------------------------------------------------------------
# Reproducibility & JSON Hygiene
# ---------------------------------------------------------------------------

def seed_everything(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def sanitize_json(obj: Any) -> Any:
    """Recursively convert numpy types to JSON-safe Python primitives with zero NaN/Inf."""
    if isinstance(obj, dict):
        return {str(k): sanitize_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [sanitize_json(v) for v in obj]
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating, float)):
        val = float(obj)
        if not math.isfinite(val):
            return None
        return round(val, 6)
    if isinstance(obj, (np.bool_, bool)):
        return bool(obj)
    if isinstance(obj, np.ndarray):
        return sanitize_json(obj.tolist())
    return obj


def parse_iso_date(s: str) -> dt.date:
    return dt.date.fromisoformat(str(s))


def date_to_doy_idx(d: dt.date) -> int:
    """0-indexed day of year in [0, 365] matching (366, H, W) climatology table."""
    return min(max(d.timetuple().tm_yday - 1, 0), 365)


# ---------------------------------------------------------------------------
# Data Container & Zero-Copy Threaded Prefetcher
# ---------------------------------------------------------------------------

class ArcticDataStore:
    """
    Holds the full NOAA OISST Arctic archive in compact float16 host RAM and
    keeps small static masks + DOY climatology permanently on GPU (~53 MB).
    """

    def __init__(self, npz_path: Path, device: torch.device) -> None:
        t0 = time.perf_counter()
        print(f"[Data] Loading {npz_path} ...")
        raw = np.load(npz_path, allow_pickle=False)

        self.dates_str: np.ndarray = raw["dates"].astype(str)
        self.dates: List[dt.date] = [parse_iso_date(s) for s in self.dates_str]
        self.date_to_idx: Dict[dt.date, int] = {d: i for i, d in enumerate(self.dates)}
        self.doy_idx: np.ndarray = np.array([date_to_doy_idx(d) for d in self.dates], dtype=np.int64)

        self.lat_ml: np.ndarray = raw["lat_ml"].astype(np.float32)
        self.lon_ml: np.ndarray = raw["lon_ml"].astype(np.float32)
        self.ocean_mask: np.ndarray = raw["ocean_mask_ml"].astype(bool)
        self.dist_to_coast: np.ndarray = raw["dist_to_coast_ml"].astype(np.float32)
        self.nsr_mask: np.ndarray = raw["nsr_corridor_mask"].astype(bool)
        self.chokepoint_names: List[str] = [str(x) for x in raw["chokepoint_names"].tolist()]
        self.chokepoint_masks: np.ndarray = raw["chokepoint_masks"].astype(bool)

        self.icec: np.ndarray = np.ascontiguousarray(raw["icec"], dtype=np.float16)
        self.sst: np.ndarray = np.ascontiguousarray(raw["sst"], dtype=np.float16)
        self.icec_clim_train: np.ndarray = np.ascontiguousarray(raw["icec_clim_train"], dtype=np.float16)

        assert self.icec.shape[1:] == (GRID_H, GRID_W), f"Unexpected grid shape {self.icec.shape}"
        assert self.sst.shape == self.icec.shape, "SST/ICEC shape mismatch"
        assert self.icec_clim_train.shape == (366, GRID_H, GRID_W), "Clim shape mismatch"
        assert not np.isnan(self.icec).any(), "NaNs detected in icec!"
        assert not np.isnan(self.sst).any(), "NaNs detected in sst!"
        assert not np.isnan(self.icec_clim_train).any(), "NaNs detected in icec_clim_train!"

        # Compute strictly leakage-free training-period (<=2022) ocean mean SST for ablation check
        train_day_idx = [i for i, d in enumerate(self.dates) if d.year <= 2022]
        if train_day_idx:
            # Sample up to 1000 evenly spaced training days for instant exact mean
            stride = max(len(train_day_idx) // 1000, 1)
            sub_idx = train_day_idx[::stride]
            self.train_ocean_mean_sst_c: float = float(
                np.mean(self.sst[sub_idx][:, self.ocean_mask].astype(np.float32))
            )
        else:
            self.train_ocean_mean_sst_c = 0.0

        lat_min, lat_max = float(self.lat_ml.min()), float(self.lat_ml.max())
        lat_1d = (self.lat_ml - lat_min) / max(lat_max - lat_min, 1e-6)
        lat_2d = np.broadcast_to(lat_1d[:, None], (GRID_H, GRID_W)).copy().astype(np.float32)

        chokepoint_union = np.any(self.chokepoint_masks, axis=0)

        self.device = device
        self.clim_gpu = torch.from_numpy(self.icec_clim_train).to(device=device, dtype=torch.float16)
        self.ocean_gpu = torch.from_numpy(self.ocean_mask.astype(np.float32))[None, None].to(device)
        self.dist_gpu = torch.from_numpy(self.dist_to_coast)[None, None].to(device)
        self.lat_gpu = torch.from_numpy(lat_2d)[None, None].to(device)
        self.nsr_gpu = torch.from_numpy(self.nsr_mask.astype(np.float32))[None, None].to(device)
        self.chokepoint_union_gpu = torch.from_numpy(
            chokepoint_union.astype(np.float32)
        )[None, None].to(device)

        elapsed = time.perf_counter() - t0
        print(
            f"[Data] Loaded {len(self.dates)} days ({self.dates[0]} .. {self.dates[-1]}), "
            f"grid=({GRID_H}, {GRID_W}), ocean_px={int(self.ocean_mask.sum())}, "
            f"nsr_px={int(self.nsr_mask.sum())}, train_mean_sst={self.train_ocean_mean_sst_c:.2f}C "
            f"in {elapsed:.2f}s."
        )

    def has_valid_input_window(self, d: dt.date) -> bool:
        for k in range(INPUT_WINDOW_DAYS):
            if (d - dt.timedelta(days=k)) not in self.date_to_idx:
                return False
        return True

    def _pack_sample(self, idx_t: int, d_t: dt.date) -> Dict[str, Any]:
        tgt_dates = [d_t + dt.timedelta(days=h) for h in HORIZONS]
        return {
            "issue_idx": idx_t,
            "issue_date": d_t,
            "doy_t": date_to_doy_idx(d_t),
            "doy_seq": [date_to_doy_idx(d_t + dt.timedelta(days=off)) for off in CONVGRU_OFFSETS],
            "doy_targets": [date_to_doy_idx(td) for td in tgt_dates],
            "in_res_icec": [self.date_to_idx[d_t + dt.timedelta(days=off)] for off in RESUNET_ICEC_OFFSETS],
            "in_res_sst": [self.date_to_idx[d_t + dt.timedelta(days=off)] for off in RESUNET_SST_OFFSETS],
            "in_gru": [self.date_to_idx[d_t + dt.timedelta(days=off)] for off in CONVGRU_OFFSETS],
            "tgt_indices": [self.date_to_idx.get(td, -1) for td in tgt_dates],
            "tgt_dates": tgt_dates,
        }

    def build_joint_samples(
        self,
        start_target_year: Optional[int] = None,
        end_target_year: Optional[int] = None,
        require_all_targets: bool = True,
    ) -> List[Dict[str, Any]]:
        """Calendar-aligned samples requiring t-13..t and all 4 targets t+3,+7,+10,+14."""
        samples: List[Dict[str, Any]] = []
        for idx_t, d_t in enumerate(self.dates):
            if not self.has_valid_input_window(d_t):
                continue
            tgt_dates = [d_t + dt.timedelta(days=h) for h in HORIZONS]
            if require_all_targets:
                if any(td not in self.date_to_idx for td in tgt_dates):
                    continue
                if start_target_year is not None and any(td.year < start_target_year for td in tgt_dates):
                    continue
                if end_target_year is not None and any(td.year > end_target_year for td in tgt_dates):
                    continue
            samples.append(self._pack_sample(idx_t, d_t))
        return samples

    def build_issue_samples_in_range(
        self, start_issue: dt.date, end_issue: dt.date
    ) -> List[Dict[str, Any]]:
        """Issue-date samples in [start_issue, end_issue] requiring only t-13..t."""
        samples: List[Dict[str, Any]] = []
        for idx_t, d_t in enumerate(self.dates):
            if d_t < start_issue or d_t > end_issue:
                continue
            if not self.has_valid_input_window(d_t):
                continue
            samples.append(self._pack_sample(idx_t, d_t))
        return samples


def _collate_raw_batch(
    store: ArcticDataStore,
    batch_samples: List[Dict[str, Any]],
    model_name: str,
    include_targets: bool = True,
    season_weight: float = 1.0,
    mean_season_weight: float = 1.0,
) -> Dict[str, torch.Tensor]:
    """Slice compact float16 snapshots from host RAM (no Windows multiprocessing duplication)."""
    out: Dict[str, torch.Tensor] = {}

    if model_name in ("resunet_se", "dual_convnext_unet"):
        icec_idx = np.array([s["in_res_icec"] for s in batch_samples], dtype=np.int64)
        sst_idx = np.array([s["in_res_sst"] for s in batch_samples], dtype=np.int64)
        out["icec_hist"] = torch.from_numpy(store.icec[icec_idx])
        out["sst_hist"] = torch.from_numpy(store.sst[sst_idx])
        out["doy_t"] = torch.tensor([s["doy_t"] for s in batch_samples], dtype=torch.long)
    elif model_name == "convgru_unet":
        gru_idx = np.array([s["in_gru"] for s in batch_samples], dtype=np.int64)
        out["icec_seq"] = torch.from_numpy(store.icec[gru_idx])
        out["sst_seq"] = torch.from_numpy(store.sst[gru_idx])
        out["doy_seq"] = torch.tensor([s["doy_seq"] for s in batch_samples], dtype=torch.long)
    else:
        raise ValueError(f"Unknown model_name={model_name!r}")

    out["doy_targets"] = torch.tensor([s["doy_targets"] for s in batch_samples], dtype=torch.long)

    if include_targets:
        tgt_idx = np.array([s["tgt_indices"] for s in batch_samples], dtype=np.int64)
        out["target"] = torch.from_numpy(store.icec[tgt_idx])

    if season_weight != 1.0:
        sw = [
            (season_weight if (s["issue_date"].month in NAV_SEASON_MONTHS) else 1.0)
            / mean_season_weight
            for s in batch_samples
        ]
        out["sample_weights"] = torch.tensor(sw, dtype=torch.float32)

    if torch.cuda.is_available():
        for k, v in out.items():
            out[k] = v.pin_memory()
    return out


class PrefetchBatchIterator:
    """Lightweight threaded batch prefetcher (zero RAM duplication on Windows)."""

    def __init__(
        self,
        store: ArcticDataStore,
        samples: List[Dict[str, Any]],
        model_name: str,
        batch_size: int,
        shuffle: bool = False,
        drop_last: bool = False,
        include_targets: bool = True,
        season_weight: float = 1.0,
        seed: int = 42,
    ) -> None:
        self.store = store
        self.samples = samples
        self.model_name = model_name
        self.batch_size = batch_size
        self.shuffle = shuffle
        self.drop_last = drop_last
        self.include_targets = include_targets
        self.season_weight = season_weight
        self.seed = seed

        if season_weight != 1.0 and len(samples) > 0:
            ws = [season_weight if (s["issue_date"].month in NAV_SEASON_MONTHS) else 1.0 for s in samples]
            self.mean_sw = float(np.mean(ws))
        else:
            self.mean_sw = 1.0

    def __len__(self) -> int:
        n = len(self.samples)
        return (n // self.batch_size) if self.drop_last else math.ceil(n / self.batch_size)

    def __iter__(self):
        order = list(range(len(self.samples)))
        if self.shuffle:
            random.Random(self.seed).shuffle(order)

        batches: List[List[Dict[str, Any]]] = []
        for start in range(0, len(order), self.batch_size):
            chunk = order[start : start + self.batch_size]
            if self.drop_last and len(chunk) < self.batch_size:
                continue
            batches.append([self.samples[i] for i in chunk])

        if not batches:
            return

        with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
            futures = [
                pool.submit(
                    _collate_raw_batch,
                    self.store, b, self.model_name, self.include_targets,
                    self.season_weight, self.mean_sw,
                )
                for b in batches[:2]
            ]
            next_idx = 2
            while futures:
                fut = futures.pop(0)
                if next_idx < len(batches):
                    futures.append(
                        pool.submit(
                            _collate_raw_batch,
                            self.store, batches[next_idx], self.model_name, self.include_targets,
                            self.season_weight, self.mean_sw,
                        )
                    )
                    next_idx += 1
                yield fut.result()


def forward_model_from_raw_batch(
    model: nn.Module,
    model_name: str,
    batch: Dict[str, torch.Tensor],
    store: ArcticDataStore,
    add_input_noise: float = 0.0,
    sst_override_value: Optional[float] = None,
) -> Tuple[Dict[str, torch.Tensor], torch.Tensor]:
    """Assemble input features directly on GPU and execute model forward pass."""
    dev = store.device
    doy_targets = batch["doy_targets"].to(dev, non_blocking=True)

    if model_name in ("resunet_se", "dual_convnext_unet"):
        x, base_icec = build_resunet_features_gpu(
            icec_hist=batch["icec_hist"].to(dev, non_blocking=True),
            sst_hist=batch["sst_hist"].to(dev, non_blocking=True),
            doy_t=batch["doy_t"].to(dev, non_blocking=True),
            doy_targets=doy_targets,
            clim_table=store.clim_gpu,
            ocean_mask=store.ocean_gpu,
            dist_to_coast=store.dist_gpu,
            lat_norm=store.lat_gpu,
            add_input_noise=add_input_noise,
            sst_override_value=sst_override_value,
        )
        out = model(x, base_icec=base_icec, ocean_mask=store.ocean_gpu)
        return out, base_icec

    if model_name == "convgru_unet":
        x_seq, x_ctx, base_icec = build_convgru_features_gpu(
            icec_seq=batch["icec_seq"].to(dev, non_blocking=True),
            sst_seq=batch["sst_seq"].to(dev, non_blocking=True),
            doy_seq=batch["doy_seq"].to(dev, non_blocking=True),
            doy_targets=doy_targets,
            clim_table=store.clim_gpu,
            ocean_mask=store.ocean_gpu,
            dist_to_coast=store.dist_gpu,
            lat_norm=store.lat_gpu,
            add_input_noise=add_input_noise,
            sst_override_value=sst_override_value,
        )
        out = model(x_seq, x_ctx, base_icec=base_icec, ocean_mask=store.ocean_gpu)
        return out, base_icec

    raise ValueError(f"Unknown model_name={model_name!r}")


# ---------------------------------------------------------------------------
# Training Loop
# ---------------------------------------------------------------------------

def train_single_model(
    model_name: str,
    store: ArcticDataStore,
    train_samples: List[Dict[str, Any]],
    val_samples: List[Dict[str, Any]],
    checkpoint_path: Path,
    epochs: int,
    batch_size: int,
    lr: float,
    weight_decay: float,
    patience: int,
    season_weight: float,
    seed: int,
    model_kwargs: Dict[str, Any],
    scheduler_type: str = "cosine",
) -> Tuple[nn.Module, Dict[str, Any]]:
    """Train one architecture with bf16 AMP, AdamW, CosineAnnealingLR, and early stopping."""
    dev = store.device
    use_cuda = dev.type == "cuda"
    seed_everything(seed)

    model = build_model(model_name, **model_kwargs).to(dev)
    if use_cuda:
        model = model.to(memory_format=torch.channels_last)
    param_info = count_parameters(model)
    print(
        f"\n{'='*76}\n"
        f"[Train] {model_name} | params={param_info['total']:,} | "
        f"train={len(train_samples)} | val={len(val_samples)} | "
        f"bs={batch_size} | epochs={epochs} | lr={lr} | season_w={season_weight}\n"
        f"{'='*76}"
    )

    criterion = ArcticSeaIceLoss(
        ocean_mask=store.ocean_gpu,
        nsr_mask=store.nsr_gpu,
        chokepoint_union_mask=store.chokepoint_union_gpu,
    ).to(dev)

    optimizer = torch.optim.AdamW(
        model.parameters(), lr=lr, weight_decay=weight_decay, fused=use_cuda
    )
    if scheduler_type == "cosine":
        # 1-epoch warmup (0.5x -> 1.0x) then smooth CosineAnnealingLR over remaining epochs
        def _cos_lambda(ep_idx: int) -> float:
            if ep_idx == 0:
                return 0.5
            prog = (ep_idx - 1) / max(epochs - 1, 1)
            return 0.02 + 0.98 * 0.5 * (1.0 + math.cos(math.pi * min(prog, 1.0)))

        scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=_cos_lambda)
    else:
        for pg in optimizer.param_groups:
            pg["lr"] = lr * 0.5
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode="min", factor=0.5, patience=2, threshold=1e-4, min_lr=1e-5
        )

    if use_cuda:
        torch.cuda.reset_peak_memory_stats(dev)

    best_val_loss = float("inf")
    best_epoch = 0
    epochs_no_improve = 0
    history: Dict[str, List[float]] = {
        "train_loss": [],
        "val_loss": [],
        "val_nsr_rmse_7d": [],
        "val_nsr_rmse_14d": [],
        "val_ocean_mae_14d": [],
        "lr": [],
    }

    t_train_start = time.perf_counter()
    epoch_times: List[float] = []
    ocean_px = float(store.ocean_mask.sum())
    nsr_px = float(store.nsr_mask.sum())

    for epoch in range(1, epochs + 1):
        t_ep = time.perf_counter()
        model.train()
        train_loss_sum = 0.0
        n_train_batches = 0

        train_loader = PrefetchBatchIterator(
            store=store,
            samples=train_samples,
            model_name=model_name,
            batch_size=batch_size,
            shuffle=True,
            drop_last=len(train_samples) >= batch_size,
            include_targets=True,
            season_weight=season_weight,
            seed=seed + epoch * 1009,
        )

        for batch in train_loader:
            target = batch["target"].to(dev, non_blocking=True).float()
            sw = batch["sample_weights"].to(dev, non_blocking=True) if "sample_weights" in batch else None

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type=dev.type, dtype=torch.bfloat16, enabled=use_cuda):
                outputs, base_icec = forward_model_from_raw_batch(
                    model, model_name, batch, store, add_input_noise=0.012
                )
            loss, _ = criterion(outputs, target, base_icec, sample_weights=sw)

            if not torch.isfinite(loss):
                raise RuntimeError(f"[{model_name}] Non-finite loss at epoch {epoch}: {loss.item()}")

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()

            train_loss_sum += float(loss.detach().item())
            n_train_batches += 1

        avg_train_loss = train_loss_sum / max(n_train_batches, 1)

        # Deterministic validation pass
        model.eval()
        val_loss_sum = 0.0
        val_count = 0
        nsr_se_7 = 0.0
        nsr_se_14 = 0.0
        ocean_ae_14 = 0.0

        val_loader = PrefetchBatchIterator(
            store=store,
            samples=val_samples,
            model_name=model_name,
            batch_size=batch_size,
            shuffle=False,
            drop_last=False,
            include_targets=True,
            season_weight=1.0,
        )

        with torch.no_grad():
            for batch in val_loader:
                target = batch["target"].to(dev, non_blocking=True).float()
                bsz = target.shape[0]
                with torch.amp.autocast(device_type=dev.type, dtype=torch.bfloat16, enabled=use_cuda):
                    outputs, base_icec = forward_model_from_raw_batch(
                        model, model_name, batch, store, add_input_noise=0.0
                    )
                vloss, _ = criterion(outputs, target, base_icec, sample_weights=None)
                val_loss_sum += float(vloss.item()) * bsz

                pred = outputs["pred_mean"].float()
                err7 = (pred[:, 1:2] - target[:, 1:2]) * store.nsr_gpu
                err14_nsr = (pred[:, 3:4] - target[:, 3:4]) * store.nsr_gpu
                err14_oc = (pred[:, 3:4] - target[:, 3:4]).abs() * store.ocean_gpu

                nsr_se_7 += float((err7 * err7).sum().item())
                nsr_se_14 += float((err14_nsr * err14_nsr).sum().item())
                ocean_ae_14 += float(err14_oc.sum().item())
                val_count += bsz

        avg_val_loss = val_loss_sum / max(val_count, 1)
        val_nsr_rmse_7d = math.sqrt(nsr_se_7 / max(val_count * nsr_px, 1.0))
        val_nsr_rmse_14d = math.sqrt(nsr_se_14 / max(val_count * nsr_px, 1.0))
        val_ocean_mae_14d = ocean_ae_14 / max(val_count * ocean_px, 1.0)
        cur_lr = float(optimizer.param_groups[0]["lr"])

        if scheduler_type == "cosine":
            scheduler.step()
        else:
            if epoch == 1:
                for pg in optimizer.param_groups:
                    pg["lr"] = lr
            else:
                scheduler.step(avg_val_loss)

        ep_sec = time.perf_counter() - t_ep
        epoch_times.append(ep_sec)

        history["train_loss"].append(avg_train_loss)
        history["val_loss"].append(avg_val_loss)
        history["val_nsr_rmse_7d"].append(val_nsr_rmse_7d)
        history["val_nsr_rmse_14d"].append(val_nsr_rmse_14d)
        history["val_ocean_mae_14d"].append(val_ocean_mae_14d)
        history["lr"].append(cur_lr)

        improved = avg_val_loss < best_val_loss - 1e-5
        if improved:
            best_val_loss = avg_val_loss
            best_epoch = epoch
            epochs_no_improve = 0
            checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
            torch.save(
                {
                    "model_name": model_name,
                    "model_kwargs": dict(model_kwargs),
                    "model_state_dict": model.state_dict(),
                    "best_epoch": best_epoch,
                    "best_val_loss": float(best_val_loss),
                    "val_nsr_rmse_7d": float(val_nsr_rmse_7d),
                    "val_nsr_rmse_14d": float(val_nsr_rmse_14d),
                    "horizons": list(HORIZONS),
                },
                checkpoint_path,
            )
            tag = " *BEST*"
        else:
            epochs_no_improve += 1
            tag = ""

        print(
            f"[{model_name}] Ep {epoch:02d}/{epochs:02d} ({ep_sec:5.1f}s) | "
            f"tr_loss={avg_train_loss:.4f} | val_loss={avg_val_loss:.4f} | "
            f"val_nsr_rmse(7d/14d)={val_nsr_rmse_7d:.4f}/{val_nsr_rmse_14d:.4f} | "
            f"val_oc_mae(14d)={val_ocean_mae_14d:.4f} | lr={cur_lr:.2e}{tag}",
            flush=True,
        )

        if epochs_no_improve >= patience:
            print(f"[{model_name}] Early stopping triggered at epoch {epoch} (best={best_epoch}).")
            break

    total_train_sec = time.perf_counter() - t_train_start
    peak_vram_gb = (
        float(torch.cuda.max_memory_allocated(dev) / (1024 ** 3)) if use_cuda else 0.0
    )

    ckpt = torch.load(checkpoint_path, map_location=dev, weights_only=True)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    summary = {
        "params": param_info["total"],
        "best_epoch": best_epoch,
        "epochs_trained": len(epoch_times),
        "best_val_loss": best_val_loss,
        "train_time_sec": total_train_sec,
        "sec_per_epoch": float(np.mean(epoch_times)) if epoch_times else 0.0,
        "peak_vram_gb": peak_vram_gb,
        "batch_size": batch_size,
        "model_kwargs": dict(model_kwargs),
        "history": history,
    }
    summ_path = checkpoint_path.parent / f"train_summary_{model_name}.json"
    with open(summ_path, "w", encoding="utf-8") as sf:
        json.dump(sanitize_json(summary), sf, indent=2)
    return model, summary


# ---------------------------------------------------------------------------
# MC-Dropout Inference, 3-Model Convex Ensemble & Variance Calibration
# ---------------------------------------------------------------------------

@torch.no_grad()
def predict_mc_dropout(
    model: nn.Module,
    model_name: str,
    store: ArcticDataStore,
    samples: List[Dict[str, Any]],
    batch_size: int = 16,
    mc_passes: int = 6,
    seed: int = 1234,
    sst_override_value: Optional[float] = None,
) -> Dict[str, np.ndarray]:
    """
    Run ``mc_passes`` MC-Dropout forward passes and decompose uncertainty via
    the Law of Total Variance:
      - mean    : (N, 4, H, W) float16
      - var_ale : (N, 4, H, W) float16
      - var_epi : (N, 4, H, W) float16
    """
    dev = store.device
    use_cuda = dev.type == "cuda"
    n = len(samples)

    out_mean = np.zeros((n, len(HORIZONS), GRID_H, GRID_W), dtype=np.float16)
    out_ale = np.zeros((n, len(HORIZONS), GRID_H, GRID_W), dtype=np.float16)
    out_epi = np.zeros((n, len(HORIZONS), GRID_H, GRID_W), dtype=np.float16)

    if n == 0:
        return {"mean": out_mean, "var_ale": out_ale, "var_epi": out_epi}

    set_mc_dropout(model, enabled=(mc_passes > 1))
    seed_everything(seed)

    loader = PrefetchBatchIterator(
        store=store,
        samples=samples,
        model_name=model_name,
        batch_size=batch_size,
        shuffle=False,
        drop_last=False,
        include_targets=False,
        season_weight=1.0,
    )

    cursor = 0
    for batch in loader:
        bsz = batch["doy_targets"].shape[0]
        sum_mu = torch.zeros((bsz, len(HORIZONS), GRID_H, GRID_W), device=dev, dtype=torch.float32)
        sum_mu2 = torch.zeros_like(sum_mu)
        sum_var = torch.zeros_like(sum_mu)

        for _ in range(max(mc_passes, 1)):
            with torch.amp.autocast(device_type=dev.type, dtype=torch.bfloat16, enabled=use_cuda):
                res, _ = forward_model_from_raw_batch(
                    model, model_name, batch, store,
                    add_input_noise=0.0,
                    sst_override_value=sst_override_value,
                )
            mu = res["pred_mean"].float()
            var = torch.exp(res["log_var"].float()) * store.ocean_gpu
            sum_mu += mu
            sum_mu2 += mu * mu
            sum_var += var

        k_f = float(max(mc_passes, 1))
        mean_b = (sum_mu / k_f).clamp(0.0, 1.0) * store.ocean_gpu
        var_epi_b = (sum_mu2 / k_f - mean_b * mean_b).clamp_min(0.0) * store.ocean_gpu
        var_ale_b = (sum_var / k_f).clamp_min(0.0) * store.ocean_gpu

        out_mean[cursor : cursor + bsz] = mean_b.cpu().numpy().astype(np.float16)
        out_ale[cursor : cursor + bsz] = var_ale_b.cpu().numpy().astype(np.float16)
        out_epi[cursor : cursor + bsz] = var_epi_b.cpu().numpy().astype(np.float16)
        cursor += bsz

    set_mc_dropout(model, enabled=False)
    return {"mean": out_mean, "var_ale": out_ale, "var_epi": out_epi}


def combine_ensemble_arrays(
    preds_by_model: Dict[str, Dict[str, np.ndarray]],
    weights_by_horizon: List[List[float]],
) -> Dict[str, np.ndarray]:
    """
    Combine 3 probabilistic models via exact Law of Total Variance for a
    convex Gaussian mixture:
        mu_ens  = sum_m w_m * mu_m
        var_tot = sum_m w_m * (var_ale_m + var_epi_m) + sum_m w_m * (mu_m - mu_ens)^2
    """
    ref = preds_by_model[DL_MODELS[0]]["mean"]
    ens_mean = np.zeros_like(ref, dtype=np.float16)
    ens_var = np.zeros_like(ref, dtype=np.float16)

    for h, w_vec in enumerate(weights_by_horizon):
        mus = [preds_by_model[m]["mean"][:, h].astype(np.float32) for m in DL_MODELS]
        vs = [
            preds_by_model[m]["var_ale"][:, h].astype(np.float32)
            + preds_by_model[m]["var_epi"][:, h].astype(np.float32)
            for m in DL_MODELS
        ]
        mu_ens = np.zeros_like(mus[0], dtype=np.float32)
        for wm, mm in zip(w_vec, mus):
            mu_ens += wm * mm

        var_tot = np.zeros_like(mus[0], dtype=np.float32)
        for wm, mm, vm in zip(w_vec, mus, vs):
            var_tot += wm * (vm + (mm - mu_ens) ** 2)

        ens_mean[:, h] = np.clip(mu_ens, 0.0, 1.0).astype(np.float16)
        ens_var[:, h] = np.clip(var_tot, 0.0, 1.0).astype(np.float16)

    return {"mean": ens_mean, "var_tot": ens_var}


def fit_ensemble_weights_and_calibration(
    store: ArcticDataStore,
    val_samples: List[Dict[str, Any]],
    val_preds: Dict[str, Dict[str, np.ndarray]],
) -> Dict[str, Any]:
    """
    On ``val`` (2023..2024):
      1. Optimize per-horizon convex weights (w1, w2, w3 >= 0, sum=1) for
         (ResUNetSE, ConvGRUUNet, DualStreamConvNeXtUNet) minimizing NSR+ocean
         weighted MSE via SLSQP on the exact quadratic Gram matrix!
      2. Optimize per-horizon temperature scale tau > 0 for every DL model &
         the ensemble minimizing Gaussian NLL + 4*(Brier@0.15 + Brier@0.40).
    """
    tgt_idx = np.array([s["tgt_indices"] for s in val_samples], dtype=np.int64)
    val_tgt = store.icec[tgt_idx].astype(np.float32)

    ocean_flat = store.ocean_mask.reshape(-1)
    # Weight NSR 2x + Arctic ocean 1x for ensemble weight optimization
    w_grid = (store.ocean_mask.astype(np.float32) + store.nsr_mask.astype(np.float32)).reshape(-1)
    w_ocean = w_grid[ocean_flat]
    w_ocean_norm = w_ocean / float(np.sum(w_ocean))

    weights_by_horizon: List[List[float]] = []
    weights_named: Dict[str, Dict[str, float]] = {}

    for h, h_label in enumerate(HORIZON_LABELS):
        # Compute 3x3 weighted residual Gram matrix E_i^T W E_j (fast & exact!)
        y = val_tgt[:, h].reshape(len(val_samples), -1)[:, ocean_flat]
        errs = [
            val_preds[m]["mean"][:, h].reshape(len(val_samples), -1)[:, ocean_flat].astype(np.float32) - y
            for m in DL_MODELS
        ]
        gram = np.zeros((3, 3), dtype=np.float64)
        for i in range(3):
            for j in range(i, 3):
                val_ij = float(np.mean(np.sum((errs[i] * errs[j]) * w_ocean_norm[None, :], axis=1)))
                gram[i, j] = val_ij
                gram[j, i] = val_ij

        def quad_obj(w: np.ndarray) -> float:
            return float(w @ gram @ w)

        def quad_grad(w: np.ndarray) -> np.ndarray:
            return 2.0 * (gram @ w)

        res = minimize(
            quad_obj,
            x0=np.array([1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0], dtype=np.float64),
            jac=quad_grad,
            method="SLSQP",
            bounds=[(0.0, 1.0)] * 3,
            constraints=[{"type": "eq", "fun": lambda w: np.sum(w) - 1.0, "jac": lambda w: np.ones(3)}],
            options={"ftol": 1e-12, "maxiter": 200},
        )
        w_opt = np.clip(res.x, 0.0, 1.0)
        w_opt = w_opt / max(float(np.sum(w_opt)), 1e-12)
        w_list = [round(float(x), 4) for x in w_opt]
        # Re-normalize rounded sum to 1.0 cleanly
        w_list[-1] = round(1.0 - sum(w_list[:-1]), 4)
        weights_by_horizon.append(w_list)
        weights_named[h_label] = {m: w_list[idx] for idx, m in enumerate(DL_MODELS)}

    val_ens = combine_ensemble_arrays(val_preds, weights_by_horizon)

    def _fit_tau(mean_arr: np.ndarray, var_arr: np.ndarray) -> List[float]:
        step = max(len(val_samples) // 160, 1)
        taus: List[float] = []
        for h in range(len(HORIZONS)):
            mu = mean_arr[::step, h].reshape(-1, GRID_H * GRID_W)[:, ocean_flat].astype(np.float32).ravel()
            var = var_arr[::step, h].reshape(-1, GRID_H * GRID_W)[:, ocean_flat].astype(np.float32).ravel()
            y = val_tgt[::step, h].reshape(-1, GRID_H * GRID_W)[:, ocean_flat].ravel()

            err2 = (y - mu) ** 2
            y15 = (y >= 0.15).astype(np.float32)
            y40 = (y >= 0.40).astype(np.float32)
            raw_std = np.sqrt(np.clip(var, 1e-6, 1.0))

            mu_t = torch.from_numpy(mu)
            std_t = torch.from_numpy(raw_std)
            err2_t = torch.from_numpy(err2)
            y15_t = torch.from_numpy(y15)
            y40_t = torch.from_numpy(y40)

            def obj(tau: float) -> float:
                s = (std_t * float(tau)).clamp_min(0.005)
                v = s * s
                nll = float(0.5 * torch.mean(err2_t / v + torch.log(v)).item())
                p15 = gaussian_exceedance_prob(mu_t, s, 0.15)
                p40 = gaussian_exceedance_prob(mu_t, s, 0.40)
                b15 = float(torch.mean((p15 - y15_t) ** 2).item())
                b40 = float(torch.mean((p40 - y40_t) ** 2).item())
                return nll + 4.0 * (b15 + b40)

            res = minimize_scalar(obj, bounds=(0.25, 3.0), method="bounded", options={"xatol": 1e-2})
            taus.append(round(float(res.x), 4))
        return taus

    taus_by_model: Dict[str, List[float]] = {}
    for m in DL_MODELS:
        v_m = val_preds[m]["var_ale"].astype(np.float32) + val_preds[m]["var_epi"].astype(np.float32)
        taus_by_model[m] = _fit_tau(val_preds[m]["mean"], v_m)
    taus_by_model["ensemble"] = _fit_tau(val_ens["mean"], val_ens["var_tot"].astype(np.float32))

    print("[Calib] Optimal convex ensemble weights (val 2023-2024):")
    for h_lbl in HORIZON_LABELS:
        print(f"  {h_lbl:>3s}: {weights_named[h_lbl]}")
    print(f"[Calib] Variance scale tau by horizon {HORIZON_LABELS}:")
    for m_k, t_v in taus_by_model.items():
        print(f"  {m_k:18s}: {t_v}")

    return {
        "weights_by_horizon": weights_by_horizon,
        "ensemble_weights": weights_named,
        "tau_by_model": taus_by_model,
    }


# ---------------------------------------------------------------------------
# Comprehensive Evaluation & SST Feature-Ablation Engine
# ---------------------------------------------------------------------------

def _compute_region_metrics(
    pred: np.ndarray,
    actual: np.ndarray,
    prob15: np.ndarray,
    prob40: np.ndarray,
    persist_rmse: Optional[float] = None,
) -> Dict[str, Any]:
    diff = pred - actual
    mae = float(np.mean(np.abs(diff)))
    rmse = float(np.sqrt(np.mean(diff * diff)))

    if persist_rmse is None:
        skill = 0.0
    elif persist_rmse < 1e-7:
        skill = 0.0 if rmse < 1e-7 else -1.0
    else:
        skill = float(1.0 - rmse / persist_rmse)

    p15_bin = pred >= 0.15
    a15_bin = actual >= 0.15
    tp15 = int(np.sum(p15_bin & a15_bin))
    fp15 = int(np.sum(p15_bin & (~a15_bin)))
    fn15 = int(np.sum((~p15_bin) & a15_bin))
    iou15 = 1.0 if (tp15 + fp15 + fn15) == 0 else float(tp15 / (tp15 + fp15 + fn15))
    f115 = 1.0 if (2 * tp15 + fp15 + fn15) == 0 else float((2 * tp15) / (2 * tp15 + fp15 + fn15))

    p40_bin = pred >= 0.40
    a40_bin = actual >= 0.40
    tp40 = int(np.sum(p40_bin & a40_bin))
    fp40 = int(np.sum(p40_bin & (~a40_bin)))
    fn40 = int(np.sum((~p40_bin) & a40_bin))
    f140 = 1.0 if (2 * tp40 + fp40 + fn40) == 0 else float((2 * tp40) / (2 * tp40 + fp40 + fn40))

    brier15 = float(np.mean((prob15 - a15_bin.astype(np.float32)) ** 2))
    brier40 = float(np.mean((prob40 - a40_bin.astype(np.float32)) ** 2))

    return {
        "mae": mae,
        "rmse": rmse,
        "skill_vs_persist": skill,
        "ice_edge_iou_15": iou15,
        "ice_edge_f1_15": f115,
        "hazard_f1_40": f140,
        "brier_15": brier15,
        "brier_40": brier40,
        "actual_ice15_frac": float(np.mean(a15_bin)),
        "actual_ice40_frac": float(np.mean(a40_bin)),
    }


def _compute_calibration_summary(
    pred_oc: np.ndarray,
    std_oc: np.ndarray,
    actual_oc: np.ndarray,
    prob15_oc: np.ndarray,
    prob40_oc: np.ndarray,
    pred_nsr: np.ndarray,
    std_nsr: np.ndarray,
    actual_nsr: np.ndarray,
) -> Dict[str, Any]:
    abs_err = np.abs(pred_oc - actual_oc).ravel()
    std_flat = std_oc.ravel()

    def _pearson(a: np.ndarray, b: np.ndarray) -> float:
        a_c = a - np.mean(a)
        b_c = b - np.mean(b)
        denom = float(np.sqrt(np.sum(a_c * a_c) * np.sum(b_c * b_c)))
        return 0.0 if denom < 1e-12 else float(np.sum(a_c * b_c) / denom)

    pearson_r = _pearson(std_flat, abs_err)
    nsr_pearson_r = _pearson(std_nsr.ravel(), np.abs(pred_nsr - actual_nsr).ravel())
    rmse_oc = float(np.sqrt(np.mean((pred_oc - actual_oc) ** 2)))
    rms_std = float(np.sqrt(np.mean(std_flat * std_flat)))
    spread_skill = float(rms_std / max(rmse_oc, 1e-7))

    def _reliability(probs: np.ndarray, y_bin: np.ndarray) -> Tuple[List[Dict[str, Any]], float]:
        p = probs.ravel()
        y = y_bin.ravel().astype(np.float32)
        edges = np.linspace(0.0, 1.0, 11)
        bins: List[Dict[str, Any]] = []
        ece = 0.0
        total = max(len(p), 1)
        for bi in range(10):
            lo, hi = float(edges[bi]), float(edges[bi + 1])
            sel = ((p >= lo) & (p < hi)) if bi < 9 else ((p >= lo) & (p <= hi))
            cnt = int(np.sum(sel))
            if cnt > 0:
                mp = float(np.mean(p[sel]))
                ef = float(np.mean(y[sel]))
                ece += (cnt / total) * abs(mp - ef)
            else:
                mp, ef = None, None
            bins.append(
                {
                    "bin_low": round(lo, 2),
                    "bin_high": round(hi, 2),
                    "mean_pred_prob": mp,
                    "empirical_freq": ef,
                    "count": cnt,
                }
            )
        return bins, float(ece)

    rel15, ece15 = _reliability(prob15_oc, actual_oc >= 0.15)
    rel40, ece40 = _reliability(prob40_oc, actual_oc >= 0.40)

    return {
        "pearson_r": pearson_r,
        "nsr_pearson_r": nsr_pearson_r,
        "mean_std": float(np.mean(std_flat)),
        "mean_abs_err": float(np.mean(abs_err)),
        "rms_std": rms_std,
        "rmse": rmse_oc,
        "spread_skill_ratio": spread_skill,
        "ece_15": ece15,
        "ece_40": ece40,
        "reliability_bins": rel15,
        "reliability_bins_15": rel15,
        "reliability_bins_40": rel40,
    }


def evaluate_split(
    split_name: str,
    store: ArcticDataStore,
    issue_samples: List[Dict[str, Any]],
    preds_by_model: Dict[str, Dict[str, np.ndarray]],
    p_ens: Dict[str, np.ndarray],
    calib: Dict[str, Any],
    target_start: dt.date,
    target_end: dt.date,
) -> Dict[str, Any]:
    """
    Evaluate all 6 models (persistence, climatology, resunet_se, convgru_unet,
    dual_convnext_unet, ensemble) on the EXACT same target dates in [target_start, target_end].
    """
    ocean_flat = store.ocean_mask.reshape(-1)
    nsr_flat = store.nsr_mask.reshape(-1)
    cp_flats = [m.reshape(-1) for m in store.chokepoint_masks]
    issue_pos = {s["issue_date"]: i for i, s in enumerate(issue_samples)}

    by_model: Dict[str, Dict[str, Any]] = {m: {} for m in ALL_MODELS}
    n_samples_by_h: Dict[str, int] = {}
    all_target_dates: List[dt.date] = []

    for h_idx, (h_days, h_label) in enumerate(zip(HORIZONS, HORIZON_LABELS)):
        pairs: List[Tuple[int, int, int, dt.date]] = []
        for t_idx, t_date in enumerate(store.dates):
            if t_date < target_start or t_date > target_end:
                continue
            iss_date = t_date - dt.timedelta(days=h_days)
            if iss_date in issue_pos:
                sp = issue_pos[iss_date]
                pairs.append((sp, issue_samples[sp]["issue_idx"], t_idx, t_date))

        n_samples_by_h[h_label] = len(pairs)
        if not pairs:
            for m in ALL_MODELS:
                by_model[m][h_label] = None
            continue

        all_target_dates.extend([p[3] for p in pairs])
        sp_arr = np.array([p[0] for p in pairs], dtype=np.int64)
        iss_arr = np.array([p[1] for p in pairs], dtype=np.int64)
        tgt_arr = np.array([p[2] for p in pairs], dtype=np.int64)
        doy_tgt_arr = store.doy_idx[tgt_arr]

        actual_full = store.icec[tgt_arr].reshape(len(pairs), -1).astype(np.float32)
        preds_map: Dict[str, Dict[str, Optional[np.ndarray]]] = {}

        pers_pred = store.icec[iss_arr].reshape(len(pairs), -1).astype(np.float32)
        preds_map["persistence"] = {
            "mean": pers_pred,
            "std": None,
            "prob15": (pers_pred >= 0.15).astype(np.float32),
            "prob40": (pers_pred >= 0.40).astype(np.float32),
        }

        clim_pred = store.icec_clim_train[doy_tgt_arr].reshape(len(pairs), -1).astype(np.float32)
        preds_map["climatology"] = {
            "mean": clim_pred,
            "std": None,
            "prob15": (clim_pred >= 0.15).astype(np.float32),
            "prob40": (clim_pred >= 0.40).astype(np.float32),
        }

        def _pack_prob(mean_a: np.ndarray, var_a: np.ndarray, tau: float) -> Dict[str, np.ndarray]:
            mu = mean_a[sp_arr, h_idx].reshape(len(pairs), -1).astype(np.float32)
            v = var_a[sp_arr, h_idx].reshape(len(pairs), -1).astype(np.float32)
            std = np.clip(np.sqrt(np.clip(v, 1e-6, 1.0)) * tau, 0.005, 1.0)
            mu_t = torch.from_numpy(mu)
            std_t = torch.from_numpy(std)
            p15 = gaussian_exceedance_prob(mu_t, std_t, 0.15).numpy().astype(np.float32)
            p40 = gaussian_exceedance_prob(mu_t, std_t, 0.40).numpy().astype(np.float32)
            return {"mean": mu, "std": std, "prob15": p15, "prob40": p40}

        for m in DL_MODELS:
            v_m = preds_by_model[m]["var_ale"].astype(np.float32) + preds_by_model[m]["var_epi"].astype(np.float32)
            preds_map[m] = _pack_prob(preds_by_model[m]["mean"], v_m, calib["tau_by_model"][m][h_idx])

        preds_map["ensemble"] = _pack_prob(
            p_ens["mean"], p_ens["var_tot"], calib["tau_by_model"]["ensemble"][h_idx]
        )

        # Persistence reference RMSEs
        pers_oc = _compute_region_metrics(
            preds_map["persistence"]["mean"][:, ocean_flat],
            actual_full[:, ocean_flat],
            preds_map["persistence"]["prob15"][:, ocean_flat],
            preds_map["persistence"]["prob40"][:, ocean_flat],
        )
        pers_nsr = _compute_region_metrics(
            preds_map["persistence"]["mean"][:, nsr_flat],
            actual_full[:, nsr_flat],
            preds_map["persistence"]["prob15"][:, nsr_flat],
            preds_map["persistence"]["prob40"][:, nsr_flat],
        )
        pers_cp_rmse = {
            cp_name: _compute_region_metrics(
                preds_map["persistence"]["mean"][:, cp_mask],
                actual_full[:, cp_mask],
                preds_map["persistence"]["prob15"][:, cp_mask],
                preds_map["persistence"]["prob40"][:, cp_mask],
            )["rmse"]
            for cp_name, cp_mask in zip(store.chokepoint_names, cp_flats)
        }

        for m in ALL_MODELS:
            pm = preds_map[m]
            oc_metrics = _compute_region_metrics(
                pm["mean"][:, ocean_flat], actual_full[:, ocean_flat],
                pm["prob15"][:, ocean_flat], pm["prob40"][:, ocean_flat],
                persist_rmse=None if m == "persistence" else pers_oc["rmse"],
            )
            nsr_metrics = _compute_region_metrics(
                pm["mean"][:, nsr_flat], actual_full[:, nsr_flat],
                pm["prob15"][:, nsr_flat], pm["prob40"][:, nsr_flat],
                persist_rmse=None if m == "persistence" else pers_nsr["rmse"],
            )
            cp_metrics = {
                cp_name: _compute_region_metrics(
                    pm["mean"][:, cp_mask], actual_full[:, cp_mask],
                    pm["prob15"][:, cp_mask], pm["prob40"][:, cp_mask],
                    persist_rmse=None if m == "persistence" else pers_cp_rmse[cp_name],
                )
                for cp_name, cp_mask in zip(store.chokepoint_names, cp_flats)
            }
            calib_block = None
            if pm["std"] is not None:
                calib_block = _compute_calibration_summary(
                    pred_oc=pm["mean"][:, ocean_flat],
                    std_oc=pm["std"][:, ocean_flat],
                    actual_oc=actual_full[:, ocean_flat],
                    prob15_oc=pm["prob15"][:, ocean_flat],
                    prob40_oc=pm["prob40"][:, ocean_flat],
                    pred_nsr=pm["mean"][:, nsr_flat],
                    std_nsr=pm["std"][:, nsr_flat],
                    actual_nsr=actual_full[:, nsr_flat],
                )

            by_model[m][h_label] = {
                "arctic_ocean": oc_metrics,
                "nsr_corridor": nsr_metrics,
                "chokepoints": cp_metrics,
                "calibration": calib_block,
            }

    date_range = (
        [min(all_target_dates).isoformat(), max(all_target_dates).isoformat()]
        if all_target_dates
        else [None, None]
    )

    print(f"\n[Eval] Split={split_name} | targets={date_range} | counts={n_samples_by_h}")
    for h_label in HORIZON_LABELS:
        if by_model["ensemble"][h_label] is None:
            continue
        p_r = by_model["persistence"][h_label]["nsr_corridor"]["rmse"]
        c_r = by_model["climatology"][h_label]["nsr_corridor"]["rmse"]
        r_r = by_model["resunet_se"][h_label]["nsr_corridor"]["rmse"]
        g_r = by_model["convgru_unet"][h_label]["nsr_corridor"]["rmse"]
        d_r = by_model["dual_convnext_unet"][h_label]["nsr_corridor"]["rmse"]
        e_r = by_model["ensemble"][h_label]["nsr_corridor"]["rmse"]
        e_sk = by_model["ensemble"][h_label]["nsr_corridor"]["skill_vs_persist"]
        e_iou = by_model["ensemble"][h_label]["nsr_corridor"]["ice_edge_iou_15"]
        e_pr = by_model["ensemble"][h_label]["calibration"]["pearson_r"]
        print(
            f"  {h_label:>3s} NSR RMSE | pers={p_r:.4f} clim={c_r:.4f} "
            f"resunet={r_r:.4f} convgru={g_r:.4f} convnext={d_r:.4f} ens={e_r:.4f} "
            f"(skill={e_sk:+.3f}, IoU15={e_iou:.3f}, cal_r={e_pr:.3f})"
        )

    return {
        "n_samples_by_horizon": n_samples_by_h,
        "date_range": date_range,
        "by_model": by_model,
    }


def build_horizon_degradation_curves(eval_splits: Dict[str, Any]) -> Dict[str, Any]:
    """Extract clean per-horizon (+3d,+7d,+10d,+14d) degradation curves for every split & model."""
    curves: Dict[str, Any] = {}
    for split_name, split_data in eval_splits.items():
        curves[split_name] = {}
        for m in ALL_MODELS:
            m_data = split_data["by_model"].get(m, {})
            curves[split_name][m] = {
                "horizons": list(HORIZON_LABELS),
                "nsr_rmse": [m_data[h]["nsr_corridor"]["rmse"] if m_data.get(h) else None for h in HORIZON_LABELS],
                "nsr_mae": [m_data[h]["nsr_corridor"]["mae"] if m_data.get(h) else None for h in HORIZON_LABELS],
                "nsr_skill_vs_persist": [
                    m_data[h]["nsr_corridor"]["skill_vs_persist"] if m_data.get(h) else None for h in HORIZON_LABELS
                ],
                "nsr_iou_15": [
                    m_data[h]["nsr_corridor"]["ice_edge_iou_15"] if m_data.get(h) else None for h in HORIZON_LABELS
                ],
                "nsr_brier_15": [
                    m_data[h]["nsr_corridor"]["brier_15"] if m_data.get(h) else None for h in HORIZON_LABELS
                ],
                "ocean_rmse": [m_data[h]["arctic_ocean"]["rmse"] if m_data.get(h) else None for h in HORIZON_LABELS],
            }
    return curves


def evaluate_sst_ablation(
    store: ArcticDataStore,
    models_dict: Dict[str, nn.Module],
    issue_samples_2026: List[Dict[str, Any]],
    real_preds_2026: Dict[str, Dict[str, np.ndarray]],
    real_ens_2026: Dict[str, np.ndarray],
    calib: Dict[str, Any],
    batch_size: int,
    eval_2026_all: Dict[str, Any],
    eval_pilot_2026: Dict[str, Any],
) -> Dict[str, Any]:
    """
    Evaluate trained models + ensemble on 2026 with NOAA SST clamped to the
    constant training-period ocean mean (zero spatial/temporal thermal signal)
    vs real NOAA SST to quantify exact value of Ocean-Cryosphere coupling!
    """
    const_sst = store.train_ocean_mean_sst_c
    print(
        f"\n[Ablation] Running SST Feature-Ablation on 2026 "
        f"(clamping SST -> train ocean mean {const_sst:.2f}C, deterministic pass) ..."
    )

    abl_preds: Dict[str, Dict[str, np.ndarray]] = {}
    for idx, m in enumerate(DL_MODELS):
        abl_preds[m] = predict_mc_dropout(
            models_dict[m], m, store, issue_samples_2026,
            batch_size=batch_size,
            mc_passes=1,  # deterministic comparison avoids MC noise dominating ablation delta
            seed=9000 + idx,
            sst_override_value=const_sst,
        )
    abl_ens = combine_ensemble_arrays(abl_preds, calib["weights_by_horizon"])

    # Also evaluate real-SST deterministic pass so the ablation delta is 100% pure SST effect
    real_det_preds: Dict[str, Dict[str, np.ndarray]] = {}
    for idx, m in enumerate(DL_MODELS):
        real_det_preds[m] = predict_mc_dropout(
            models_dict[m], m, store, issue_samples_2026,
            batch_size=batch_size,
            mc_passes=1,
            seed=9000 + idx,
            sst_override_value=None,
        )
    real_det_ens = combine_ensemble_arrays(real_det_preds, calib["weights_by_horizon"])

    ocean_flat = store.ocean_mask.reshape(-1)
    nsr_flat = store.nsr_mask.reshape(-1)
    issue_pos = {s["issue_date"]: i for i, s in enumerate(issue_samples_2026)}

    def _compare_window(split_label: str, start_d: dt.date, end_d: dt.date) -> Dict[str, Any]:
        out_split: Dict[str, Any] = {"by_horizon": {}, "by_model_14d_nsr_rmse_gain": {}}
        for h_idx, (h_days, h_label) in enumerate(zip(HORIZONS, HORIZON_LABELS)):
            pairs = []
            for t_idx, t_date in enumerate(store.dates):
                if t_date < start_d or t_date > end_d:
                    continue
                iss_date = t_date - dt.timedelta(days=h_days)
                if iss_date in issue_pos:
                    pairs.append((issue_pos[iss_date], t_idx))
            if not pairs:
                out_split["by_horizon"][h_label] = None
                continue

            sp_arr = np.array([p[0] for p in pairs], dtype=np.int64)
            tgt_arr = np.array([p[1] for p in pairs], dtype=np.int64)
            actual = store.icec[tgt_arr].reshape(len(pairs), -1).astype(np.float32)

            tau_e = calib["tau_by_model"]["ensemble"][h_idx]

            def _eval_ens(ens_dict: Dict[str, np.ndarray]) -> Dict[str, float]:
                mu = ens_dict["mean"][sp_arr, h_idx].reshape(len(pairs), -1).astype(np.float32)
                std = np.clip(
                    np.sqrt(np.clip(ens_dict["var_tot"][sp_arr, h_idx].reshape(len(pairs), -1).astype(np.float32), 1e-6, 1.0)) * tau_e,
                    0.005, 1.0,
                )
                p15 = gaussian_exceedance_prob(torch.from_numpy(mu), torch.from_numpy(std), 0.15).numpy()
                p40 = gaussian_exceedance_prob(torch.from_numpy(mu), torch.from_numpy(std), 0.40).numpy()
                m_oc = _compute_region_metrics(mu[:, ocean_flat], actual[:, ocean_flat], p15[:, ocean_flat], p40[:, ocean_flat])
                m_nsr = _compute_region_metrics(mu[:, nsr_flat], actual[:, nsr_flat], p15[:, nsr_flat], p40[:, nsr_flat])
                return {
                    "ocean_rmse": m_oc["rmse"],
                    "ocean_mae": m_oc["mae"],
                    "nsr_rmse": m_nsr["rmse"],
                    "nsr_mae": m_nsr["mae"],
                    "nsr_iou_15": m_nsr["ice_edge_iou_15"],
                    "nsr_brier_15": m_nsr["brier_15"],
                }

            r_m = _eval_ens(real_det_ens)
            a_m = _eval_ens(abl_ens)
            nsr_delta = a_m["nsr_rmse"] - r_m["nsr_rmse"]  # > 0 means real SST reduces error!
            oc_delta = a_m["ocean_rmse"] - r_m["ocean_rmse"]
            out_split["by_horizon"][h_label] = {
                "real_sst": r_m,
                "ablated_sst": a_m,
                "sst_gain": {
                    "nsr_rmse_reduction": nsr_delta,
                    "nsr_rmse_rel_pct": 100.0 * nsr_delta / max(a_m["nsr_rmse"], 1e-6),
                    "ocean_rmse_reduction": oc_delta,
                    "ocean_rmse_rel_pct": 100.0 * oc_delta / max(a_m["ocean_rmse"], 1e-6),
                    "nsr_iou_15_gain": r_m["nsr_iou_15"] - a_m["nsr_iou_15"],
                    "nsr_brier_15_reduction": a_m["nsr_brier_15"] - r_m["nsr_brier_15"],
                },
            }

            if h_label == "14d":
                for m_name in (*DL_MODELS, "ensemble"):
                    if m_name == "ensemble":
                        rm = real_det_ens["mean"][sp_arr, h_idx].reshape(len(pairs), -1)[:, nsr_flat].astype(np.float32)
                        am = abl_ens["mean"][sp_arr, h_idx].reshape(len(pairs), -1)[:, nsr_flat].astype(np.float32)
                    else:
                        rm = real_det_preds[m_name]["mean"][sp_arr, h_idx].reshape(len(pairs), -1)[:, nsr_flat].astype(np.float32)
                        am = abl_preds[m_name]["mean"][sp_arr, h_idx].reshape(len(pairs), -1)[:, nsr_flat].astype(np.float32)
                    y_nsr = actual[:, nsr_flat]
                    r_rmse = float(np.sqrt(np.mean((rm - y_nsr) ** 2)))
                    a_rmse = float(np.sqrt(np.mean((am - y_nsr) ** 2)))
                    out_split["by_model_14d_nsr_rmse_gain"][m_name] = {
                        "real_sst_nsr_rmse": r_rmse,
                        "ablated_sst_nsr_rmse": a_rmse,
                        "rmse_reduction": a_rmse - r_rmse,
                        "rel_pct": 100.0 * (a_rmse - r_rmse) / max(a_rmse, 1e-6),
                    }

        g14 = out_split["by_horizon"].get("14d")
        if g14:
            print(
                f"  [Ablation] {split_label:18s} 14d Ensemble NSR RMSE: "
                f"real_sst={g14['real_sst']['nsr_rmse']:.4f} vs ablated={g14['ablated_sst']['nsr_rmse']:.4f} "
                f"(SST gain={g14['sst_gain']['nsr_rmse_reduction']:+.4f}, "
                f"{g14['sst_gain']['nsr_rmse_rel_pct']:+.2f}%)"
            )
        return out_split

    return {
        "method": "Clamp all SST inputs to constant training-period (<=2022) ocean mean SST (zero spatial/temporal thermal signal); deterministic paired forward pass.",
        "clamped_sst_celsius": const_sst,
        "test_2026_all": _compare_window("test_2026_all", dt.date(2026, 1, 1), dt.date(2026, 12, 31)),
        "pilot_2026_aug_oct": _compare_window("pilot_2026_aug_oct", PILOT_START, PILOT_END),
    }


# ---------------------------------------------------------------------------
# Export 2026 Forecast Archive (Issue-Aligned + Pilot Target-Aligned)
# ---------------------------------------------------------------------------

def save_predictions_2026(
    out_path: Path,
    store: ArcticDataStore,
    issue_samples_2026: List[Dict[str, Any]],
    preds_2026: Dict[str, Dict[str, np.ndarray]],
    p_ens_2026: Dict[str, np.ndarray],
    calib: Dict[str, Any],
) -> Dict[str, Any]:
    """Save compact compressed ``predictions_2026.npz`` with issue-aligned & pilot target-aligned forecasts."""
    keep_idx = [i for i, s in enumerate(issue_samples_2026) if s["issue_date"].year == 2026]
    issue_dates_2026 = np.array(
        [issue_samples_2026[i]["issue_date"].isoformat() for i in keep_idx], dtype="U10"
    )
    m_count = len(keep_idx)

    ocean_f = store.ocean_mask.astype(np.float32)[None, :, :]
    pred_mean = np.zeros((m_count, len(HORIZONS), GRID_H, GRID_W), dtype=np.float16)
    pred_std = np.zeros((m_count, len(HORIZONS), GRID_H, GRID_W), dtype=np.float16)
    prob_15 = np.zeros((m_count, len(HORIZONS), GRID_H, GRID_W), dtype=np.float16)
    prob_40 = np.zeros((m_count, len(HORIZONS), GRID_H, GRID_W), dtype=np.float16)

    for h_idx in range(len(HORIZONS)):
        tau = calib["tau_by_model"]["ensemble"][h_idx]
        mu = p_ens_2026["mean"][keep_idx, h_idx].astype(np.float32) * ocean_f
        raw_var = p_ens_2026["var_tot"][keep_idx, h_idx].astype(np.float32)
        std = np.clip(np.sqrt(np.clip(raw_var, 1e-6, 1.0)) * tau, 0.005, 1.0) * ocean_f

        mu_t = torch.from_numpy(mu)
        std_t = torch.from_numpy(std)
        pred_mean[:, h_idx] = np.clip(mu, 0.0, 1.0).astype(np.float16)
        pred_std[:, h_idx] = std.astype(np.float16)
        prob_15[:, h_idx] = (gaussian_exceedance_prob(mu_t, std_t, 0.15).numpy() * ocean_f).astype(np.float16)
        prob_40[:, h_idx] = (gaussian_exceedance_prob(mu_t, std_t, 0.40).numpy() * ocean_f).astype(np.float16)

    act_indices = [i for i, d in enumerate(store.dates) if d.year == 2026]
    actual_dates = np.array([store.dates[i].isoformat() for i in act_indices], dtype="U10")
    actual_icec = store.icec[act_indices].astype(np.float16)

    issue_str_to_m = {str(s): idx for idx, s in enumerate(issue_dates_2026)}
    target_to_issue_idx = np.full((len(act_indices), len(HORIZONS)), -1, dtype=np.int32)
    for n_i, store_i in enumerate(act_indices):
        td = store.dates[store_i]
        for h_idx, h_days in enumerate(HORIZONS):
            iss_str = (td - dt.timedelta(days=h_days)).isoformat()
            if iss_str in issue_str_to_m:
                target_to_issue_idx[n_i, h_idx] = issue_str_to_m[iss_str]

    all_issue_map = {s["issue_date"]: i for i, s in enumerate(issue_samples_2026)}
    pilot_store_indices = [i for i, d in enumerate(store.dates) if (PILOT_START <= d <= PILOT_END)]
    p_count = len(pilot_store_indices)
    pilot_target_dates = np.array([store.dates[i].isoformat() for i in pilot_store_indices], dtype="U10")
    pilot_actual_icec = store.icec[pilot_store_indices].astype(np.float16)

    pilot_pred_mean = np.zeros((p_count, len(HORIZONS), GRID_H, GRID_W), dtype=np.float16)
    pilot_pred_std = np.zeros((p_count, len(HORIZONS), GRID_H, GRID_W), dtype=np.float16)
    pilot_prob_15 = np.zeros((p_count, len(HORIZONS), GRID_H, GRID_W), dtype=np.float16)
    pilot_prob_40 = np.zeros((p_count, len(HORIZONS), GRID_H, GRID_W), dtype=np.float16)
    pilot_resunet_mean = np.zeros((p_count, len(HORIZONS), GRID_H, GRID_W), dtype=np.float16)
    pilot_convgru_mean = np.zeros((p_count, len(HORIZONS), GRID_H, GRID_W), dtype=np.float16)
    pilot_convnext_mean = np.zeros((p_count, len(HORIZONS), GRID_H, GRID_W), dtype=np.float16)
    pilot_valid_mask = np.zeros((p_count, len(HORIZONS)), dtype=bool)

    ocean_2d = store.ocean_mask.astype(np.float32)
    for p_i, store_i in enumerate(pilot_store_indices):
        td = store.dates[store_i]
        for h_idx, h_days in enumerate(HORIZONS):
            iss_d = td - dt.timedelta(days=h_days)
            if iss_d not in all_issue_map:
                continue
            sp = all_issue_map[iss_d]
            tau = calib["tau_by_model"]["ensemble"][h_idx]
            mu = p_ens_2026["mean"][sp, h_idx].astype(np.float32) * ocean_2d
            raw_v = p_ens_2026["var_tot"][sp, h_idx].astype(np.float32)
            std = np.clip(np.sqrt(np.clip(raw_v, 1e-6, 1.0)) * tau, 0.005, 1.0) * ocean_2d

            mu_t = torch.from_numpy(mu)
            std_t = torch.from_numpy(std)
            pilot_pred_mean[p_i, h_idx] = np.clip(mu, 0.0, 1.0).astype(np.float16)
            pilot_pred_std[p_i, h_idx] = std.astype(np.float16)
            pilot_prob_15[p_i, h_idx] = (
                gaussian_exceedance_prob(mu_t, std_t, 0.15).numpy() * ocean_2d
            ).astype(np.float16)
            pilot_prob_40[p_i, h_idx] = (
                gaussian_exceedance_prob(mu_t, std_t, 0.40).numpy() * ocean_2d
            ).astype(np.float16)
            pilot_resunet_mean[p_i, h_idx] = (
                preds_2026["resunet_se"]["mean"][sp, h_idx].astype(np.float32) * ocean_2d
            ).astype(np.float16)
            pilot_convgru_mean[p_i, h_idx] = (
                preds_2026["convgru_unet"]["mean"][sp, h_idx].astype(np.float32) * ocean_2d
            ).astype(np.float16)
            pilot_convnext_mean[p_i, h_idx] = (
                preds_2026["dual_convnext_unet"]["mean"][sp, h_idx].astype(np.float32) * ocean_2d
            ).astype(np.float16)
            pilot_valid_mask[p_i, h_idx] = True

    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out_path,
        issue_dates=issue_dates_2026,
        horizons=np.array(HORIZONS, dtype=np.int32),
        pred_mean=pred_mean,
        pred_std=pred_std,
        prob_15=prob_15,
        prob_40=prob_40,
        actual_dates=actual_dates,
        actual_icec=actual_icec,
        target_to_issue_idx=target_to_issue_idx,
        pilot_target_dates=pilot_target_dates,
        pilot_valid_mask=pilot_valid_mask,
        pilot_pred_mean=pilot_pred_mean,
        pilot_pred_std=pilot_pred_std,
        pilot_prob_15=pilot_prob_15,
        pilot_prob_40=pilot_prob_40,
        pilot_actual_icec=pilot_actual_icec,
        pilot_resunet_mean=pilot_resunet_mean,
        pilot_convgru_mean=pilot_convgru_mean,
        pilot_convnext_mean=pilot_convnext_mean,
        lat_ml=store.lat_ml,
        lon_ml=store.lon_ml,
        ocean_mask_ml=store.ocean_mask,
        nsr_corridor_mask=store.nsr_mask,
        chokepoint_names=np.array(store.chokepoint_names, dtype="U32"),
        chokepoint_masks=store.chokepoint_masks,
    )
    size_mb = out_path.stat().st_size / (1024 ** 2)
    print(
        f"[Export] Saved {out_path} ({size_mb:.1f} MB) | "
        f"issue_dates={m_count} ({issue_dates_2026[0] if m_count else 'none'}.."
        f"{issue_dates_2026[-1] if m_count else 'none'}) | "
        f"actual_dates={len(actual_dates)} | pilot_dates={p_count}"
    )
    return {
        "pilot_target_dates": pilot_target_dates,
        "pilot_valid_mask": pilot_valid_mask,
        "pilot_pred_mean": pilot_pred_mean,
        "pilot_pred_std": pilot_pred_std,
        "pilot_prob_15": pilot_prob_15,
        "pilot_prob_40": pilot_prob_40,
        "pilot_actual_icec": pilot_actual_icec,
        "size_mb": size_mb,
    }


# ---------------------------------------------------------------------------
# Diagnostic Figures
# ---------------------------------------------------------------------------

def plot_training_curves(
    fig_path: Path,
    summaries: Dict[str, Dict[str, Any]],
    eval_splits: Dict[str, Any],
) -> None:
    """Save 2x2 training convergence & 6-model multi-horizon benchmark figure."""
    fig, axes = plt.subplots(2, 2, figsize=(15, 9.8), dpi=140)
    fig.patch.set_facecolor("#0f172a")
    for ax in axes.flat:
        ax.set_facecolor("#1e293b")
        ax.tick_params(colors="#e2e8f0", labelsize=9)
        ax.xaxis.label.set_color("#e2e8f0")
        ax.yaxis.label.set_color("#e2e8f0")
        ax.title.set_color("#f8fafc")
        for sp in ax.spines.values():
            sp.set_color("#334155")
        ax.grid(True, alpha=0.2, color="#94a3b8")

    dl_style = [
        ("resunet_se", "ResUNetSE", "#38bdf8"),
        ("convgru_unet", "ConvGRUUNet", "#fb923c"),
        ("dual_convnext_unet", "DualStreamConvNeXt", "#f472b6"),
    ]

    ax = axes[0, 0]
    for m_key, m_lbl, color in dl_style:
        h = summaries.get(m_key, {}).get("history", {})
        if h.get("train_loss"):
            ep = np.arange(1, len(h["train_loss"]) + 1)
            ax.plot(ep, h["train_loss"], "--", color=color, alpha=0.6, label=f"{m_lbl} Train")
            ax.plot(ep, h["val_loss"], "-", color=color, lw=2.1, label=f"{m_lbl} Val")
            ax.axvline(summaries[m_key]["best_epoch"], color=color, ls=":", alpha=0.55)
    ax.set_title("Composite Physics + Sobel Edge Loss (Train vs Val)")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Loss")
    ax.legend(fontsize=7.5, ncol=2, facecolor="#0f172a", edgecolor="#334155", labelcolor="#f8fafc")

    ax = axes[0, 1]
    for m_key, m_lbl, color in dl_style:
        h = summaries.get(m_key, {}).get("history", {})
        if h.get("val_nsr_rmse_14d"):
            ep = np.arange(1, len(h["val_nsr_rmse_14d"]) + 1)
            ax.plot(ep, h["val_nsr_rmse_7d"], "--", color=color, alpha=0.75, label=f"{m_lbl} 7d")
            ax.plot(ep, h["val_nsr_rmse_14d"], "-", color=color, lw=2.1, label=f"{m_lbl} 14d")
    ax.set_title("Validation NSR Corridor RMSE (2023-2024)")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("SIC RMSE")
    ax.legend(fontsize=7.5, ncol=2, facecolor="#0f172a", edgecolor="#334155", labelcolor="#f8fafc")

    model_palette = [
        ("persistence", "Persistence", "#94a3b8"),
        ("climatology", "Climatology", "#a78bfa"),
        ("resunet_se", "ResUNetSE", "#38bdf8"),
        ("convgru_unet", "ConvGRUUNet", "#fb923c"),
        ("dual_convnext_unet", "DualConvNeXt", "#f472b6"),
        ("ensemble", "Ensemble", "#34d399"),
    ]
    for ax, split_key, title in [
        (axes[1, 0], "test_2025", "Test 2025 — 6-Model NSR Corridor RMSE"),
        (axes[1, 1], "pilot_2026_aug_oct", "Pilot 2026 (Aug 22 - Oct 11) — 6-Model NSR RMSE"),
    ]:
        sp = eval_splits.get(split_key, {}).get("by_model", {})
        x = np.arange(len(HORIZON_LABELS))
        width = 0.13
        for mi, (m_key, m_lbl, color) in enumerate(model_palette):
            vals = [
                sp.get(m_key, {}).get(h_lbl)["nsr_corridor"]["rmse"]
                if sp.get(m_key, {}).get(h_lbl)
                else 0.0
                for h_lbl in HORIZON_LABELS
            ]
            ax.bar(x + (mi - 2.5) * width, vals, width=width, color=color, label=m_lbl, alpha=0.92)
        ax.set_xticks(x)
        ax.set_xticklabels(HORIZON_LABELS)
        ax.set_title(title)
        ax.set_xlabel("Forecast Horizon")
        ax.set_ylabel("SIC RMSE")
        ax.legend(fontsize=7.5, ncol=3, facecolor="#0f172a", edgecolor="#334155", labelcolor="#f8fafc")

    fig.suptitle(
        "ArcticNav-Busan — 3-Architecture RTX 5060 Spatiotemporal Sea-Ice Forecasting Diagnostics",
        color="#f8fafc", fontsize=13, fontweight="bold", y=0.98,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.95])
    fig_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(fig_path, facecolor=fig.get_facecolor())
    plt.close(fig)
    print(f"[Figure] Saved {fig_path}")


def plot_pilot_forecast_comparison(
    fig_path: Path,
    store: ArcticDataStore,
    pilot_pack: Dict[str, Any],
) -> None:
    """Save 2x3 spatial map comparing Ground Truth, Ensemble 14d Forecast, Error, Std, and Closure Risk."""
    dates = pilot_pack["pilot_target_dates"]
    valid = pilot_pack["pilot_valid_mask"][:, 3]
    valid_indices = np.where(valid)[0]
    if len(valid_indices) == 0:
        print("[Figure] Skipping pilot comparison plot (no valid 14d pilot dates).")
        return

    chosen = int(valid_indices[len(valid_indices) // 2])
    for idx in valid_indices:
        if str(dates[idx]) == "2026-09-15":
            chosen = int(idx)
            break

    d_str = str(dates[chosen])
    actual = pilot_pack["pilot_actual_icec"][chosen].astype(np.float32)
    pred = pilot_pack["pilot_pred_mean"][chosen, 3].astype(np.float32)
    std = pilot_pack["pilot_pred_std"][chosen, 3].astype(np.float32)
    p15 = pilot_pack["pilot_prob_15"][chosen, 3].astype(np.float32)
    p40 = pilot_pack["pilot_prob_40"][chosen, 3].astype(np.float32)
    err = pred - actual

    land = ~store.ocean_mask
    extent = [float(store.lon_ml[0]), float(store.lon_ml[-1]), float(store.lat_ml[0]), float(store.lat_ml[-1])]

    def _mask_land(arr: np.ndarray) -> np.ma.MaskedArray:
        return np.ma.masked_where(land, arr)

    fig, axes = plt.subplots(2, 3, figsize=(18, 7.6), dpi=140)
    fig.patch.set_facecolor("#0f172a")

    panels = [
        (axes[0, 0], _mask_land(actual), "Observed OISST SIC", "Blues_r", 0.0, 1.0),
        (axes[0, 1], _mask_land(pred), "3-Model Ensemble 14-Day Forecast", "Blues_r", 0.0, 1.0),
        (axes[0, 2], _mask_land(err), "Forecast Error (Pred - Obs)", "RdBu_r", -0.4, 0.4),
        (axes[1, 0], _mask_land(std), "Calibrated Predictive Uncertainty (Std)", "magma", 0.0, 0.25),
        (axes[1, 1], _mask_land(p15), "Closure Risk P(SIC >= 0.15)", "YlOrRd", 0.0, 1.0),
        (axes[1, 2], _mask_land(p40), "Heavy-Ice Hazard P(SIC >= 0.40)", "inferno", 0.0, 1.0),
    ]

    for ax, data, title, cmap_name, vmin, vmax in panels:
        cmap = plt.get_cmap(cmap_name).copy()
        cmap.set_bad("#1e293b")
        im = ax.imshow(data, origin="lower", extent=extent, aspect="auto", cmap=cmap, vmin=vmin, vmax=vmax)
        ax.contour(
            store.lon_ml, store.lat_ml, store.nsr_mask.astype(np.float32),
            levels=[0.5], colors="#22d3ee", linewidths=0.7, linestyles="--", alpha=0.65,
        )
        ax.set_title(title, color="#f8fafc", fontsize=10, fontweight="bold")
        ax.set_xlabel("Longitude (°E)", color="#cbd5e1", fontsize=8)
        ax.set_ylabel("Latitude (°N)", color="#cbd5e1", fontsize=8)
        ax.tick_params(colors="#cbd5e1", labelsize=8)
        cb = plt.colorbar(im, ax=ax, fraction=0.038, pad=0.02)
        cb.ax.tick_params(colors="#cbd5e1", labelsize=8)

    nsr_rmse = float(np.sqrt(np.mean((err[store.nsr_mask]) ** 2)))
    oc_mae = float(np.mean(np.abs(err[store.ocean_mask])))
    fig.suptitle(
        f"ArcticNav-Busan — Pilot 2026 14-Day Forecast Snapshot (Target: {d_str} | "
        f"NSR RMSE={nsr_rmse:.4f}, Ocean MAE={oc_mae:.4f})",
        color="#f8fafc", fontsize=12.5, fontweight="bold", y=0.98,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.95])
    fig_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(fig_path, facecolor=fig.get_facecolor())
    plt.close(fig)
    print(f"[Figure] Saved {fig_path}")


# ---------------------------------------------------------------------------
# GPU Smoke Test & Benchmark (--smoke-test)
# ---------------------------------------------------------------------------

def run_smoke_test(batch_size: int = 16, warmup_steps: int = 3, bench_steps: int = 10) -> None:
    """
    Synthetic (96, 736) RTX 5060 GPU benchmark for ALL 3 architectures:
      - ResUNetSE, ConvGRUUNet, DualStreamConvNeXtUNet
      - Exact parameter counts, peak VRAM (< 6.5 GB), bf16 AMP forward+backward
        stability, Sobel Ice-Edge loss, MC-Dropout variance, and SST ablation path.
    """
    assert torch.cuda.is_available(), "CUDA GPU is required for GPU smoke test!"
    dev = torch.device("cuda:0")
    torch.backends.cudnn.benchmark = True
    torch.set_float32_matmul_precision("high")

    props = torch.cuda.get_device_properties(dev)
    print("=" * 88)
    print(
        f"[SmokeTest] GPU: {props.name} | Total VRAM: {props.total_memory / (1024**3):.2f} GB | "
        f"PyTorch: {torch.__version__} | bf16: {torch.cuda.is_bf16_supported()} | bs={batch_size}"
    )
    print("=" * 88)

    ocean_mask = (torch.rand(1, 1, GRID_H, GRID_W, device=dev) > 0.35).float()
    dist_to_coast = torch.rand(1, 1, GRID_H, GRID_W, device=dev) * ocean_mask
    lat_norm = torch.linspace(0, 1, GRID_H, device=dev).view(1, 1, GRID_H, 1).expand(1, 1, GRID_H, GRID_W)
    nsr_mask = ocean_mask.clone()
    nsr_mask[:, :, :30, :] = 0.0
    chokepoint_union = ocean_mask.clone()
    chokepoint_union[:, :, :, ::2] = 0.0
    clim_table = torch.rand(366, GRID_H, GRID_W, device=dev, dtype=torch.float16) * 0.8

    criterion = ArcticSeaIceLoss(
        ocean_mask=ocean_mask,
        nsr_mask=nsr_mask,
        chokepoint_union_mask=chokepoint_union,
    ).to(dev)

    configs = [
        ("resunet_se", {"base_ch": 32, "dropout": 0.15}),
        ("convgru_unet", {"base_ch": 32, "dropout": 0.15}),
        ("dual_convnext_unet", {"base_ch": 32, "dropout": 0.15}),
    ]

    est_train_samples = 8000
    all_ok = True

    for model_name, kwargs in configs:
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(dev)

        model = build_model(model_name, **kwargs).to(dev, memory_format=torch.channels_last)
        pinfo = count_parameters(model)
        opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4, fused=True)

        icec_hist = torch.rand(batch_size, 7, GRID_H, GRID_W, device=dev, dtype=torch.float16)
        sst_hist_4 = torch.rand(batch_size, 4, GRID_H, GRID_W, device=dev, dtype=torch.float16) * 12.0 - 1.8
        sst_seq_7 = torch.rand(batch_size, 7, GRID_H, GRID_W, device=dev, dtype=torch.float16) * 12.0 - 1.8
        doy_t = torch.randint(0, 366, (batch_size,), device=dev)
        doy_seq = torch.randint(0, 366, (batch_size, 7), device=dev)
        doy_targets = torch.randint(0, 366, (batch_size, 4), device=dev)
        target = torch.rand(batch_size, 4, GRID_H, GRID_W, device=dev, dtype=torch.float32) * ocean_mask
        sample_w = torch.ones(batch_size, device=dev)

        def _forward_batch(bs_slice: int, sst_override: Optional[float] = None, noise: float = 0.0):
            if model_name in ("resunet_se", "dual_convnext_unet"):
                x, base_icec = build_resunet_features_gpu(
                    icec_hist[:bs_slice], sst_hist_4[:bs_slice], doy_t[:bs_slice], doy_targets[:bs_slice],
                    clim_table, ocean_mask, dist_to_coast, lat_norm,
                    add_input_noise=noise, sst_override_value=sst_override,
                )
                return model(x, base_icec=base_icec, ocean_mask=ocean_mask), base_icec
            x_seq, x_ctx, base_icec = build_convgru_features_gpu(
                icec_hist[:bs_slice], sst_seq_7[:bs_slice], doy_seq[:bs_slice], doy_targets[:bs_slice],
                clim_table, ocean_mask, dist_to_coast, lat_norm,
                add_input_noise=noise, sst_override_value=sst_override,
            )
            return model(x_seq, x_ctx, base_icec=base_icec, ocean_mask=ocean_mask), base_icec

        def _one_step() -> Tuple[float, Dict[str, float]]:
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
                out, base_icec = _forward_batch(batch_size, noise=0.004)
            loss, comps = criterion(out, target, base_icec, sample_weights=sample_w)
            assert torch.isfinite(loss), f"Non-finite loss in {model_name}!"
            assert torch.isfinite(out["pred_mean"]).all(), f"Non-finite pred_mean in {model_name}!"
            assert torch.isfinite(out["log_var"]).all(), f"Non-finite log_var in {model_name}!"
            loss.backward()
            grad_norm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0).item())
            assert math.isfinite(grad_norm), f"Non-finite grad_norm in {model_name}!"
            opt.step()
            return grad_norm, comps

        for _ in range(warmup_steps):
            _one_step()
        torch.cuda.synchronize(dev)

        t0 = time.perf_counter()
        last_gn, last_comps = 0.0, {}
        for _ in range(bench_steps):
            last_gn, last_comps = _one_step()
        torch.cuda.synchronize(dev)
        dt_sec = (time.perf_counter() - t0) / bench_steps
        peak_gb = torch.cuda.max_memory_allocated(dev) / (1024 ** 3)
        est_ep_sec = dt_sec * (est_train_samples / batch_size)

        # Verify MC Dropout variance + SST ablation forward sensitivity
        set_mc_dropout(model, enabled=True)
        with torch.no_grad():
            passes = []
            for _ in range(4):
                with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
                    o, _ = _forward_batch(2)
                passes.append(o["pred_mean"].float())
            epi_std = float(torch.stack(passes, dim=0).std(dim=0).mean().item())
            p15 = gaussian_exceedance_prob(o["pred_mean"].float(), o["pred_std"].float(), 0.15)
            assert torch.isfinite(p15).all() and (p15 >= 0).all() and (p15 <= 1).all()

        set_mc_dropout(model, enabled=False)
        with torch.no_grad():
            with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
                o_real, _ = _forward_batch(2, sst_override=None)
                o_abl, _ = _forward_batch(2, sst_override=1.5)
            sst_sens = float((o_real["pred_mean"] - o_abl["pred_mean"]).abs().mean().item())

        vram_ok = peak_gb < 6.5
        all_ok = all_ok and vram_ok and (epi_std > 0.0)
        print(
            f"[SmokeTest] {model_name:18s} | params={pinfo['total']:10,d} | "
            f"peak_VRAM={peak_gb:5.2f} GB ({'OK' if vram_ok else 'HIGH'}) | "
            f"step={dt_sec*1000:6.1f} ms | est_ep(8k)={est_ep_sec:5.1f} s | "
            f"loss={last_comps['total']:.4f} (l1={last_comps['l1']:.4f}, edge={last_comps['sobel_edge']:.4f}, bnll={last_comps['bnll']:.4f}) | "
            f"gn={last_gn:.3f} | mc_epi={epi_std:.5f} | sst_sens={sst_sens:.5f}"
        )

        del model, opt
        torch.cuda.empty_cache()

    print("=" * 88)
    if not all_ok:
        raise RuntimeError("Smoke test failed VRAM (<6.5 GB) or MC-dropout variance assertion!")
    print("[SmokeTest] ALL 3 ARCHITECTURES PASSED GPU VERIFICATION!")


# ---------------------------------------------------------------------------
# Main Full Pipeline
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="ArcticNav-Busan 3-Model GPU Spatiotemporal Sea-Ice Forecasting Pipeline"
    )
    p.add_argument("--smoke-test", action="store_true", help="Run synthetic GPU benchmark for all 3 models")
    p.add_argument("--data-path", type=Path, default=DEFAULT_DATA_PATH, help="Path to arctic_ml.npz")
    p.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR, help="Output directory")
    p.add_argument("--epochs", type=int, default=40, help="Max epochs per model (default: 40)")
    p.add_argument("--patience", type=int, default=8, help="Early stopping patience (default: 8)")
    p.add_argument("--batch-size", type=int, default=12, help="Training/eval batch size (default: 12)")
    p.add_argument("--lr", type=float, default=8e-4, help="Peak AdamW learning rate (default: 8e-4)")
    p.add_argument("--weight-decay", type=float, default=1e-3, help="AdamW weight decay (default: 1e-3)")
    p.add_argument("--dropout", type=float, default=0.22, help="Spatial Dropout2d rate for regularization & MC Dropout (default: 0.22)")
    p.add_argument("--scheduler", choices=["cosine", "plateau"], default="cosine", help="LR schedule (default: cosine)")
    p.add_argument(
        "--season-weight",
        type=float,
        default=1.5,
        help="Loss multiplier for navigation-season May-Nov samples (default: 1.5; 1.0 = uniform)",
    )
    p.add_argument("--mc-passes", type=int, default=6, help="MC Dropout passes at eval/inference (default: 6)")
    p.add_argument("--seed", type=int, default=42, help="Global random seed (default: 42)")
    p.add_argument("--resunet-base-ch", type=int, default=32, help="Base channels for ResUNetSE (default: 32)")
    p.add_argument("--convgru-base-ch", type=int, default=32, help="Base channels for ConvGRUUNet (default: 32)")
    p.add_argument("--convnext-base-ch", type=int, default=32, help="Base channels for DualStreamConvNeXtUNet (default: 32)")
    p.add_argument("--eval-only", action="store_true", help="Skip training and load best checkpoints")
    p.add_argument("--resume", action="store_true", help="Reuse completed model checkpoints if summary JSON exists")
    return p.parse_args()


def main() -> None:
    args = parse_args()

    if args.smoke_test:
        run_smoke_test(batch_size=args.batch_size)
        return

    seed_everything(args.seed)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = True
        torch.set_float32_matmul_precision("high")
        props = torch.cuda.get_device_properties(device)
        hw_info = {
            "device_name": props.name,
            "vram_gb": round(props.total_memory / (1024 ** 3), 2),
            "torch_version": torch.__version__,
            "cuda_version": torch.version.cuda,
            "amp_dtype": "bfloat16",
            "batch_size": args.batch_size,
        }
    else:
        hw_info = {
            "device_name": "CPU",
            "vram_gb": 0.0,
            "torch_version": torch.__version__,
            "cuda_version": None,
            "amp_dtype": "float32",
            "batch_size": args.batch_size,
        }

    store = ArcticDataStore(args.data_path, device=device)

    train_samples = store.build_joint_samples(end_target_year=2022, require_all_targets=True)
    val_samples = store.build_joint_samples(start_target_year=2023, end_target_year=2024, require_all_targets=True)
    issue_2025 = store.build_issue_samples_in_range(dt.date(2024, 12, 18), dt.date(2025, 12, 31))
    issue_2026 = store.build_issue_samples_in_range(dt.date(2025, 12, 18), store.dates[-1])

    print(
        f"[Splits] train={len(train_samples)} (<=2022) | val={len(val_samples)} (2023-2024) | "
        f"issue_2025={len(issue_2025)} | issue_2026={len(issue_2026)}"
    )
    assert len(train_samples) > 0 and len(val_samples) > 0, "Train/val split is empty!"

    ckpt_dir = args.output_dir / "checkpoints"
    fig_dir = args.output_dir / "figures"

    model_specs = [
        ("resunet_se", ckpt_dir / "best_resunet_se.pt", {"base_ch": args.resunet_base_ch, "dropout": args.dropout}, args.seed),
        ("convgru_unet", ckpt_dir / "best_convgru_unet.pt", {"base_ch": args.convgru_base_ch, "dropout": args.dropout}, args.seed + 100),
        ("dual_convnext_unet", ckpt_dir / "best_dual_convnext_unet.pt", {"base_ch": args.convnext_base_ch, "dropout": args.dropout}, args.seed + 200),
    ]

    models_dict: Dict[str, nn.Module] = {}
    summaries: Dict[str, Dict[str, Any]] = {}

    for m_name, ckpt_path, m_kwargs, m_seed in model_specs:
        summ_path = ckpt_path.parent / f"train_summary_{m_name}.json"
        if args.eval_only or (args.resume and ckpt_path.exists() and summ_path.exists()):
            ck = torch.load(ckpt_path, map_location=device, weights_only=True)
            m = build_model(m_name, **ck["model_kwargs"]).to(device)
            if device.type == "cuda":
                m = m.to(memory_format=torch.channels_last)
            m.load_state_dict(ck["model_state_dict"])
            m.eval()
            models_dict[m_name] = m
            if summ_path.exists():
                with open(summ_path, "r", encoding="utf-8") as sf:
                    summaries[m_name] = json.load(sf)
            else:
                summaries[m_name] = {
                    "params": count_parameters(m)["total"],
                    "best_epoch": ck.get("best_epoch", 0),
                    "best_val_loss": ck.get("best_val_loss", 0.0),
                    "history": {},
                }
            print(f"[Resume/Eval] Loaded {ckpt_path} (best_epoch={summaries[m_name].get('best_epoch')})")
        else:
            m, summ = train_single_model(
                model_name=m_name,
                store=store,
                train_samples=train_samples,
                val_samples=val_samples,
                checkpoint_path=ckpt_path,
                epochs=args.epochs,
                batch_size=args.batch_size,
                lr=args.lr,
                weight_decay=args.weight_decay,
                patience=args.patience,
                season_weight=args.season_weight,
                seed=m_seed,
                model_kwargs=m_kwargs,
                scheduler_type=args.scheduler,
            )
            models_dict[m_name] = m
            summaries[m_name] = summ
            if device.type == "cuda":
                torch.cuda.empty_cache()

    # 1. Validation MC-Dropout inference & 3-model convex ensemble + calibration
    print(f"\n[Inference] Running MC-Dropout (K={args.mc_passes}) on validation set ({len(val_samples)}) ...")
    val_preds = {
        m: predict_mc_dropout(models_dict[m], m, store, val_samples, args.batch_size, args.mc_passes, seed=2000 + i)
        for i, m in enumerate(DL_MODELS)
    }
    calib = fit_ensemble_weights_and_calibration(store, val_samples, val_preds)
    del val_preds

    # 2. Test 2025 evaluation
    print(f"\n[Inference] Running MC-Dropout (K={args.mc_passes}) on test_2025 ({len(issue_2025)} issue dates) ...")
    p25 = {
        m: predict_mc_dropout(models_dict[m], m, store, issue_2025, args.batch_size, args.mc_passes, seed=3000 + i)
        for i, m in enumerate(DL_MODELS)
    }
    p25_ens = combine_ensemble_arrays(p25, calib["weights_by_horizon"])
    eval_2025 = evaluate_split(
        "test_2025", store, issue_2025, p25, p25_ens, calib,
        target_start=dt.date(2025, 1, 1), target_end=dt.date(2025, 12, 31),
    )
    del p25, p25_ens

    # 3. Test 2026 & Pilot Aug-Oct 2026 evaluation
    print(f"\n[Inference] Running MC-Dropout (K={args.mc_passes}) on 2026 ({len(issue_2026)} issue dates) ...")
    p26 = {
        m: predict_mc_dropout(models_dict[m], m, store, issue_2026, args.batch_size, args.mc_passes, seed=4000 + i)
        for i, m in enumerate(DL_MODELS)
    }
    p26_ens = combine_ensemble_arrays(p26, calib["weights_by_horizon"])

    eval_2026_all = evaluate_split(
        "test_2026_all", store, issue_2026, p26, p26_ens, calib,
        target_start=dt.date(2026, 1, 1), target_end=dt.date(2026, 12, 31),
    )
    eval_pilot_2026 = evaluate_split(
        "pilot_2026_aug_oct", store, issue_2026, p26, p26_ens, calib,
        target_start=PILOT_START, target_end=PILOT_END,
    )

    # 4. SST Feature-Ablation Check on 2026 & Pilot 2026
    sst_ablation = evaluate_sst_ablation(
        store, models_dict, issue_2026, p26, p26_ens, calib,
        args.batch_size, eval_2026_all, eval_pilot_2026,
    )

    # 5. Export predictions_2026.npz
    pred_2026_path = args.output_dir / "predictions_2026.npz"
    pilot_pack = save_predictions_2026(pred_2026_path, store, issue_2026, p26, p26_ens, calib)

    # 6. Build & Save eval_metrics.json
    eval_splits = {
        "test_2025": eval_2025,
        "test_2026_all": eval_2026_all,
        "pilot_2026_aug_oct": eval_pilot_2026,
    }
    horizon_degradation = build_horizon_degradation_curves(eval_splits)

    eval_payload = {
        "hardware": hw_info,
        "training_summary": {
            **summaries,
            "ensemble": {
                **calib,
                "mc_passes": args.mc_passes,
                "season_weight": args.season_weight,
            },
            "split_counts": {
                "train": len(train_samples),
                "val": len(val_samples),
                "test_2025": eval_2025["n_samples_by_horizon"],
                "test_2026_all": eval_2026_all["n_samples_by_horizon"],
                "pilot_2026_aug_oct": eval_pilot_2026["n_samples_by_horizon"],
            },
            "predictions_2026_mb": round(pilot_pack["size_mb"], 2),
        },
        "horizons": list(HORIZON_LABELS),
        "models": list(ALL_MODELS),
        "chokepoint_names": store.chokepoint_names,
        "ensemble_weights": calib["ensemble_weights"],
        "horizon_degradation": horizon_degradation,
        "sst_ablation": sst_ablation,
        "splits": eval_splits,
    }

    metrics_path = args.output_dir / "eval_metrics.json"
    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    with open(metrics_path, "w", encoding="utf-8") as f:
        json.dump(sanitize_json(eval_payload), f, indent=2)
    print(f"[Export] Saved {metrics_path}")

    # 7. Save Diagnostic Figures
    plot_training_curves(fig_dir / "training_curves.png", summaries, eval_splits)
    plot_pilot_forecast_comparison(fig_dir / "pilot_2026_forecast_comparison.png", store, pilot_pack)

    print("\n[Done] Full ArcticNav-Busan 3-Architecture GPU pipeline complete.")


if __name__ == "__main__":
    main()
