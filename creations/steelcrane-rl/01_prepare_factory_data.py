"""Step 1: Clean, validate, and preprocess real UCI #851 Daewoo Steel Factory data."""

import json
import numpy as np
import pandas as pd

from config import (
    DATA_RAW,
    DATA_PROC_DIR,
    KEPCO_TOU_KRW,
    PLANT_PEAK_CAP_KW,
)


def classify_tou(hour: int, is_weekend: bool) -> tuple[int, float]:
    """Return (tou_id, krw_per_kwh) according to KEPCO Industrial High-Voltage A-II."""
    if is_weekend or hour >= 23 or hour < 9:
        return 0, KEPCO_TOU_KRW["off_peak"]
    if (10 <= hour < 12) or (13 <= hour < 17):
        return 2, KEPCO_TOU_KRW["on_peak"]
    return 1, KEPCO_TOU_KRW["mid_peak"]


def main() -> None:
    DATA_PROC_DIR.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(DATA_RAW)
    assert len(df) == 35040, f"Expected 35040 rows, got {len(df)}"
    assert df.isna().sum().sum() == 0, "Unexpected missing values in raw dataset"

    # Parse timestamps (DD/MM/YYYY HH:MM)
    dt = pd.to_datetime(df["date"], format="%d/%m/%Y %H:%M")
    df["dt"] = dt
    df["month"] = dt.dt.month
    df["hour"] = dt.dt.hour
    df["is_weekend"] = (df["WeekStatus"] == "Weekend")

    # 15-minute energy (kWh) -> 15-minute average active power (kW)
    df["base_power_kw"] = df["Usage_kWh"] * 4.0
    df["reactive_kvar"] = (
        df["Lagging_Current_Reactive.Power_kVarh"]
        + df["Leading_Current_Reactive_Power_kVarh"]
    ) * 4.0
    df["power_factor"] = df["Lagging_Current_Power_Factor"].clip(1.0, 100.0) / 100.0

    # Empirical CO2 intensity (kg CO2 / kWh) computed directly from Daewoo Steel measurements
    total_kwh = float(df["Usage_kWh"].sum())
    total_tco2 = float(df["CO2(tCO2)"].sum())
    co2_kg_per_kwh = (total_tco2 * 1000.0) / total_kwh  # ~0.4208 kgCO2/kWh

    # KEPCO TOU tariff aligned to real factory timestamps
    tou_pairs = [classify_tou(int(h), bool(w)) for h, w in zip(df["hour"], df["is_weekend"])]
    df["tou_id"] = [p[0] for p in tou_pairs]
    df["tou_krw_kwh"] = [p[1] for p in tou_pairs]

    # Map the recorded Load_Type -> integer id (the simulator draws an assumed coil mass for each)
    load_map = {"Light_Load": 0, "Medium_Load": 1, "Maximum_Load": 2}
    df["load_id"] = df["Load_Type"].map(load_map).astype(np.int32)

    # Strict leak-free chronological split (Jan-Sep Train, Oct Val, Nov-Dec Test)
    train_mask = df["month"] <= 9
    val_mask = df["month"] == 10
    test_mask = df["month"] >= 11

    # Peak demand contract cap derived strictly from TRAINING months (Train P95 = 403.4 kW -> 500.0 kW cap)
    train_p90 = float(np.percentile(df.loc[train_mask, "base_power_kw"], 90))
    train_p95 = float(np.percentile(df.loc[train_mask, "base_power_kw"], 95))
    plant_peak_cap_kw = float(PLANT_PEAK_CAP_KW)

    def pack_split(sub: pd.DataFrame) -> dict[str, np.ndarray]:
        return {
            "base_power_kw": sub["base_power_kw"].to_numpy(dtype=np.float32),
            "tou_krw_kwh": sub["tou_krw_kwh"].to_numpy(dtype=np.float32),
            "tou_id": sub["tou_id"].to_numpy(dtype=np.int32),
            "load_id": sub["load_id"].to_numpy(dtype=np.int32),
            "power_factor": sub["power_factor"].to_numpy(dtype=np.float32),
            "hour": sub["hour"].to_numpy(dtype=np.int32),
            "month": sub["month"].to_numpy(dtype=np.int32),
            "is_weekend": sub["is_weekend"].to_numpy(dtype=np.int32),
            "usage_kwh": sub["Usage_kWh"].to_numpy(dtype=np.float32),
            "co2_tco2": sub["CO2(tCO2)"].to_numpy(dtype=np.float32),
        }

    tr = pack_split(df.loc[train_mask])
    va = pack_split(df.loc[val_mask])
    te = pack_split(df.loc[test_mask])

    np.savez_compressed(
        DATA_PROC_DIR / "factory_profiles.npz",
        plant_peak_cap_kw=np.array([plant_peak_cap_kw], dtype=np.float32),
        co2_kg_per_kwh=np.array([co2_kg_per_kwh], dtype=np.float32),
        **{f"train_{k}": v for k, v in tr.items()},
        **{f"val_{k}": v for k, v in va.items()},
        **{f"test_{k}": v for k, v in te.items()},
    )

    # Rich EDA statistics for dashboard & verification
    hourly = df.groupby(["is_weekend", "hour"]).agg(
        mean_kw=("base_power_kw", "mean"),
        p90_kw=("base_power_kw", lambda s: float(np.percentile(s, 90))),
        max_kw=("base_power_kw", "max"),
        mean_pf=("power_factor", "mean"),
        mean_tou=("tou_krw_kwh", "mean"),
    ).reset_index()

    monthly = df.groupby("month").agg(
        total_mwh=("Usage_kWh", lambda s: float(s.sum() / 1000.0)),
        mean_kw=("base_power_kw", "mean"),
        peak_kw=("base_power_kw", "max"),
        total_tco2=("CO2(tCO2)", "sum"),
        max_load_pct=("Load_Type", lambda s: float((s == "Maximum_Load").mean() * 100.0)),
    ).reset_index()

    load_stats = {}
    for lt in ["Light_Load", "Medium_Load", "Maximum_Load"]:
        sub = df[df["Load_Type"] == lt]
        load_stats[lt] = {
            "count": int(len(sub)),
            "pct": round(float(len(sub) / len(df) * 100.0), 2),
            "mean_kw": round(float(sub["base_power_kw"].mean()), 2),
            "p90_kw": round(float(np.percentile(sub["base_power_kw"], 90)), 2),
            "max_kw": round(float(sub["base_power_kw"].max()), 2),
            "mean_pf_pct": round(float(sub["power_factor"].mean() * 100.0), 2),
            "mean_tou_krw": round(float(sub["tou_krw_kwh"].mean()), 1),
        }

    # Find representative real timestamps from held-out Nov-Dec test set for canonical animation scenarios
    test_df = df.loc[test_mask].copy().reset_index(drop=True)
    # 1) Off-peak Light Load
    light_cands = test_df[(test_df["Load_Type"] == "Light_Load") & (test_df["tou_id"] == 0)]
    light_row = light_cands.iloc[len(light_cands) // 3]
    # 2) Mid-peak Medium Load
    med_cands = test_df[(test_df["Load_Type"] == "Medium_Load") & (test_df["tou_id"] == 1) & (test_df["base_power_kw"].between(150, 240))]
    med_row = med_cands.iloc[len(med_cands) // 2]
    # 3) On-peak Maximum Load (near peak cap!)
    peak_cands = test_df[(test_df["Load_Type"] == "Maximum_Load") & (test_df["tou_id"] == 2) & (test_df["base_power_kw"].between(340, 440))]
    peak_row = peak_cands.iloc[len(peak_cands) // 2]
    # 4) Extreme Weekday On-Peak Factory Surge (highest weekday on-peak load + thermal updraft stress test)
    surge_cands = test_df[(test_df["Load_Type"] == "Maximum_Load") & (test_df["tou_id"] == 2) & (test_df["base_power_kw"].between(415, 455))]
    if len(surge_cands) == 0:
        surge_cands = test_df[(test_df["Load_Type"] == "Maximum_Load") & (test_df["tou_id"] == 2)]
    surge_row = surge_cands.sort_values("base_power_kw", ascending=False).iloc[min(5, len(surge_cands) - 1)]

    canonical_test_points = {
        "light_offpeak": {
            "date": str(light_row["date"]),
            "base_power_kw": round(float(light_row["base_power_kw"]), 1),
            "tou_krw_kwh": round(float(light_row["tou_krw_kwh"]), 1),
            "load_type": str(light_row["Load_Type"]),
            "power_factor": round(float(light_row["power_factor"]), 3),
        },
        "medium_midpeak": {
            "date": str(med_row["date"]),
            "base_power_kw": round(float(med_row["base_power_kw"]), 1),
            "tou_krw_kwh": round(float(med_row["tou_krw_kwh"]), 1),
            "load_type": str(med_row["Load_Type"]),
            "power_factor": round(float(med_row["power_factor"]), 3),
        },
        "maximum_onpeak": {
            "date": str(peak_row["date"]),
            "base_power_kw": round(float(peak_row["base_power_kw"]), 1),
            "tou_krw_kwh": round(float(peak_row["tou_krw_kwh"]), 1),
            "load_type": str(peak_row["Load_Type"]),
            "power_factor": round(float(peak_row["power_factor"]), 3),
        },
        "extreme_surge_updraft": {
            "date": str(surge_row["date"]),
            "base_power_kw": round(float(surge_row["base_power_kw"]), 1),
            "tou_krw_kwh": round(float(surge_row["tou_krw_kwh"]), 1),
            "load_type": str(surge_row["Load_Type"]),
            "power_factor": round(float(surge_row["power_factor"]), 3),
        },
    }

    eda = {
        "dataset": {
            "name": "UCI #851 Steel Industry Energy Consumption (DAEWOO Steel Co. Ltd, Gwangyang, South Korea)",
            "rows": int(len(df)),
            "interval_minutes": 15,
            "date_start": str(df["dt"].min()),
            "date_end": str(df["dt"].max()),
            "total_mwh": round(total_kwh / 1000.0, 2),
            "total_tco2": round(total_tco2, 2),
            "co2_kg_per_kwh": round(co2_kg_per_kwh, 4),
            "mean_power_kw": round(float(df["base_power_kw"].mean()), 2),
            "p90_power_kw_train": round(train_p90, 2),
            "p95_power_kw_train": round(train_p95, 2),
            "max_power_kw_all": round(float(df["base_power_kw"].max()), 2),
            "plant_peak_cap_kw": plant_peak_cap_kw,
            "mean_pf_pct": round(float(df["power_factor"].mean() * 100.0), 2),
        },
        "splits": {
            "train_months": "2018-01 ~ 2018-09",
            "train_rows": int(train_mask.sum()),
            "val_months": "2018-10",
            "val_rows": int(val_mask.sum()),
            "test_months": "2018-11 ~ 2018-12",
            "test_rows": int(test_mask.sum()),
        },
        "load_stats": load_stats,
        "hourly_weekday": [
            {
                "hour": int(r["hour"]),
                "mean_kw": round(float(r["mean_kw"]), 1),
                "p90_kw": round(float(r["p90_kw"]), 1),
                "max_kw": round(float(r["max_kw"]), 1),
                "tou_krw": round(float(r["mean_tou"]), 1),
            }
            for _, r in hourly[~hourly["is_weekend"]].iterrows()
        ],
        "hourly_weekend": [
            {
                "hour": int(r["hour"]),
                "mean_kw": round(float(r["mean_kw"]), 1),
                "p90_kw": round(float(r["p90_kw"]), 1),
                "max_kw": round(float(r["max_kw"]), 1),
                "tou_krw": round(float(r["mean_tou"]), 1),
            }
            for _, r in hourly[hourly["is_weekend"]].iterrows()
        ],
        "monthly": [
            {
                "month": int(r["month"]),
                "total_mwh": round(float(r["total_mwh"]), 1),
                "mean_kw": round(float(r["mean_kw"]), 1),
                "peak_kw": round(float(r["peak_kw"]), 1),
                "total_tco2": round(float(r["total_tco2"]), 1),
                "max_load_pct": round(float(r["max_load_pct"]), 1),
            }
            for _, r in monthly.iterrows()
        ],
        "canonical_test_points": canonical_test_points,
    }

    (DATA_PROC_DIR / "factory_eda.json").write_text(
        json.dumps(eda, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print("=== REAL DAEWOO STEEL FACTORY DATA SUMMARY ===")
    print(json.dumps(eda["dataset"], indent=2, ensure_ascii=False))
    print("\n=== LOAD TYPES ===")
    print(json.dumps(load_stats, indent=2, ensure_ascii=False))
    print("\n=== CANONICAL HELD-OUT NOV-DEC TEST POINTS ===")
    print(json.dumps(canonical_test_points, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
