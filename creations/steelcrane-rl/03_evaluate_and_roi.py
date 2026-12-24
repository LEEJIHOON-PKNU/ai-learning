"""Step 3: Evaluate 2-way industrial comparison on held-out Nov-Dec 2018 Gwangyang DAEWOO Steel data.

Compares:
  1. safe_lqr     : Industrial L-Path LQR PLC (현장 표준), the classical baseline
  2. ppo_eco_safe : SteelCrane PPO, a small network that sets three limits of a fixed LQR-based
                    formula (controllers.vfd_policy_to_accel)

Usage:
  python -X utf8 03_evaluate_and_roi.py --ckpt <checkpoint.pt, or a folder with *_best.pt>
                                        [--out <eval_bundle.json>]

Computes:
  1. Full held-out test set benchmark (2,048 randomized real-factory episodes across Nov-Dec 2018).
  2. High-Load Peak-Demand breakdown (real 광양 대우스틸 timestamps >= 320 kW).
  3. Annual 4-crane Korean steelworks KEPCO ROI & CO2 reduction
     (real 0.4208 kgCO2/kWh emission factor & 8,320 KRW/kW·month peak demand ratchet).
  4. Dense 3D trajectories (10 Hz) for 4 canonical held-out scenarios for BOTH controllers,
     plus Isaac Sim render metadata when present.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import torch

from config import (
    CRANES_IN_PLANT,
    DATA_PROC_DIR,
    KEPCO_DEMAND_CHARGE_KRW_PER_KW_MONTH,
    OBSTACLES,
    OPERATING_DAYS_YEAR,
    OUTPUTS_DIR,
    PLANT_PEAK_CAP_KW,
    RETROFIT_COST_KRW_PER_CRANE,
    TRANSFERS_PER_CRANE_DAY,
)
from controllers import CraneActorCritic, SafeLPathPIDController
from steel_crane_env import EnvConfig, SteelCraneIsaacEnv

FACTORY_NAME_KR = "광양 대우스틸 (DAEWOO Steel Co. Ltd, UCI #851)"


def load_policy(ckpt_path: Path, device: torch.device) -> tuple[CraneActorCritic, dict]:
    """Return the policy and the facts that identify it (stored in the bundle as "model")."""
    if not ckpt_path.exists():
        raise FileNotFoundError(f"Missing trained checkpoint: {ckpt_path}")
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    policy = CraneActorCritic(
        obs_dim=SteelCraneIsaacEnv.OBS_DIM,
        act_dim=SteelCraneIsaacEnv.ACT_DIM,
        width=ckpt["width"],
        depth=ckpt["depth"],
        residual_scale=ckpt.get("residual_scale", 0.95),
    ).to(device)
    policy.load_state_dict(ckpt["state_dict"])
    policy.eval()
    return policy, {k: ckpt.get(k) for k in ("iter", "total_steps", "width", "depth", "val_metrics")}


@torch.inference_mode()
def benchmark_controller(
    name: str,
    controller,
    is_neural: bool,
    profiles_path: Path,
    device: torch.device,
    num_envs: int = 2048,
    domain_rand: bool = True,
    seed: int = 2026,
) -> dict:
    env = SteelCraneIsaacEnv(
        profiles_path,
        EnvConfig(
            num_envs=num_envs,
            device=str(device),
            split="test",
            domain_rand=domain_rand,
            energy_aware=True,
            seed=seed,
        ),
    )
    base_plc = SafeLPathPIDController()
    obs = env.reset()
    for _ in range(env.max_steps):
        if is_neural:
            base_act = base_plc.act(env)
            if device.type == "cuda":
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    act = controller.act_deterministic(obs, base_act).float()
            else:
                act = controller.act_deterministic(obs, base_act).float()
        else:
            act = controller.act(env)
        obs, _, _, _ = env.step(act, auto_reset=False)

    succ = env.ep_success
    coll = env.ep_collided
    finish_s = env.ep_finish_step.float() * env.dt
    sway_deg = torch.rad2deg(env.ep_max_sway_rad)
    breach = env.ep_peak_breach_steps > 0
    peak_excess_kw = torch.clamp(env.ep_peak_total_kw - env.peak_cap_kw, min=0.0)

    high_mask = env.base_kw >= 320.0
    max_load_mask = env.load_id == 2

    def safe_mean(tensor: torch.Tensor, mask: torch.Tensor) -> float:
        return float(tensor[mask].mean().item()) if mask.any() else 0.0

    def safe_p95(tensor: torch.Tensor, mask: torch.Tensor) -> float:
        return float(torch.quantile(tensor[mask], 0.95).item()) if mask.any() else 0.0

    return {
        "controller": name,
        "num_episodes": num_envs,
        "high_load_episodes": int(high_mask.sum().item()),
        "success_pct": round(float(succ.float().mean().item() * 100.0), 2),
        "collision_pct": round(float(coll.float().mean().item() * 100.0), 2),
        "mean_cycle_s": round(float(finish_s.mean().item()), 2),
        "succ_cycle_s": round(safe_mean(finish_s, succ), 2),
        "coils_per_hour": round(3600.0 / max(1.0, float(finish_s.mean().item()) + 8.0), 1),
        "max_sway_deg": round(float(sway_deg.mean().item()), 2),
        "p95_sway_deg": round(float(torch.quantile(sway_deg, 0.95).item()), 2),
        "min_clearance_m": round(float(env.ep_min_clearance.mean().item()), 2),
        "net_energy_kwh": round(float(env.ep_energy_kwh.mean().item()), 4),
        "regen_energy_kwh": round(float(env.ep_regen_kwh.mean().item()), 4),
        "energy_cost_krw": round(float(env.ep_cost_krw.mean().item()), 2),
        "peak_crane_kw": round(float(env.ep_peak_crane_kw.mean().item()), 1),
        "p95_peak_crane_kw": round(float(torch.quantile(env.ep_peak_crane_kw, 0.95).item()), 1),
        "peak_total_kw": round(float(env.ep_peak_total_kw.mean().item()), 1),
        "p95_peak_total_kw": round(float(torch.quantile(env.ep_peak_total_kw, 0.95).item()), 1),
        "breach_pct": round(float(breach.float().mean().item() * 100.0), 2),
        "high_load_breach_pct": round(safe_mean(breach.float() * 100.0, high_mask), 2),
        "high_load_peak_excess_kw": round(safe_mean(peak_excess_kw, high_mask), 1),
        "high_load_p95_total_kw": round(safe_p95(env.ep_peak_total_kw, high_mask), 1),
        "maxload_peak_crane_kw": round(safe_mean(env.ep_peak_crane_kw, max_load_mask), 1),
        # A breach rate alone flatters a controller that never finishes, so also report the runs that
        # landed within the time limit, and those that did so without ever going over the cap.
        "delivered_within_cap_pct": round(float((succ & ~breach).float().mean().item() * 100.0), 2),
        "high_load_delivered_pct": round(safe_mean(succ.float() * 100.0, high_mask), 2),
        "high_load_delivered_within_cap_pct": round(safe_mean((succ & ~breach).float() * 100.0, high_mask), 2),
        "collision_count": int(coll.sum().item()),
    }


@torch.inference_mode()
def rollout_scenario(
    controller,
    is_neural: bool,
    profiles_path: Path,
    device: torch.device,
    scenario: dict,
    stride: int = 2,
) -> dict:
    """Record full 3D trajectory & telemetry (10 Hz at stride=2) for animations & web app."""
    env = SteelCraneIsaacEnv(
        profiles_path,
        EnvConfig(num_envs=1, device=str(device), split="test", domain_rand=False, energy_aware=True, seed=42),
    )
    base_plc = SafeLPathPIDController()
    obs = env.set_scenario(
        start_xyz=tuple(scenario["start_xyz"]),
        goal_xyz=tuple(scenario["goal_xyz"]),
        coil_mass_kg=float(scenario["coil_mass_kg"]),
        base_power_kw=float(scenario["base_power_kw"]),
        tou_krw_kwh=float(scenario["tou_krw_kwh"]),
        load_id=int(scenario["load_id"]),
        init_sway_deg=tuple(scenario["init_sway_deg"]),
        updraft_gain=float(scenario["updraft_gain"]),
    )

    frames = []
    done_step = env.max_steps
    reached_once = False
    post_hold = 0

    for step in range(env.max_steps):
        px, py, pz = env._payload_pos(env.x, env.y, env.L, env.tx, env.ty)
        min_clear, _ = env._obstacle_clearance(px, py, pz)
        sway_deg = float(math.degrees(math.hypot(float(env.tx[0]), float(env.ty[0]))))

        if step % stride == 0:
            frames.append(
                {
                    "t": round(step * env.dt, 2),
                    "x": round(float(env.x[0]), 3),
                    "y": round(float(env.y[0]), 3),
                    "L": round(float(env.L[0]), 3),
                    "px": round(float(px[0]), 3),
                    "py": round(float(py[0]), 3),
                    "pz": round(float(pz[0]), 3),
                    "tx": round(float(env.tx[0]), 4),
                    "ty": round(float(env.ty[0]), 4),
                    "sway_deg": round(sway_deg, 2),
                    "crane_kw": round(float(env.crane_kw[0]), 1),
                    "total_kw": round(float(env.base_kw[0] + env.crane_kw[0]), 1),
                    "clear_m": round(float(min_clear[0]), 2),
                    "collided": bool(env.ep_collided[0].item()),
                    "done": bool(reached_once),
                }
            )

        if reached_once:
            post_hold += 1
            if post_hold >= 30:  # hold 1.5s cleanly on pad so viewer sees dead-stop landing
                break

        if is_neural:
            base_act = base_plc.act(env)
            if device.type == "cuda":
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    act = controller.act_deterministic(obs, base_act).float()
            else:
                act = controller.act_deterministic(obs, base_act).float()
        else:
            act = controller.act(env)

        obs, _, _, _ = env.step(act, auto_reset=False)
        if bool(env.ep_success[0].item()) and not reached_once:
            reached_once = True
            done_step = step + 1

    return {
        "summary": {
            "success": bool(env.ep_success[0].item()),
            "collided": bool(env.ep_collided[0].item()),
            "cycle_s": round(done_step * env.dt, 2),
            "max_sway_deg": round(float(torch.rad2deg(env.ep_max_sway_rad[0]).item()), 2),
            "min_clear_m": round(float(env.ep_min_clearance[0].item()), 2),
            "peak_crane_kw": round(float(env.ep_peak_crane_kw[0].item()), 1),
            "peak_total_kw": round(float(env.ep_peak_total_kw[0].item()), 1),
            "peak_breached": bool(env.ep_peak_breach_steps[0].item() > 0),
            "net_kwh": round(float(env.ep_energy_kwh[0].item()), 4),
            "regen_kwh": round(float(env.ep_regen_kwh[0].item()), 4),
            "cost_krw": round(float(env.ep_cost_krw[0].item()), 1),
        },
        "frames": frames,
    }


def compute_annual_roi(bench_map: dict[str, dict], co2_kg_per_kwh: float) -> dict:
    """Compute annual 4-crane KEPCO ROI comparing Industrial L-Path LQR PLC vs SteelCrane PPO."""
    base = bench_map["safe_lqr"]
    rl = bench_map["ppo_eco_safe"]

    annual_transfers = CRANES_IN_PLANT * TRANSFERS_PER_CRANE_DAY * OPERATING_DAYS_YEAR

    # 1) Direct electricity energy savings (KRW/yr)
    energy_saved_kwh_per_tx = max(0.0, base["net_energy_kwh"] - rl["net_energy_kwh"])
    annual_energy_saved_kwh = energy_saved_kwh_per_tx * annual_transfers
    annual_energy_cost_saved_krw = max(0.0, base["energy_cost_krw"] - rl["energy_cost_krw"]) * annual_transfers

    # 2) KEPCO Peak Demand Charge Savings (기본요금 피크연동제: 8,320원/kW·월 × 12개월)
    # Measured strictly on held-out Nov-Dec high-load (>=320 kW) 95th percentile plant peak demand!
    # With 4 cranes operating asynchronously, statistical coincidence factor ~1.35x single crane excess.
    coincidence = 1.35
    peak_kw_shaved = max(0.0, (base["high_load_p95_total_kw"] - rl["high_load_p95_total_kw"]) * coincidence)
    annual_demand_charge_saved_krw = peak_kw_shaved * KEPCO_DEMAND_CHARGE_KRW_PER_KW_MONTH * 12.0

    # 3) Throughput Value (faster crane cycle -> higher hot coil bay utilization / reduced furnace wait)
    cycle_reduction_pct = (base["mean_cycle_s"] - rl["mean_cycle_s"]) / max(1e-6, base["mean_cycle_s"]) * 100.0
    extra_coils_per_hour_per_crane = max(0.0, rl["coils_per_hour"] - base["coils_per_hour"])
    annual_wait_hours_saved = (
        max(0.0, base["mean_cycle_s"] - rl["mean_cycle_s"]) * annual_transfers / 3600.0
    )
    # Conservative operational bottleneck value: 35,000 KRW per crane-hour of freed critical-path bay capacity
    annual_throughput_value_krw = annual_wait_hours_saved * 35_000.0

    # 4) CO2 reduction (direct 광양 대우스틸 UCI #851 measured emission factor: 0.4208 kgCO2/kWh)
    annual_co2_saved_ton = annual_energy_saved_kwh * co2_kg_per_kwh / 1000.0

    total_capex_krw = CRANES_IN_PLANT * RETROFIT_COST_KRW_PER_CRANE
    total_direct_elec_saved_krw = annual_energy_cost_saved_krw + annual_demand_charge_saved_krw
    total_annual_benefit_krw = total_direct_elec_saved_krw + annual_throughput_value_krw
    payback_months_total = (total_capex_krw / max(1.0, total_annual_benefit_krw)) * 12.0
    payback_months_elec_only = (total_capex_krw / max(1.0, total_direct_elec_saved_krw)) * 12.0

    return {
        "plant_scale": {
            "factory_name": FACTORY_NAME_KR,
            "cranes": CRANES_IN_PLANT,
            "transfers_per_crane_day": TRANSFERS_PER_CRANE_DAY,
            "operating_days_year": OPERATING_DAYS_YEAR,
            "annual_transfers": annual_transfers,
            "retrofit_capex_krw": total_capex_krw,
            "co2_kg_per_kwh": co2_kg_per_kwh,
            "kepco_demand_charge_krw_per_kw_month": KEPCO_DEMAND_CHARGE_KRW_PER_KW_MONTH,
        },
        "vs_safe_lqr": {
            "cycle_time_reduction_pct": round(cycle_reduction_pct, 1),
            "cycle_time_saved_s": round(base["mean_cycle_s"] - rl["mean_cycle_s"], 2),
            "extra_coils_per_hr_crane": round(extra_coils_per_hour_per_crane, 1),
            "sway_reduction_pct": round(
                (base["max_sway_deg"] - rl["max_sway_deg"]) / max(0.1, base["max_sway_deg"]) * 100.0, 1
            ),
            "peak_crane_kw_drop": round(base["peak_crane_kw"] - rl["peak_crane_kw"], 1),
            "high_load_breach_drop_pp": round(base["high_load_breach_pct"] - rl["high_load_breach_pct"], 1),
            "peak_kw_shaved": round(peak_kw_shaved, 1),
            "annual_energy_saved_mwh": round(annual_energy_saved_kwh / 1000.0, 2),
            "annual_co2_saved_tco2": round(annual_co2_saved_ton, 2),
            "annual_energy_cost_saved_krw": round(annual_energy_cost_saved_krw),
            "annual_demand_charge_saved_krw": round(annual_demand_charge_saved_krw),
            "annual_direct_elec_saved_krw": round(total_direct_elec_saved_krw),
            "annual_wait_hours_saved": round(annual_wait_hours_saved, 1),
            "annual_throughput_value_krw": round(annual_throughput_value_krw),
            "total_annual_benefit_krw": round(total_annual_benefit_krw),
            "payback_months_total": round(payback_months_total, 1),
            "payback_months_elec_only": round(payback_months_elec_only, 1),
        },
    }


def main(ckpt: Path, out_file: Path, gpu_util_report: dict | None = None) -> None:
    if ckpt.is_dir():
        cands = [ckpt / "ppo_eco_safe_best.pt", ckpt / f"{ckpt.name}_best.pt", *sorted(ckpt.glob("*_best.pt"))]
        ckpt_file = next((p for p in cands if p.is_file()), ckpt / "ppo_eco_safe_best.pt")
    else:
        ckpt_file = ckpt
    ckpt_dir = ckpt_file.parent
    out_file.parent.mkdir(parents=True, exist_ok=True)
    profiles_path = DATA_PROC_DIR / "factory_profiles.npz"
    eda = json.loads((DATA_PROC_DIR / "factory_eda.json").read_text(encoding="utf-8"))
    co2_kg_per_kwh = float(eda["dataset"]["co2_kg_per_kwh"])

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print(f"Evaluating 2-way industrial benchmark on {device} using checkpoint {ckpt_file}")

    policy, model = load_policy(ckpt_file, device)
    controllers = [
        ("safe_lqr", "Industrial L-Path LQR PLC (현장 표준)", SafeLPathPIDController(), False),
        ("ppo_eco_safe", "SteelCrane PPO (우리 AI)", policy, True),
    ]

    benchmarks = []
    bench_map = {}
    for key, label, ctrl, is_nn in controllers:
        res = benchmark_controller(key, ctrl, is_nn, profiles_path, device, num_envs=2048, domain_rand=True, seed=2026)
        res["label"] = label
        benchmarks.append(res)
        bench_map[key] = res
        print(
            f"{label:38s} | succ={res['success_pct']:5.1f}% coll={res['collision_pct']:4.1f}% "
            f"t={res['mean_cycle_s']:5.2f}s sway={res['max_sway_deg']:4.2f}deg "
            f"pkCrane={res['peak_crane_kw']:5.1f}kW hiBreach={res['high_load_breach_pct']:5.1f}% "
            f"hiP95={res['high_load_p95_total_kw']:5.1f}kW net={res['net_energy_kwh']:.3f}kWh\n"
            f"{'':38s} | high load ({res['high_load_episodes']} runs): delivered={res['high_load_delivered_pct']:5.1f}% "
            f"delivered within cap={res['high_load_delivered_within_cap_pct']:5.1f}% (all runs {res['delivered_within_cap_pct']:5.1f}%) "
            f"| collisions={res['collision_count']}"
        )

    roi = compute_annual_roi(bench_map, co2_kg_per_kwh)
    print(f"\n=== ANNUAL 4-CRANE KEPCO ROI ({FACTORY_NAME_KR}) ===")
    print(json.dumps(roi["vs_safe_lqr"], indent=2, ensure_ascii=False))

    # Build 4 canonical held-out real-factory scenarios for interactive 3D twin & GIF animations
    tp = eda["canonical_test_points"]
    scenarios_spec = [
        {
            "id": "maximum_onpeak",
            "title": "최대부하 피크 절감 미션 (On-Peak 385kW · 20t 코일)",
            "short_title": "최대부하 피크 (385kW · 20t)",
            "subtitle": f"{FACTORY_NAME_KR} 실측 {tp['maximum_onpeak']['date']} · 한전 최대부하 ₩232.8/kWh · 잔여 피크여유 115kW",
            "date": tp["maximum_onpeak"]["date"],
            "load_type": tp["maximum_onpeak"]["load_type"],
            "base_power_kw": tp["maximum_onpeak"]["base_power_kw"],
            "tou_krw_kwh": tp["maximum_onpeak"]["tou_krw_kwh"],
            "load_id": 2,
            "coil_mass_kg": 20_000.0,
            "start_xyz": [5.5, 6.8, 3.8],
            "goal_xyz": [30.5, 14.8, 3.8],
            "init_sway_deg": [1.8, -1.2],
            "updraft_gain": 1.1,
        },
        {
            "id": "extreme_surge_updraft",
            "title": "초고부하 + 전기로 열기류 외란 스트레스 (420kW · 21t)",
            "short_title": "초고부하+열기류 (420kW · 21t)",
            "subtitle": f"{FACTORY_NAME_KR} 실측 {tp['extreme_surge_updraft']['date']} · 한전 최대부하 ₩232.8/kWh · 잔여 여유 80kW + EAF 상승기류",
            "date": tp["extreme_surge_updraft"]["date"],
            "load_type": tp["extreme_surge_updraft"]["load_type"],
            "base_power_kw": tp["extreme_surge_updraft"]["base_power_kw"],
            "tou_krw_kwh": tp["extreme_surge_updraft"]["tou_krw_kwh"],
            "load_id": 2,
            "coil_mass_kg": 21_000.0,
            "start_xyz": [6.0, 7.5, 3.8],
            "goal_xyz": [30.0, 9.0, 3.8],
            "init_sway_deg": [2.2, 1.5],
            "updraft_gain": 1.6,
        },
        {
            "id": "medium_midpeak",
            "title": "중간부하 열간압연기 횡단 이송 (199kW · 15t 코일)",
            "short_title": "중간부하 횡단 (199kW · 15t)",
            "subtitle": f"{FACTORY_NAME_KR} 실측 {tp['medium_midpeak']['date']} · 한전 중간부하 ₩148.5/kWh · 표준 연속 생산",
            "date": tp["medium_midpeak"]["date"],
            "load_type": tp["medium_midpeak"]["load_type"],
            "base_power_kw": tp["medium_midpeak"]["base_power_kw"],
            "tou_krw_kwh": tp["medium_midpeak"]["tou_krw_kwh"],
            "load_id": 1,
            "coil_mass_kg": 15_000.0,
            "start_xyz": [5.2, 16.5, 3.8],
            "goal_xyz": [30.8, 13.5, 3.8],
            "init_sway_deg": [-1.5, 1.4],
            "updraft_gain": 0.9,
        },
        {
            "id": "light_offpeak",
            "title": "야간 경부하 고속 풀스피드 이송 (12kW · 9t 코일)",
            "short_title": "야간 경부하 고속 (12kW · 9t)",
            "subtitle": f"{FACTORY_NAME_KR} 실측 {tp['light_offpeak']['date']} · 한전 경부하 ₩96.2/kWh · 전력 여유 488kW → 고속 모드 자동 전환",
            "date": tp["light_offpeak"]["date"],
            "load_type": tp["light_offpeak"]["load_type"],
            "base_power_kw": tp["light_offpeak"]["base_power_kw"],
            "tou_krw_kwh": tp["light_offpeak"]["tou_krw_kwh"],
            "load_id": 0,
            "coil_mass_kg": 9_000.0,
            "start_xyz": [6.5, 6.0, 3.8],
            "goal_xyz": [29.8, 16.5, 3.8],
            "init_sway_deg": [1.0, -0.8],
            "updraft_gain": 0.8,
        },
    ]

    ctrl_lookup = {k: (ctrl, is_nn) for k, _, ctrl, is_nn in controllers}
    scenarios_out = []
    for sc in scenarios_spec:
        trajs = {}
        for ck in ["safe_lqr", "ppo_eco_safe"]:
            ctrl, is_nn = ctrl_lookup[ck]
            trajs[ck] = rollout_scenario(ctrl, is_nn, profiles_path, device, sc, stride=2)
        scenarios_out.append({**sc, "trajectories": trajs})

    train_summary_path = ckpt_dir / "training_summary.json"
    train_summary = (
        json.loads(train_summary_path.read_text(encoding="utf-8"))
        if train_summary_path.exists()
        else {}
    )
    if not train_summary:
        print(f"[WARN] No training_summary.json next to {ckpt_file.name}: the page will not show a training GPU.")

    isaac_meta_path = ckpt_dir / "isaac_sim_verified.json"
    isaac_sim_meta = (
        json.loads(isaac_meta_path.read_text(encoding="utf-8"))
        if isaac_meta_path.exists()
        else {}
    )
    if isaac_sim_meta:
        print(
            f"Loaded Isaac Sim render metadata: {isaac_sim_meta.get('engine', 'Isaac Sim')} "
            f"(LQR={isaac_sim_meta.get('frames_lqr', 0)}f, PPO={isaac_sim_meta.get('frames_ppo', 0)}f)"
        )

    bundle = {
        "factory_name": FACTORY_NAME_KR,
        "peak_cap_kw": PLANT_PEAK_CAP_KW,
        "obstacles": OBSTACLES,
        "benchmarks": benchmarks,
        "roi": roi,
        "model": model,
        "training_summary": train_summary,
        "isaac_sim_meta": isaac_sim_meta,
        "gpu_util_report": gpu_util_report or {},
        "scenarios": scenarios_out,
    }
    out_file.write_text(json.dumps(bundle, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nSaved full evaluation + 3D trajectory bundle to {out_file} ({out_file.stat().st_size / 1024:.1f} KB)")


if __name__ == "__main__":
    import argparse

    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", "--ckpt-dir", dest="ckpt", type=Path, required=True,
                   help="Checkpoint file, or a folder that holds *_best.pt")
    p.add_argument("--out", type=Path, default=OUTPUTS_DIR / "eval_bundle.json")
    p.add_argument("--gpu-util-pct", type=float, default=0.0)
    p.add_argument("--gpu-max-mib", type=int, default=0)
    args = p.parse_args()
    main(
        args.ckpt,
        args.out,
        gpu_util_report={"avg_util_pct": args.gpu_util_pct, "max_mem_mib": args.gpu_max_mib},
    )
