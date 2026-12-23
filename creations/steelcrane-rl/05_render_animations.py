"""Step 5: Render publication-grade 3D perspective side-by-side GIF animations & keyframe snapshots.

Generates standalone 2-way comparison animations from the simulated trajectories in eval_bundle.json
comparing Industrial L-Path LQR PLC (left) vs SteelCrane PPO (right):
  1. animations/crane_lqr_vs_ppo_3d.gif       (On-Peak 385 kW · 20t coil, Gwangyang DAEWOO Steel UCI #851)
  2. animations/surge_lqr_vs_ppo_3d.gif       (Extreme Surge 420 kW · 21t coil + EAF updraft)
  3. animations/keyframe_lqr_vs_ppo.png       (High-res mid-flight snapshot — On-Peak 385 kW)
  4. animations/keyframe_surge_lqr_vs_ppo.png (High-res mid-flight snapshot — Extreme Surge 420 kW)

Usage:
  python -X utf8 05_render_animations.py [--eval-bundle <eval_bundle.json>] [--out-dir <folder>]
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
import numpy as np
from PIL import Image

from config import ANIM_DIR, BRIDGE_Z, HALL_X, HALL_Y, MAX_STEPS, OBSTACLES, OUTPUTS_DIR, PLANT_PEAK_CAP_KW, SIM_DT

FACTORY_LABEL = "Gwangyang DAEWOO Steel (UCI #851)"
LEFT_CTRL_LABEL = "Industrial L-Path LQR PLC"
RIGHT_CTRL_LABEL = "SteelCrane PPO"


def panel_title(label: str, summary: dict) -> str:
    result = f"Cycle {summary['cycle_s']:.1f}s" if summary["success"] else f"Not delivered in {MAX_STEPS * SIM_DT:.0f}s"
    return f"{label}  |  {result} · Peak {summary['peak_total_kw']:.0f} kW"


def draw_box_3d(ax, xmin, xmax, ymin, ymax, zmin, zmax, color, alpha=0.58, edgecolor="#cbd5e1", lw=0.75):
    verts = [
        [(xmin, ymin, zmin), (xmax, ymin, zmin), (xmax, ymax, zmin), (xmin, ymax, zmin)],
        [(xmin, ymin, zmax), (xmax, ymin, zmax), (xmax, ymax, zmax), (xmin, ymax, zmax)],
        [(xmin, ymin, zmin), (xmax, ymin, zmin), (xmax, ymin, zmax), (xmin, ymin, zmax)],
        [(xmin, ymax, zmin), (xmax, ymax, zmin), (xmax, ymax, zmax), (xmin, ymax, zmax)],
        [(xmin, ymin, zmin), (xmin, ymax, zmin), (xmin, ymax, zmax), (xmin, ymin, zmax)],
        [(xmax, ymin, zmin), (xmax, ymax, zmin), (xmax, ymax, zmax), (xmax, ymin, zmax)],
    ]
    poly = Poly3DCollection(verts, facecolors=color, edgecolors=edgecolor, linewidths=lw, alpha=alpha)
    ax.add_collection3d(poly)


def draw_steelworks_stage(
    ax,
    scenario: dict,
    frame: dict,
    trail: list[dict],
    full_frames: list[dict],
    title: str,
    accent: str,
    peak_cap: float,
) -> None:
    ax.set_facecolor("#0b1120")
    ax.set_xlim(0, HALL_X)
    ax.set_ylim(0, HALL_Y)
    ax.set_zlim(0, BRIDGE_Z + 1.5)
    ax.set_box_aspect((HALL_X, HALL_Y, BRIDGE_Z + 1.5))
    ax.view_init(elev=23, azim=-58)

    # Dark steelworks floor & subtle grid panes
    ax.xaxis.pane.fill = False
    ax.yaxis.pane.fill = False
    ax.zaxis.pane.set_facecolor((0.07, 0.10, 0.16, 1.0))
    ax.xaxis.pane.set_edgecolor("#1e293b")
    ax.yaxis.pane.set_edgecolor("#1e293b")
    ax.zaxis.pane.set_edgecolor("#1e293b")
    ax.tick_params(colors="#94a3b8", labelsize=7.2, pad=1)
    ax.set_xlabel("Bridge X (m)", color="#94a3b8", fontsize=8, labelpad=2)
    ax.set_ylabel("Trolley Y (m)", color="#94a3b8", fontsize=8, labelpad=2)
    ax.set_zlabel("Z (m)", color="#94a3b8", fontsize=8, labelpad=2)

    # Overhead gantry runway beams & support columns
    ax.plot([0, HALL_X], [0.4, 0.4], [BRIDGE_Z, BRIDGE_Z], color="#475569", lw=2.6)
    ax.plot([0, HALL_X], [HALL_Y - 0.4, HALL_Y - 0.4], [BRIDGE_Z, BRIDGE_Z], color="#475569", lw=2.6)
    for col_x in [0.5, 12.0, 24.0, HALL_X - 0.5]:
        ax.plot([col_x, col_x], [0.4, 0.4], [0, BRIDGE_Z], color="#334155", lw=1.2, alpha=0.65)
        ax.plot([col_x, col_x], [HALL_Y - 0.4, HALL_Y - 0.4], [0, BRIDGE_Z], color="#334155", lw=1.2, alpha=0.65)

    # Steelworks 3D obstacles (EAF Furnace, Hot Strip Rolling Mill, Coil Buffer Stack)
    for obs in OBSTACLES:
        draw_box_3d(
            ax,
            obs["x_min"], obs["x_max"],
            obs["y_min"], obs["y_max"],
            0.0, obs["z_top"],
            color=obs["color"], alpha=0.58, edgecolor="#e2e8f0", lw=0.7,
        )
        cx = 0.5 * (obs["x_min"] + obs["x_max"])
        cy = 0.5 * (obs["y_min"] + obs["y_max"])
        short_lbl = (
            "EAF (7.4m)" if obs["id"] == "eaf_furnace"
            else ("ROLLING MILL (6.2m)" if obs["id"] == "rolling_mill" else "COIL RACK (5.4m)")
        )
        ax.text(cx, cy, obs["z_top"] + 0.40, short_lbl, color="#f8fafc", fontsize=6.4, fontweight="bold", ha="center")

    # Pickup & Target receiving pads
    sx, sy, _ = scenario["start_xyz"]
    gx, gy, gz = scenario["goal_xyz"]
    ax.scatter([sx], [sy], [0.2], color="#38bdf8", s=65, marker="s", edgecolors="#e0f2fe", linewidths=0.8, alpha=0.85)
    ax.scatter([gx], [gy], [0.2], color="#22c55e", s=105, marker="o", edgecolors="#ffffff", linewidths=1.0)
    ax.plot([gx, gx], [gy, gy], [0.2, gz], color="#22c55e", ls=":", lw=1.3, alpha=0.8)

    # Faint full-episode ghost path for clear trajectory comparison
    if len(full_frames) > 1:
        ax.plot(
            [p["px"] for p in full_frames],
            [p["py"] for p in full_frames],
            [p["pz"] for p in full_frames],
            color=accent, lw=1.0, alpha=0.22, ls="--",
        )

    # Double-beam overhead bridge girder & trolley carriage
    bx, by = frame["x"], frame["y"]
    ax.plot([bx - 0.35, bx - 0.35], [0.4, HALL_Y - 0.4], [BRIDGE_Z, BRIDGE_Z], color="#facc15", lw=3.2)
    ax.plot([bx + 0.35, bx + 0.35], [0.4, HALL_Y - 0.4], [BRIDGE_Z, BRIDGE_Z], color="#facc15", lw=3.2)
    ax.scatter([bx], [by], [BRIDGE_Z - 0.25], color="#f8fafc", edgecolors="#facc15", s=80, marker="s", zorder=10)

    # Active 3D payload trajectory ribbon
    if len(trail) > 1:
        ax.plot(
            [p["px"] for p in trail],
            [p["py"] for p in trail],
            [p["pz"] for p in trail],
            color=accent, lw=2.3, alpha=0.92,
        )

    # Twin hoist cables & swinging glowing steel coil
    px, py, pz = frame["px"], frame["py"], frame["pz"]
    ax.plot([bx, px], [by - 0.25, py - 0.25], [BRIDGE_Z - 0.3, pz], color="#e2e8f0", lw=1.4)
    ax.plot([bx, px], [by + 0.25, py + 0.25], [BRIDGE_Z - 0.3, pz], color="#e2e8f0", lw=1.4)

    # Floor projection shadow for depth perception
    ax.scatter([px], [py], [0.15], color="#020617", s=115, alpha=0.72)
    ax.plot([px, px], [py, py], [0.15, pz], color=accent, ls="--", lw=0.8, alpha=0.38)

    coil_color = "#ef4444" if frame["collided"] else ("#22c55e" if frame["done"] else "#fb923c")
    ax.scatter([px], [py], [pz], color=coil_color, edgecolors="#fff7ed", s=230, linewidths=1.35, zorder=15)

    # Status overlay HUD inside 3D panel
    breached = frame["total_kw"] > peak_cap
    if frame["collided"]:
        status_txt, status_col = "COLLISION!", "#ef4444"
    elif frame["done"]:
        status_txt, status_col = "LANDED OK", "#22c55e"
    elif frame is full_frames[-1]:
        status_txt, status_col = "NOT DELIVERED", "#ef4444"
    elif breached:
        status_txt, status_col = "PEAK BREACH!", "#ef4444"
    else:
        status_txt, status_col = "PEAK SAFE", accent

    ax.set_title(title, color="#f8fafc", fontsize=10.6, fontweight="bold", pad=5)
    hud = (
        f"Status: {status_txt}\n"
        f"Sway: {frame['sway_deg']:4.1f}°  |  Clear: {frame['clear_m']:4.2f}m\n"
        f"Crane: {frame['crane_kw']:+5.1f} kW  |  Plant: {frame['total_kw']:5.1f}/{peak_cap:.0f} kW"
    )
    ax.text2D(
        0.025, 0.945, hud, transform=ax.transAxes, fontsize=8.0, color="#f8fafc",
        va="top", ha="left", family="monospace",
        bbox=dict(boxstyle="round,pad=0.38", facecolor="#0f172a", edgecolor=status_col, alpha=0.90, lw=1.6),
    )


def render_pair_gif(
    scenario: dict,
    left_key: str,
    left_label: str,
    left_color: str,
    right_key: str,
    right_label: str,
    right_color: str,
    out_gif: Path,
    keyframe_png: Path | None = None,
    peak_cap: float = PLANT_PEAK_CAP_KW,
    frame_skip: int = 2,
) -> None:
    lf = scenario["trajectories"][left_key]["frames"]
    rf = scenario["trajectories"][right_key]["frames"]
    lsum = scenario["trajectories"][left_key]["summary"]
    rsum = scenario["trajectories"][right_key]["summary"]

    max_len = max(len(lf), len(rf))
    indices = list(range(0, max_len, frame_skip))
    if indices[-1] != max_len - 1:
        indices.append(max_len - 1)
    # Hold final frame briefly so viewers absorb landed cycle & peak metrics clearly
    indices_padded = indices + [max_len - 1] * 14

    lt = [p["t"] for p in lf]
    l_kw = [p["total_kw"] for p in lf]
    l_sw = [p["sway_deg"] for p in lf]
    rt = [p["t"] for p in rf]
    r_kw = [p["total_kw"] for p in rf]
    r_sw = [p["sway_deg"] for p in rf]
    max_t = max(lt[-1], rt[-1], 15.0)
    max_kw_y = max(max(l_kw), max(r_kw), peak_cap + 60.0) * 1.06
    min_kw_y = max(0.0, scenario["base_power_kw"] - 55.0)
    max_sw_y = max(max(l_sw), max(r_sw), 8.0) * 1.18

    pil_frames: list[Image.Image] = []
    mid_idx = indices[len(indices) // 2]

    fig = plt.figure(figsize=(12.8, 7.2), dpi=104, facecolor="#060a14")
    gs = GridSpec(
        2, 2,
        height_ratios=[2.35, 1.05],
        hspace=0.24, wspace=0.11,
        left=0.045, right=0.975, top=0.885, bottom=0.075,
    )

    for k_i, idx in enumerate(indices_padded):
        fig.clf()
        fi_l = min(idx, len(lf) - 1)
        fi_r = min(idx, len(rf) - 1)
        cur_t = max(lf[fi_l]["t"], rf[fi_r]["t"])

        fig.suptitle(
            f"SteelCrane-IsaacRL  |  {FACTORY_LABEL} · {scenario['date']} "
            f"(Base {scenario['base_power_kw']:.0f} kW, {scenario['coil_mass_kg']/1000:.0f}t Coil)  —  t = {cur_t:4.1f} s",
            color="#f8fafc", fontsize=11.4, fontweight="bold", y=0.962,
        )

        ax1 = fig.add_subplot(gs[0, 0], projection="3d")
        ax2 = fig.add_subplot(gs[0, 1], projection="3d")
        draw_steelworks_stage(
            ax1, scenario, lf[fi_l], lf[: fi_l + 1], lf,
            panel_title(left_label, lsum),
            left_color, peak_cap,
        )
        draw_steelworks_stage(
            ax2, scenario, rf[fi_r], rf[: fi_r + 1], rf,
            panel_title(right_label, rsum),
            right_color, peak_cap,
        )

        # Bottom Left: Total Factory Grid Power vs KEPCO 500 kW Peak Demand Cap
        ax_p = fig.add_subplot(gs[1, 0])
        ax_p.set_facecolor("#0f172a")
        ax_p.axhspan(peak_cap, max_kw_y, color="#ef4444", alpha=0.08)
        ax_p.axhline(peak_cap, color="#ef4444", ls="--", lw=1.6, label=f"KEPCO Peak Cap ({peak_cap:.0f} kW)")
        ax_p.axhline(
            scenario["base_power_kw"], color="#64748b", ls=":", lw=1.1,
            label=f"Gwangyang DAEWOO Steel Base ({scenario['base_power_kw']:.0f} kW)",
        )
        # Faint full ghost traces + live active curves + live head markers
        ax_p.plot(lt, l_kw, color=left_color, lw=1.0, alpha=0.22)
        ax_p.plot(rt, r_kw, color=right_color, lw=1.0, alpha=0.22)
        ax_p.plot(lt[: fi_l + 1], l_kw[: fi_l + 1], color=left_color, lw=2.1, label=left_label)
        ax_p.plot(rt[: fi_r + 1], r_kw[: fi_r + 1], color=right_color, lw=2.5, label=right_label)
        ax_p.scatter([lt[fi_l]], [l_kw[fi_l]], color=left_color, s=26, zorder=10)
        ax_p.scatter([rt[fi_r]], [r_kw[fi_r]], color=right_color, s=30, zorder=11)
        ax_p.fill_between(
            lt[: fi_l + 1], peak_cap, l_kw[: fi_l + 1],
            where=[v > peak_cap for v in l_kw[: fi_l + 1]],
            interpolate=True, color="#ef4444", alpha=0.28,
        )
        ax_p.fill_between(
            rt[: fi_r + 1], peak_cap, r_kw[: fi_r + 1],
            where=[v > peak_cap for v in r_kw[: fi_r + 1]],
            interpolate=True, color="#ef4444", alpha=0.28,
        )
        ax_p.set_xlim(0, max_t)
        ax_p.set_ylim(min_kw_y, max_kw_y)
        ax_p.set_title(
            f"Total Plant Grid Power vs 500 kW Cap — {FACTORY_LABEL}",
            color="#e2e8f0", fontsize=9.2, fontweight="bold",
        )
        ax_p.set_xlabel("Time (s)", color="#94a3b8", fontsize=8)
        ax_p.set_ylabel("Power (kW)", color="#94a3b8", fontsize=8)
        ax_p.tick_params(colors="#94a3b8", labelsize=7.5)
        ax_p.grid(color="#1e293b", lw=0.6)
        ax_p.legend(
            loc="upper right", fontsize=6.9, facecolor="#0b1120",
            edgecolor="#334155", labelcolor="#e2e8f0", ncol=2,
        )

        # Bottom Right: 3D Spherical Pendulum Payload Sway Angle
        ax_s = fig.add_subplot(gs[1, 1])
        ax_s.set_facecolor("#0f172a")
        ax_s.axhspan(0.0, 1.5, color="#22c55e", alpha=0.08)
        ax_s.axhline(1.5, color="#22c55e", ls="--", lw=1.3, label="Dead-Stop Landing Limit (1.5°)")
        ax_s.plot(lt, l_sw, color=left_color, lw=1.0, alpha=0.22)
        ax_s.plot(rt, r_sw, color=right_color, lw=1.0, alpha=0.22)
        ax_s.plot(
            lt[: fi_l + 1], l_sw[: fi_l + 1], color=left_color, lw=2.1,
            label=f"{left_label} (Max {lsum['max_sway_deg']:.1f}°)",
        )
        ax_s.plot(
            rt[: fi_r + 1], r_sw[: fi_r + 1], color=right_color, lw=2.5,
            label=f"{right_label} (Max {rsum['max_sway_deg']:.1f}°)",
        )
        ax_s.scatter([lt[fi_l]], [l_sw[fi_l]], color=left_color, s=26, zorder=10)
        ax_s.scatter([rt[fi_r]], [r_sw[fi_r]], color=right_color, s=30, zorder=11)
        ax_s.set_xlim(0, max_t)
        ax_s.set_ylim(0, max_sw_y)
        ax_s.set_title("3D Spherical Pendulum Payload Sway Angle (deg)", color="#e2e8f0", fontsize=9.2, fontweight="bold")
        ax_s.set_xlabel("Time (s)", color="#94a3b8", fontsize=8)
        ax_s.set_ylabel("Sway (deg)", color="#94a3b8", fontsize=8)
        ax_s.tick_params(colors="#94a3b8", labelsize=7.5)
        ax_s.grid(color="#1e293b", lw=0.6)
        ax_s.legend(
            loc="upper right", fontsize=7.2, facecolor="#0b1120",
            edgecolor="#334155", labelcolor="#e2e8f0",
        )

        fig.canvas.draw()
        rgba = np.asarray(fig.canvas.buffer_rgba())
        img = Image.fromarray(rgba[:, :, :3])
        if keyframe_png is not None and idx == mid_idx and k_i < len(indices):
            keyframe_png.parent.mkdir(parents=True, exist_ok=True)
            img.save(keyframe_png)
        pil_frames.append(img.quantize(colors=224, method=Image.Quantize.FASTOCTREE))

    plt.close(fig)
    out_gif.parent.mkdir(parents=True, exist_ok=True)
    pil_frames[0].save(
        out_gif,
        save_all=True,
        append_images=pil_frames[1:],
        duration=110,  # ~9 FPS playback (~1.8x crisp real-time visual pacing)
        loop=0,
        optimize=True,
    )
    print(f"Rendered GIF: {out_gif} ({len(pil_frames)} frames, {out_gif.stat().st_size / 1024:.1f} KB)")


def main() -> None:
    parser = argparse.ArgumentParser(description="Render the LQR vs PPO comparison GIFs.")
    parser.add_argument("--eval-bundle", type=Path, default=OUTPUTS_DIR / "eval_bundle.json")
    parser.add_argument("--out-dir", type=Path, default=ANIM_DIR)
    args = parser.parse_args()
    bundle = json.loads(args.eval_bundle.read_text(encoding="utf-8"))
    sc_by_id = {s["id"]: s for s in bundle["scenarios"]}
    peak_cap = float(bundle["peak_cap_kw"])

    # 1) Held-out On-Peak 385 kW (20t coil) comparison
    render_pair_gif(
        scenario=sc_by_id["maximum_onpeak"],
        left_key="safe_lqr",
        left_label=LEFT_CTRL_LABEL,
        left_color="#f59e0b",
        right_key="ppo_eco_safe",
        right_label=RIGHT_CTRL_LABEL,
        right_color="#22d3ee",
        out_gif=args.out_dir / "crane_lqr_vs_ppo_3d.gif",
        keyframe_png=args.out_dir / "keyframe_lqr_vs_ppo.png",
        peak_cap=peak_cap,
        frame_skip=2,
    )

    # 2) Held-out Extreme Surge 420 kW (21t coil + EAF updraft) comparison
    render_pair_gif(
        scenario=sc_by_id["extreme_surge_updraft"],
        left_key="safe_lqr",
        left_label=LEFT_CTRL_LABEL,
        left_color="#f59e0b",
        right_key="ppo_eco_safe",
        right_label=RIGHT_CTRL_LABEL,
        right_color="#22d3ee",
        out_gif=args.out_dir / "surge_lqr_vs_ppo_3d.gif",
        keyframe_png=args.out_dir / "keyframe_surge_lqr_vs_ppo.png",
        peak_cap=peak_cap,
        frame_skip=2,
    )


if __name__ == "__main__":
    main()
