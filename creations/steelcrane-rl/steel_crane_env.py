"""GPU-vectorized 5-DOF overhead crane simulator, written in PyTorch.

All crane physics is computed here, without Isaac Sim, Isaac Lab or PhysX. Only the code structure
follows Isaac Lab's DirectRLEnv.
- Batched tensors for N parallel factory halls stay on the GPU.
- 4th-order Runge-Kutta (RK4) integration of nonlinear coupled Euler-Lagrange
  bridge-trolley-hoist + 3D spherical pendulum payload dynamics.
- Factory power and load type are the 15-minute records of UCI #851 (DAEWOO Steel Co. Ltd, Gwangyang,
  Korea). Crane data, hall layout, coil masses and tariffs are assumptions.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np
import torch

from config import (
    AUX_POWER_KW,
    BRIDGE_MASS,
    BRIDGE_Z,
    CABLE_MAX,
    CABLE_MIN,
    COIL_MASS_MAX,
    COIL_MASS_MIN,
    COIL_RADIUS,
    GRAVITY,
    HALL_X,
    HALL_Y,
    MAX_AL,
    MAX_AX,
    MAX_AY,
    MAX_STEPS,
    MAX_VL,
    MAX_VX,
    MAX_VY,
    MOTOR_EFF,
    OBSTACLES,
    PLANT_PEAK_CAP_KW,
    REGEN_EFF,
    SIM_DT,
    SUBSTEPS,
    SWAY_DAMPING,
    TROLLEY_MASS,
)


@dataclass
class EnvConfig:
    num_envs: int = 4096
    device: str = "cuda:0"
    split: str = "train"          # "train" (Jan-Sep), "val" (Oct), "test" (Nov-Dec)
    domain_rand: bool = True
    energy_aware: bool = True
    peak_cap_kw: float = PLANT_PEAK_CAP_KW
    timeout_penalty: float = 120.0  # reward lost when the time runs out before landing (02_train_ppo_gpu.py uses 360)
    first_breach_penalty: float = 0.0  # charged once per episode, at the step where the cap is first exceeded
    margin_warn_coef: float = 0.65  # cost per step of being within 28 kW below the cap
    boost_min_kw: float = 320.0  # lower base load for training-only oversampling of tight-headroom states
    boost_max_kw: float = float("inf")  # upper base load for training-only oversampling of tight-headroom states
    max_steps: int = MAX_STEPS
    dt: float = SIM_DT
    substeps: int = SUBSTEPS
    seed: int = 42


class SteelCraneIsaacEnv:
    """Massively parallel GPU physics environment for a 22t steelworks overhead crane."""

    OBS_DIM = 28
    ACT_DIM = 3

    def __init__(self, profiles_path: str | Path, cfg: EnvConfig) -> None:
        self.cfg = cfg
        self.num_envs = cfg.num_envs
        self.device = torch.device(cfg.device)
        self.dt = cfg.dt
        self.sub_dt = cfg.dt / cfg.substeps
        self.max_steps = cfg.max_steps

        # Load real Daewoo Steel factory telemetry directly onto GPU (tiny < 2 MB!)
        data = np.load(profiles_path)
        prefix = f"{cfg.split}_"
        self.prof_base_kw = torch.as_tensor(data[f"{prefix}base_power_kw"], device=self.device, dtype=torch.float32)
        self.prof_tou = torch.as_tensor(data[f"{prefix}tou_krw_kwh"], device=self.device, dtype=torch.float32)
        self.prof_load_id = torch.as_tensor(data[f"{prefix}load_id"], device=self.device, dtype=torch.long)
        self.prof_pf = torch.as_tensor(data[f"{prefix}power_factor"], device=self.device, dtype=torch.float32)
        self.co2_kg_per_kwh = float(data["co2_kg_per_kwh"][0])
        self.peak_cap_kw = float(cfg.peak_cap_kw)
        self.num_profiles = int(self.prof_base_kw.shape[0])

        # Obstacles tensor: [M, 5] -> (x_min, x_max, y_min, y_max, z_top)
        obs_list = [[o["x_min"], o["x_max"], o["y_min"], o["y_max"], o["z_top"]] for o in OBSTACLES]
        self.obs_boxes = torch.tensor(obs_list, device=self.device, dtype=torch.float32)  # [3, 5]
        self.eaf_box = self.obs_boxes[0]  # Electric Arc Furnace (updraft source)

        # RNG
        self.rng = torch.Generator(device=self.device)
        self.rng.manual_seed(cfg.seed)

        # Allocate GPU state buffers (zero allocations during stepping!)
        N = self.num_envs
        self.x = torch.zeros(N, device=self.device)
        self.y = torch.zeros(N, device=self.device)
        self.L = torch.zeros(N, device=self.device)
        self.vx = torch.zeros(N, device=self.device)
        self.vy = torch.zeros(N, device=self.device)
        self.vL = torch.zeros(N, device=self.device)
        self.tx = torch.zeros(N, device=self.device)  # theta_x (rad)
        self.ty = torch.zeros(N, device=self.device)  # theta_y (rad)
        self.wx = torch.zeros(N, device=self.device)  # omega_x (rad/s)
        self.wy = torch.zeros(N, device=self.device)  # omega_y (rad/s)

        # Smoothed motor acceleration state (VFD ramp lag)
        self.ax_eff = torch.zeros(N, device=self.device)
        self.ay_eff = torch.zeros(N, device=self.device)
        self.aL_eff = torch.zeros(N, device=self.device)
        self.prev_act = torch.zeros(N, 3, device=self.device)

        # Target coordinates & mission metadata
        self.gx = torch.zeros(N, device=self.device)
        self.gy = torch.zeros(N, device=self.device)
        self.gL = torch.zeros(N, device=self.device)
        self.coil_mass = torch.full((N,), 14_000.0, device=self.device)
        self.base_kw = torch.zeros(N, device=self.device)
        self.tou_krw = torch.full((N,), 148.5, device=self.device)
        self.load_id = torch.zeros(N, device=self.device, dtype=torch.long)

        # Domain-randomized physical parameters per environment
        self.sway_damp = torch.full((N,), SWAY_DAMPING, device=self.device)
        self.rail_mu = torch.full((N,), 0.012, device=self.device)
        self.motor_alpha = torch.full((N,), 0.62, device=self.device)  # first-order VFD lag blend
        self.updraft_gain = torch.full((N,), 1.0, device=self.device)
        self.updraft_phase = torch.zeros(N, device=self.device)

        # Episode counters & tracking metrics
        self.step_count = torch.zeros(N, device=self.device, dtype=torch.long)
        self.settle_steps = torch.zeros(N, device=self.device, dtype=torch.long)
        self.prev_dist = torch.zeros(N, device=self.device)
        self.crane_kw = torch.zeros(N, device=self.device)
        self.ep_energy_kwh = torch.zeros(N, device=self.device)
        self.ep_regen_kwh = torch.zeros(N, device=self.device)
        self.ep_cost_krw = torch.zeros(N, device=self.device)
        self.ep_peak_crane_kw = torch.zeros(N, device=self.device)
        self.ep_peak_total_kw = torch.zeros(N, device=self.device)
        self.ep_peak_excess_kwh = torch.zeros(N, device=self.device)
        self.ep_peak_breach_steps = torch.zeros(N, device=self.device, dtype=torch.long)
        self.ep_max_sway_rad = torch.zeros(N, device=self.device)
        self.ep_min_clearance = torch.full((N,), 99.0, device=self.device)
        self.ep_collided = torch.zeros(N, device=self.device, dtype=torch.bool)
        self.ep_success = torch.zeros(N, device=self.device, dtype=torch.bool)
        self.ep_finish_step = torch.full((N,), self.max_steps, device=self.device, dtype=torch.long)

        self.reset()

    def _rand_uniform(self, n: int, lo: float, hi: float) -> torch.Tensor:
        return lo + (hi - lo) * torch.rand(n, device=self.device, generator=self.rng)

    def _payload_pos(
        self,
        x: torch.Tensor,
        y: torch.Tensor,
        L: torch.Tensor,
        tx: torch.Tensor,
        ty: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        ctx = torch.cos(tx)
        cty = torch.cos(ty)
        px = x + L * torch.sin(tx) * cty
        py = y + L * torch.sin(ty)
        pz = BRIDGE_Z - L * ctx * cty
        return px, py, pz

    def _obstacle_clearance(
        self, px: torch.Tensor, py: torch.Tensor, pz: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute exact 3D signed clearance (m) from coil sphere to nearest obstacle box,
        plus smooth lookahead cruise altitude over any obstacle ahead toward the target bay."""
        px_e = px.unsqueeze(1)
        py_e = py.unsqueeze(1)
        pz_e = pz.unsqueeze(1)

        xmin = self.obs_boxes[:, 0].unsqueeze(0)
        xmax = self.obs_boxes[:, 1].unsqueeze(0)
        ymin = self.obs_boxes[:, 2].unsqueeze(0)
        ymax = self.obs_boxes[:, 3].unsqueeze(0)
        ztop = self.obs_boxes[:, 4].unsqueeze(0)

        dx = torch.clamp(xmin - px_e, min=0.0) + torch.clamp(px_e - xmax, min=0.0)
        dy = torch.clamp(ymin - py_e, min=0.0) + torch.clamp(py_e - ymax, min=0.0)
        dz = torch.clamp(pz_e - ztop, min=0.0)

        out_dist = torch.sqrt(dx * dx + dy * dy + dz * dz + 1e-12)
        inside = (dx == 0.0) & (dy == 0.0) & (dz == 0.0)
        pen_x = torch.minimum(px_e - xmin, xmax - px_e)
        pen_y = torch.minimum(py_e - ymin, ymax - py_e)
        pen_z = ztop - pz_e
        in_depth = torch.minimum(torch.minimum(pen_x, pen_y), pen_z)

        sdf_box = torch.where(inside, -in_depth, out_dist)
        sdf_coil = sdf_box - COIL_RADIUS
        min_clear, _ = sdf_coil.min(dim=1)

        # Lookahead safe altitude: check obstacles along current -> goal corridor (at s=0.0..0.55)
        # Never zero out req_z while still horizontally over an obstacle!
        req_z = torch.zeros_like(px)
        for s in (0.0, 0.12, 0.26, 0.44):
            sx = (px + s * (self.gx - px)).unsqueeze(1)
            sy = (py + s * (self.gy - py)).unsqueeze(1)
            sdx = torch.clamp(xmin - sx, min=0.0) + torch.clamp(sx - xmax, min=0.0)
            sdy = torch.clamp(ymin - sy, min=0.0) + torch.clamp(sy - ymax, min=0.0)
            hd = torch.sqrt(sdx * sdx + sdy * sdy + 1e-12)
            # Full safety buffer directly over obstacle (hd <= 1.25m), smooth ramp down to 2.6m
            w = torch.clamp(1.0 - torch.clamp(hd - 1.20, min=0.0) / 1.50, min=0.0, max=1.0)
            req_z = torch.maximum(req_z, (w * (ztop + COIL_RADIUS + 0.95)).max(dim=1).values)
        return min_clear, req_z

    def reset(self, env_ids: Optional[torch.Tensor] = None) -> torch.Tensor:
        if env_ids is None:
            env_ids = torch.arange(self.num_envs, device=self.device)
        n = int(env_ids.shape[0])
        if n == 0:
            return self.get_obs()

        # Sample real Daewoo Steel factory state from the selected split
        prof_idx = torch.randint(0, self.num_profiles, (n,), device=self.device, generator=self.rng)
        base_kw = self.prof_base_kw[prof_idx]
        tou_krw = self.prof_tou[prof_idx]
        load_id = self.prof_load_id[prof_idx]

        # During training with energy_aware, oversample high-load factory states (35% peak boost)
        # so the policy sees abundant tight-headroom scenarios and masters peak shaving cleanly!
        if self.cfg.split == "train" and self.cfg.energy_aware:
            high_mask = (self.prof_base_kw >= self.cfg.boost_min_kw) & (self.prof_base_kw < self.cfg.boost_max_kw)
            high_indices = torch.nonzero(high_mask, as_tuple=False).squeeze(-1)
            if high_indices.numel() > 0:
                boost = torch.rand(n, device=self.device, generator=self.rng) < 0.35
                n_b = int(boost.sum().item())
                if n_b > 0:
                    hi_pick = high_indices[torch.randint(0, high_indices.numel(), (n_b,), device=self.device, generator=self.rng)]
                    base_kw[boost] = self.prof_base_kw[hi_pick]
                    tou_krw[boost] = self.prof_tou[hi_pick]
                    load_id[boost] = self.prof_load_id[hi_pick]

        self.base_kw[env_ids] = base_kw
        self.tou_krw[env_ids] = tou_krw
        self.load_id[env_ids] = load_id

        # Draw an assumed coil mass for the recorded Load_Type (Light: 6-12t, Medium: 11-18t, Max: 16-22t)
        u_m = torch.rand(n, device=self.device, generator=self.rng)
        mass = torch.where(
            load_id == 0,
            6_000.0 + 6_000.0 * u_m,
            torch.where(load_id == 1, 11_000.0 + 7_000.0 * u_m, 16_000.0 + 6_000.0 * u_m),
        )
        self.coil_mass[env_ids] = mass.clamp(COIL_MASS_MIN, COIL_MASS_MAX)

        # Sample cross-bay transfer (West bay <-> East bay, crossing central obstacle zone!)
        west_to_east = torch.rand(n, device=self.device, generator=self.rng) < 0.5
        sx_w = self._rand_uniform(n, 3.5, 8.5)
        sx_e = self._rand_uniform(n, 27.5, 32.5)
        sx = torch.where(west_to_east, sx_w, sx_e)
        gx = torch.where(west_to_east, sx_e, sx_w)
        sy = self._rand_uniform(n, 3.5, 18.5)
        gy = self._rand_uniform(n, 3.5, 18.5)
        sL = self._rand_uniform(n, 9.5, 10.6)  # pickup near floor (z = 3.4..4.5 m)
        gL = self._rand_uniform(n, 9.5, 10.6)  # target receiving stand (z = 3.4..4.5 m)

        self.x[env_ids] = sx
        self.y[env_ids] = sy
        self.L[env_ids] = sL
        self.gx[env_ids] = gx
        self.gy[env_ids] = gy
        self.gL[env_ids] = gL

        self.vx[env_ids] = 0.0
        self.vy[env_ids] = 0.0
        self.vL[env_ids] = 0.0
        self.ax_eff[env_ids] = 0.0
        self.ay_eff[env_ids] = 0.0
        self.aL_eff[env_ids] = 0.0
        self.prev_act[env_ids] = 0.0

        # Domain randomization (Sim-to-Real bridge)
        if self.cfg.domain_rand:
            self.tx[env_ids] = self._rand_uniform(n, -0.04, 0.04)  # ±2.3 deg initial lift-off sway
            self.ty[env_ids] = self._rand_uniform(n, -0.04, 0.04)
            self.wx[env_ids] = self._rand_uniform(n, -0.03, 0.03)
            self.wy[env_ids] = self._rand_uniform(n, -0.03, 0.03)
            self.sway_damp[env_ids] = SWAY_DAMPING * self._rand_uniform(n, 0.70, 1.35)
            self.rail_mu[env_ids] = 0.012 * self._rand_uniform(n, 0.75, 1.35)
            self.motor_alpha[env_ids] = self._rand_uniform(n, 0.48, 0.78)
            self.updraft_gain[env_ids] = self._rand_uniform(n, 0.6, 1.6)
            self.updraft_phase[env_ids] = self._rand_uniform(n, 0.0, 2.0 * math.pi)
        else:
            self.tx[env_ids] = 0.0
            self.ty[env_ids] = 0.0
            self.wx[env_ids] = 0.0
            self.wy[env_ids] = 0.0
            self.sway_damp[env_ids] = SWAY_DAMPING
            self.rail_mu[env_ids] = 0.012
            self.motor_alpha[env_ids] = 0.62
            self.updraft_gain[env_ids] = 0.0
            self.updraft_phase[env_ids] = 0.0

        # Reset episode accumulators
        self.step_count[env_ids] = 0
        self.settle_steps[env_ids] = 0
        self.crane_kw[env_ids] = AUX_POWER_KW
        self.ep_energy_kwh[env_ids] = 0.0
        self.ep_regen_kwh[env_ids] = 0.0
        self.ep_cost_krw[env_ids] = 0.0
        self.ep_peak_crane_kw[env_ids] = AUX_POWER_KW
        self.ep_peak_total_kw[env_ids] = base_kw + AUX_POWER_KW
        self.ep_peak_excess_kwh[env_ids] = 0.0
        self.ep_peak_breach_steps[env_ids] = 0
        self.ep_max_sway_rad[env_ids] = 0.0
        self.ep_min_clearance[env_ids] = 99.0
        self.ep_collided[env_ids] = False
        self.ep_success[env_ids] = False
        self.ep_finish_step[env_ids] = self.max_steps

        px, py, pz = self._payload_pos(self.x[env_ids], self.y[env_ids], self.L[env_ids], self.tx[env_ids], self.ty[env_ids])
        self.prev_dist[env_ids] = torch.sqrt((px - self.gx[env_ids]) ** 2 + (py - self.gy[env_ids]) ** 2 + 1e-8)

        return self.get_obs()

    def set_scenario(
        self,
        start_xyz: tuple[float, float, float],
        goal_xyz: tuple[float, float, float],
        coil_mass_kg: float,
        base_power_kw: float,
        tou_krw_kwh: float,
        load_id: int,
        init_sway_deg: tuple[float, float] = (1.5, -1.0),
        updraft_gain: float = 1.0,
    ) -> torch.Tensor:
        """Deterministically initialize all envs to a specific real-factory test scenario."""
        self.reset()
        self.x.fill_(start_xyz[0])
        self.y.fill_(start_xyz[1])
        self.L.fill_(BRIDGE_Z - start_xyz[2])
        self.gx.fill_(goal_xyz[0])
        self.gy.fill_(goal_xyz[1])
        self.gL.fill_(BRIDGE_Z - goal_xyz[2])
        self.coil_mass.fill_(coil_mass_kg)
        self.base_kw.fill_(base_power_kw)
        self.tou_krw.fill_(tou_krw_kwh)
        self.load_id.fill_(load_id)
        self.tx.fill_(math.radians(init_sway_deg[0]))
        self.ty.fill_(math.radians(init_sway_deg[1]))
        self.wx.zero_()
        self.wy.zero_()
        self.sway_damp.fill_(SWAY_DAMPING)
        self.rail_mu.fill_(0.012)
        self.motor_alpha.fill_(0.62)
        self.updraft_gain.fill_(updraft_gain)
        self.updraft_phase.fill_(0.4)
        self.ep_peak_total_kw.fill_(base_power_kw + AUX_POWER_KW)
        px, py, pz = self._payload_pos(self.x, self.y, self.L, self.tx, self.ty)
        self.prev_dist = torch.sqrt((px - self.gx) ** 2 + (py - self.gy) ** 2 + 1e-8)
        return self.get_obs()

    def _pendulum_deriv(
        self,
        tx: torch.Tensor,
        ty: torch.Tensor,
        wx: torch.Tensor,
        wy: torch.Tensor,
        L: torch.Tensor,
        vL: torch.Tensor,
        ax: torch.Tensor,
        ay: torch.Tensor,
        dx_dist: torch.Tensor,
        dy_dist: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        inv_L = 1.0 / L.clamp(min=1.5)
        dwx = (-GRAVITY * torch.sin(tx) - ax * torch.cos(tx) - 2.0 * vL * wx + dx_dist) * inv_L - self.sway_damp * wx
        dwy = (-GRAVITY * torch.sin(ty) - ay * torch.cos(ty) - 2.0 * vL * wy + dy_dist) * inv_L - self.sway_damp * wy
        return wx, wy, dwx, dwy

    def _compute_crane_power_kw(
        self,
        vx: torch.Tensor,
        vy: torch.Tensor,
        vL: torch.Tensor,
        ax: torch.Tensor,
        ay: torch.Tensor,
        aL: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Physics-based electrical power draw (kW) including VFD regenerative braking."""
        m_p = self.coil_mass
        m_bridge_tot = BRIDGE_MASS + TROLLEY_MASS + m_p
        m_trolley_tot = TROLLEY_MASS + m_p

        # Smooth sign for rolling resistance (avoids chattering at v=0)
        fric_x = self.rail_mu * m_bridge_tot * GRAVITY * torch.tanh(vx * 8.0)
        fric_y = (self.rail_mu * 1.15) * m_trolley_tot * GRAVITY * torch.tanh(vy * 8.0)

        px_mech = (m_bridge_tot * ax + fric_x) * vx
        py_mech = (m_trolley_tot * ay + fric_y) * vy

        # Hoist: upward velocity vz = -vL, upward accel az = -aL
        vz = -vL
        az = -aL
        f_hoist = m_p * (GRAVITY + az) + 1800.0 * torch.tanh(vz * 8.0)
        pz_mech = f_hoist * vz

        def mech_to_elec(pm: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
            pos = torch.clamp(pm, min=0.0) / MOTOR_EFF
            neg = torch.clamp(pm, max=0.0) * REGEN_EFF  # negative = power fed back
            return pos + neg, -neg

        ex, rx = mech_to_elec(px_mech)
        ey, ry = mech_to_elec(py_mech)
        ez, rz = mech_to_elec(pz_mech)

        total_kw = (ex + ey + ez) / 1000.0 + AUX_POWER_KW
        regen_kw = (rx + ry + rz) / 1000.0
        return total_kw.clamp(min=-45.0, max=420.0), regen_kw

    def get_obs(self) -> torch.Tensor:
        px, py, pz = self._payload_pos(self.x, self.y, self.L, self.tx, self.ty)
        gz = BRIDGE_Z - self.gL
        min_clear, req_z = self._obstacle_clearance(px, py, pz)

        # Horizontal vector to EAF center & Rolling Mill center (gives explicit spatial awareness)
        eaf_cx = 0.5 * (self.obs_boxes[0, 0] + self.obs_boxes[0, 1])
        eaf_cy = 0.5 * (self.obs_boxes[0, 2] + self.obs_boxes[0, 3])
        mill_cx = 0.5 * (self.obs_boxes[1, 0] + self.obs_boxes[1, 1])
        mill_cy = 0.5 * (self.obs_boxes[1, 2] + self.obs_boxes[1, 3])

        headroom_kw = (self.peak_cap_kw - self.base_kw) / 250.0
        time_rem = 1.0 - self.step_count.float() / float(self.max_steps)

        obs = torch.stack(
            [
                (self.x - 18.0) / 18.0,
                (self.y - 11.0) / 11.0,
                (self.L - 7.0) / 4.5,
                self.vx / MAX_VX,
                self.vy / MAX_VY,
                self.vL / MAX_VL,
                (self.gx - self.x) / 25.0,
                (self.gy - self.y) / 15.0,
                (self.gL - self.L) / 8.0,
                (self.gx - px) / 25.0,
                (self.gy - py) / 15.0,
                (gz - pz) / 8.0,
                self.tx / 0.35,
                self.ty / 0.35,
                self.wx / 0.60,
                self.wy / 0.60,
                self.prev_act[:, 0],
                self.prev_act[:, 1],
                self.prev_act[:, 2],
                torch.clamp(min_clear / 5.0, -1.0, 2.0),
                torch.clamp((req_z - pz) / 5.0, -2.0, 2.0),
                (eaf_cx - px) / 25.0,
                (mill_cx - px) / 25.0,
                (self.coil_mass - 14_000.0) / 8_000.0,
                torch.clamp(headroom_kw, -0.5, 2.5),
                (self.tou_krw - 150.0) / 80.0,
                self.crane_kw / 250.0,
                time_rem,
            ],
            dim=-1,
        )
        return obs

    def step(
        self, actions: torch.Tensor, auto_reset: bool = True
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, dict[str, torch.Tensor]]:
        act = actions.clamp(-1.0, 1.0)
        cmd_ax = act[:, 0] * MAX_AX
        cmd_ay = act[:, 1] * MAX_AY
        cmd_aL = act[:, 2] * MAX_AL

        # First-order VFD inverter lag
        alpha = self.motor_alpha
        self.ax_eff = (1.0 - alpha) * self.ax_eff + alpha * cmd_ax
        self.ay_eff = (1.0 - alpha) * self.ay_eff + alpha * cmd_ay
        self.aL_eff = (1.0 - alpha) * self.aL_eff + alpha * cmd_aL

        # RK4 integration over physics substeps
        t_sec = self.step_count.float() * self.dt
        for s in range(self.cfg.substeps):
            h = self.sub_dt
            # Enforce physical boundary clamps on effective acceleration & velocity
            vx_next = (self.vx + self.ax_eff * h).clamp(-MAX_VX, MAX_VX)
            vy_next = (self.vy + self.ay_eff * h).clamp(-MAX_VY, MAX_VY)
            vL_next = (self.vL + self.aL_eff * h).clamp(-MAX_VL, MAX_VL)

            x_next = (self.x + 0.5 * (self.vx + vx_next) * h).clamp(1.5, HALL_X - 1.5)
            y_next = (self.y + 0.5 * (self.vy + vy_next) * h).clamp(1.5, HALL_Y - 1.5)
            L_next = (self.L + 0.5 * (self.vL + vL_next) * h).clamp(CABLE_MIN, CABLE_MAX)

            # True realized accelerations (respecting velocity/position limits!)
            vx_real = (x_next - self.x) / h
            vy_real = (y_next - self.y) / h
            vL_real = (L_next - self.L) / h
            ax_real = (vx_real - self.vx) / h
            ay_real = (vy_real - self.vy) / h
            aL_real = (vL_real - self.vL) / h

            # Thermal updraft disturbance when passing over hot Electric Arc Furnace (EAF)
            in_eaf = (
                (self.x >= self.eaf_box[0] - 1.5)
                & (self.x <= self.eaf_box[1] + 1.5)
                & (self.y >= self.eaf_box[2] - 1.5)
                & (self.y <= self.eaf_box[3] + 1.5)
            ).float()
            ts = t_sec + s * h
            dx_dist = in_eaf * self.updraft_gain * 0.42 * torch.sin(2.4 * ts + self.updraft_phase)
            dy_dist = in_eaf * self.updraft_gain * 0.38 * torch.cos(1.9 * ts + 1.3 * self.updraft_phase)

            L_mid = 0.5 * (self.L + L_next)
            vL_mid = 0.5 * (self.vL + vL_real)

            # RK4 for coupled spherical pendulum sway
            k1_tx, k1_ty, k1_wx, k1_wy = self._pendulum_deriv(
                self.tx, self.ty, self.wx, self.wy, self.L, self.vL, ax_real, ay_real, dx_dist, dy_dist
            )
            k2_tx, k2_ty, k2_wx, k2_wy = self._pendulum_deriv(
                self.tx + 0.5 * h * k1_tx,
                self.ty + 0.5 * h * k1_ty,
                self.wx + 0.5 * h * k1_wx,
                self.wy + 0.5 * h * k1_wy,
                L_mid, vL_mid, ax_real, ay_real, dx_dist, dy_dist,
            )
            k3_tx, k3_ty, k3_wx, k3_wy = self._pendulum_deriv(
                self.tx + 0.5 * h * k2_tx,
                self.ty + 0.5 * h * k2_ty,
                self.wx + 0.5 * h * k2_wx,
                self.wy + 0.5 * h * k2_wy,
                L_mid, vL_mid, ax_real, ay_real, dx_dist, dy_dist,
            )
            k4_tx, k4_ty, k4_wx, k4_wy = self._pendulum_deriv(
                self.tx + h * k3_tx,
                self.ty + h * k3_ty,
                self.wx + h * k3_wx,
                self.wy + h * k3_wy,
                L_next, vL_real, ax_real, ay_real, dx_dist, dy_dist,
            )

            self.tx = (self.tx + (h / 6.0) * (k1_tx + 2.0 * k2_tx + 2.0 * k3_tx + k4_tx)).clamp(-0.75, 0.75)
            self.ty = (self.ty + (h / 6.0) * (k1_ty + 2.0 * k2_ty + 2.0 * k3_ty + k4_ty)).clamp(-0.75, 0.75)
            self.wx = (self.wx + (h / 6.0) * (k1_wx + 2.0 * k2_wx + 2.0 * k3_wx + k4_wx)).clamp(-2.5, 2.5)
            self.wy = (self.wy + (h / 6.0) * (k1_wy + 2.0 * k2_wy + 2.0 * k3_wy + k4_wy)).clamp(-2.5, 2.5)

            self.x = x_next
            self.y = y_next
            self.L = L_next
            self.vx = vx_real
            self.vy = vy_real
            self.vL = vL_real

        self.step_count += 1

        # Electrical power & factory grid coupling
        crane_kw, regen_kw = self._compute_crane_power_kw(self.vx, self.vy, self.vL, ax_real, ay_real, aL_real)
        self.crane_kw = crane_kw
        total_kw = self.base_kw + crane_kw
        peak_excess_kw = torch.clamp(total_kw - self.peak_cap_kw, min=0.0)

        dt_hr = self.dt / 3600.0
        net_step_kwh = crane_kw * dt_hr
        self.ep_energy_kwh += net_step_kwh
        self.ep_regen_kwh += regen_kw * dt_hr
        # Net electricity cost (crediting regen at grid tariff)
        self.ep_cost_krw += torch.clamp(net_step_kwh, min=0.0) * self.tou_krw
        self.ep_peak_crane_kw = torch.maximum(self.ep_peak_crane_kw, crane_kw)
        self.ep_peak_total_kw = torch.maximum(self.ep_peak_total_kw, total_kw)
        self.ep_peak_excess_kwh += peak_excess_kw * dt_hr
        over_cap = peak_excess_kw > 1.0
        self.ep_peak_breach_steps += over_cap.long()
        first_over = over_cap & (self.ep_peak_breach_steps == 1)

        # Payload kinematics & obstacle clearance
        px, py, pz = self._payload_pos(self.x, self.y, self.L, self.tx, self.ty)
        gz = BRIDGE_Z - self.gL
        dist_3d = torch.sqrt((px - self.gx) ** 2 + (py - self.gy) ** 2 + (pz - gz) ** 2 + 1e-8)
        dist_xy = torch.sqrt((px - self.gx) ** 2 + (py - self.gy) ** 2 + 1e-8)
        sway_rad = torch.sqrt(self.tx * self.tx + self.ty * self.ty + 1e-10)
        sway_vel = torch.sqrt(self.wx * self.wx + self.wy * self.wy + 1e-10)
        cart_speed = torch.sqrt(self.vx * self.vx + self.vy * self.vy + self.vL * self.vL + 1e-10)

        min_clear, req_z = self._obstacle_clearance(px, py, pz)
        self.ep_max_sway_rad = torch.maximum(self.ep_max_sway_rad, sway_rad)
        self.ep_min_clearance = torch.minimum(self.ep_min_clearance, min_clear)

        collided_now = min_clear < 0.0
        self.ep_collided |= collided_now

        # Precision dead-stop goal criterion (within 0.60m, sway < 1.5 deg, slow speed, held for 8 steps = 0.4s)
        in_goal = (dist_3d < 0.60) & (sway_rad < 0.0262) & (cart_speed < 0.35) & (~self.ep_collided)
        self.settle_steps = torch.where(in_goal, self.settle_steps + 1, torch.zeros_like(self.settle_steps))
        reached = self.settle_steps >= 8
        newly_succeeded = reached & (~self.ep_success)
        self.ep_success |= reached
        self.ep_finish_step = torch.where(newly_succeeded, self.step_count, self.ep_finish_step)

        # --- REWARD DESIGN (Zero-Hover-Exploit, Zero-Vanishing-Gradient, Peak-Shaving DRL) ---
        # Every non-telescoping per-step term is strictly <= 0 so hovering near the target can
        # NEVER beat finishing cleanly and collecting the terminal dead-stop bonus!
        progress_xy = (self.prev_dist - dist_xy).clamp(-0.6, 0.6)
        self.prev_dist = dist_xy

        # Desired smooth 3D corridor altitude: clears ahead obstacles cleanly, then descends to gz
        z_des = torch.maximum(gz, req_z)
        z_err = (pz - z_des).abs()
        near_goal_w = torch.clamp(1.0 - dist_xy / 4.0, min=0.0, max=1.0)

        # 1) Strong telescoping XY progress (12x > sway cost so full 3.2 m/s ALWAYS beats crawling
        #    when factory headroom allows!) + non-positive corridor & dead-stop funnel
        r_prog = 12.0 * progress_xy - 0.35 * z_err
        r_settle = -near_goal_w * (0.85 * dist_3d + 0.35 * cart_speed)

        # 2) Anti-sway shaping (balanced so smooth 5-6 deg fast arcs beat slow 2 deg crawls,
        #    while still driving <1.5 deg dead-stop landing at target!)
        sway_w = 0.8 + 2.2 * near_goal_w
        r_sway = -sway_w * (1.1 * sway_rad + 0.35 * sway_vel).clamp(max=1.5)

        # 3) Physical obstacle clearance buffer & hard collision penalty (strictly <= 0)
        near_obs = torch.clamp(0.90 - min_clear, min=0.0)
        r_obs = -8.0 * (near_obs * near_obs) - 40.0 * collided_now.float() - 2.5 * self.ep_collided.float()

        # 4) Action smoothness / jerk regularization (strictly <= 0)
        jerk = ((act - self.prev_act) ** 2).sum(dim=-1)
        r_smooth = -0.02 * jerk

        # 5) Clear negative time cost (strongly rewards cutting 30s L-path down to ~18-21s!)
        r_time = -0.55

        # 6) Real Daewoo Steel Factory Energy + Peak-Demand Cap Shaving (strictly <= 0)
        if self.cfg.energy_aware:
            tou_norm = self.tou_krw / 150.0
            r_energy = -0.0005 * torch.clamp(crane_kw, min=0.0) * tou_norm
            excess_norm = peak_excess_kw / 15.0
            r_peak = -(4.0 * excess_norm + 5.0 * (excess_norm * excess_norm)).clamp(max=22.0)
            margin_warn = torch.clamp((total_kw - (self.peak_cap_kw - 28.0)) / 28.0, min=0.0, max=1.0)
            r_peak = r_peak - self.cfg.margin_warn_coef * margin_warn * (crane_kw > 15.0).float() - self.cfg.first_breach_penalty * first_over.float()
        else:
            r_energy = 0.0
            r_peak = 0.0

        # 7) Precision dead-stop landing bonus + clear timeout penalty (prevents ever slowing to timeout!)
        timeout = self.step_count >= self.max_steps
        r_goal = 260.0 * reached.float() + 0.8 * in_goal.float() - self.cfg.timeout_penalty * (timeout & (~reached)).float()

        reward = r_prog + r_settle + r_sway + r_obs + r_smooth + r_time + r_energy + r_peak + r_goal
        self.prev_act = act

        # Terminate ONLY on precision goal completion or episode timeout (NEVER on collision)
        done = reached | timeout

        # Snapshot terminal info BEFORE auto-reset
        info = {
            "px": px,
            "py": py,
            "pz": pz,
            "dist_3d": dist_3d,
            "sway_deg": torch.rad2deg(sway_rad),
            "crane_kw": crane_kw,
            "total_kw": total_kw,
            "regen_kw": regen_kw,
            "peak_excess_kw": peak_excess_kw,
            "min_clear": min_clear,
            "reached": reached,
            "collided": collided_now,
            "timeout": timeout,
        }

        if auto_reset and done.any():
            done_ids = torch.nonzero(done, as_tuple=False).squeeze(-1)
            info["done_success"] = self.ep_success[done_ids].float().mean()
            info["done_collision"] = self.ep_collided[done_ids].float().mean()
            info["done_steps"] = self.ep_finish_step[done_ids].float().mean()
            info["done_max_sway_deg"] = torch.rad2deg(self.ep_max_sway_rad[done_ids]).mean()
            info["done_energy_kwh"] = self.ep_energy_kwh[done_ids].mean()
            info["done_peak_total_kw"] = self.ep_peak_total_kw[done_ids].mean()
            info["done_breach_rate"] = (self.ep_peak_breach_steps[done_ids] > 0).float().mean()
            self.reset(done_ids)

        return self.get_obs(), reward, done, info
