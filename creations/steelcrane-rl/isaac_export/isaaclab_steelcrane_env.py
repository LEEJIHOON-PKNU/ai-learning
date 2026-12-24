"""Helpers for bringing SteelCrane-IsaacRL into NVIDIA Isaac Lab.

A checkpoint loader, and the mapping between the joints in `gantry_crane.urdf` and the state of our own
PyTorch simulator. This is not an Isaac Lab environment: training and evaluation use `steel_crane_env.py`.
"""

from __future__ import annotations

import torch


def load_trained_steelcrane_policy(checkpoint_path: str, device: str = "cuda:0"):
    """Load a trained actor-critic policy from a checkpoint."""
    from controllers import CraneActorCritic

    ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)
    policy = CraneActorCritic(
        obs_dim=28, act_dim=3, width=ckpt["width"], depth=ckpt["depth"]
    ).to(device)
    policy.load_state_dict(ckpt["state_dict"])
    policy.eval()
    return policy


def build_isaaclab_joint_mapping() -> dict[str, str]:
    """1-to-1 DOF correspondence between URDF (`gantry_crane.urdf`) and GPU physics state."""
    return {
        "bridge_x": "x (m), vx (m/s), u_x in [-1, 1] -> +-1.40 m/s^2",
        "trolley_y": "y (m), vy (m/s), u_y in [-1, 1] -> +-1.40 m/s^2",
        "sway_theta_x": "theta_x (rad), omega_x (rad/s) [passive spherical gimbal]",
        "sway_theta_y": "theta_y (rad), omega_y (rad/s) [passive spherical gimbal]",
        "hoist_cable_L": "L (m), vL (m/s), u_L in [-1, 1] -> +-0.75 m/s^2",
    }
