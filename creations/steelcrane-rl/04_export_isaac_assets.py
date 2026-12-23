"""Step 4: Export OpenUSD (.usda), URDF (.urdf), and Isaac Lab DirectRLEnv adapter.

Ensures direct interoperability between our PyTorch GPU-vectorized crane simulator
(trained on pknu-gpu RTX 6000 Ada) and NVIDIA Omniverse Isaac Sim / Isaac Lab.
"""

from __future__ import annotations

from pathlib import Path

from config import (
    BRIDGE_MASS,
    BRIDGE_Z,
    CABLE_MAX,
    CABLE_MIN,
    COIL_LENGTH,
    COIL_RADIUS,
    HALL_X,
    HALL_Y,
    ISAAC_DIR,
    MAX_VL,
    MAX_VX,
    MAX_VY,
    OBSTACLES,
    TROLLEY_MASS,
)


def hex_to_rgb(h: str) -> tuple[float, float, float]:
    h = h.lstrip("#")
    return tuple(round(int(h[i : i + 2], 16) / 255.0, 3) for i in (0, 2, 4))


def write_openusd_scene(path: Path) -> None:
    obs_prims = []
    for obs in OBSTACLES:
        cx = 0.5 * (obs["x_min"] + obs["x_max"])
        cy = 0.5 * (obs["y_min"] + obs["y_max"])
        cz = 0.5 * obs["z_top"]
        sx = obs["x_max"] - obs["x_min"]
        sy = obs["y_max"] - obs["y_min"]
        sz = obs["z_top"]
        r, g, b = hex_to_rgb(obs["color"])
        prim_name = obs["id"]
        obs_prims.append(
            f"""        def Cube "{prim_name}"
        {{
            double size = 1.0
            double3 xformOp:translate = ({cx:.2f}, {cy:.2f}, {cz:.2f})
            double3 xformOp:scale = ({sx:.2f}, {sy:.2f}, {sz:.2f})
            uniform token[] xformOpOrder = ["xformOp:translate", "xformOp:scale"]
            color3f[] primvars:displayColor = [({r}, {g}, {b})]
        }}"""
        )

    usda = f"""#usda 1.0
(
    defaultPrim = "SteelworksHall"
    doc = "SteelCrane-IsaacRL — Calibrated on UCI #851 DAEWOO Steel Co. Ltd (Gwangyang, South Korea)"
    metersPerUnit = 1.0
    upAxis = "Z"
)

def Xform "SteelworksHall"
{{
    def DistantLight "HallOverheadLight"
    {{
        float inputs:intensity = 3500
        float3 xformOp:rotateXYZ = (35, 20, 0)
        uniform token[] xformOpOrder = ["xformOp:rotateXYZ"]
    }}

    def Cube "FactoryFloor"
    {{
        double size = 1.0
        double3 xformOp:translate = ({HALL_X/2:.2f}, {HALL_Y/2:.2f}, -0.15)
        double3 xformOp:scale = ({HALL_X:.2f}, {HALL_Y:.2f}, 0.30)
        uniform token[] xformOpOrder = ["xformOp:translate", "xformOp:scale"]
        color3f[] primvars:displayColor = [(0.14, 0.16, 0.20)]
    }}

    def Cube "RailBeamSouth"
    {{
        double size = 1.0
        double3 xformOp:translate = ({HALL_X/2:.2f}, 0.35, {BRIDGE_Z:.2f})
        double3 xformOp:scale = ({HALL_X:.2f}, 0.50, 0.70)
        uniform token[] xformOpOrder = ["xformOp:translate", "xformOp:scale"]
        color3f[] primvars:displayColor = [(0.32, 0.36, 0.42)]
    }}

    def Cube "RailBeamNorth"
    {{
        double size = 1.0
        double3 xformOp:translate = ({HALL_X/2:.2f}, {HALL_Y - 0.35:.2f}, {BRIDGE_Z:.2f})
        double3 xformOp:scale = ({HALL_X:.2f}, 0.50, 0.70)
        uniform token[] xformOpOrder = ["xformOp:translate", "xformOp:scale"]
        color3f[] primvars:displayColor = [(0.32, 0.36, 0.42)]
    }}

    def Xform "Obstacles"
    {{
{chr(10).join(obs_prims)}
    }}

    def Xform "OverheadBridgeCrane"
    {{
        double3 xformOp:translate = (6.0, 0.0, 0.0)
        uniform token[] xformOpOrder = ["xformOp:translate"]

        def Cube "BridgeGirder"
        {{
            double size = 1.0
            double3 xformOp:translate = (0.0, {HALL_Y/2:.2f}, {BRIDGE_Z:.2f})
            double3 xformOp:scale = (1.35, {HALL_Y:.2f}, 1.05)
            uniform token[] xformOpOrder = ["xformOp:translate", "xformOp:scale"]
            color3f[] primvars:displayColor = [(0.96, 0.72, 0.08)]
        }}

        def Xform "Trolley"
        {{
            double3 xformOp:translate = (0.0, 8.0, {BRIDGE_Z - 0.65:.2f})
            uniform token[] xformOpOrder = ["xformOp:translate"]

            def Cube "TrolleyCarriage"
            {{
                double size = 1.0
                double3 xformOp:scale = (2.2, 2.0, 0.85)
                uniform token[] xformOpOrder = ["xformOp:scale"]
                color3f[] primvars:displayColor = [(0.18, 0.22, 0.28)]
            }}

            def Cylinder "HoistCable"
            {{
                double radius = 0.07
                double height = 9.5
                uniform token axis = "Z"
                double3 xformOp:translate = (0.0, 0.0, -4.75)
                uniform token[] xformOpOrder = ["xformOp:translate"]
                color3f[] primvars:displayColor = [(0.75, 0.78, 0.82)]
            }}

            def Cylinder "HotSteelCoil"
            {{
                double radius = {COIL_RADIUS:.2f}
                double height = {COIL_LENGTH:.2f}
                uniform token axis = "Y"
                double3 xformOp:translate = (0.0, 0.0, -9.8)
                uniform token[] xformOpOrder = ["xformOp:translate"]
                color3f[] primvars:displayColor = [(0.98, 0.42, 0.14)]
            }}
        }}
    }}
}}
"""
    path.write_text(usda, encoding="utf-8")


def write_urdf(path: Path) -> None:
    urdf = f"""<?xml version="1.0"?>
<robot name="steelworks_overhead_crane">
  <link name="world"/>

  <link name="bridge_girder">
    <inertial>
      <mass value="{BRIDGE_MASS:.1f}"/>
      <origin xyz="0 {HALL_Y/2:.2f} {BRIDGE_Z:.2f}"/>
      <inertia ixx="120000" ixy="0" ixz="0" iyy="85000" iyz="0" izz="140000"/>
    </inertial>
    <visual>
      <origin xyz="0 {HALL_Y/2:.2f} {BRIDGE_Z:.2f}"/>
      <geometry><box size="1.35 {HALL_Y:.2f} 1.05"/></geometry>
    </visual>
  </link>

  <joint name="bridge_x" type="prismatic">
    <parent link="world"/>
    <child link="bridge_girder"/>
    <axis xyz="1 0 0"/>
    <limit lower="1.5" upper="{HALL_X - 1.5:.1f}" effort="220000" velocity="{MAX_VX:.2f}"/>
  </joint>

  <link name="trolley_carriage">
    <inertial>
      <mass value="{TROLLEY_MASS:.1f}"/>
      <origin xyz="0 0 {BRIDGE_Z - 0.65:.2f}"/>
      <inertia ixx="4200" ixy="0" ixz="0" iyy="4200" iyz="0" izz="6000"/>
    </inertial>
    <visual>
      <origin xyz="0 0 {BRIDGE_Z - 0.65:.2f}"/>
      <geometry><box size="2.2 2.0 0.85"/></geometry>
    </visual>
  </link>

  <joint name="trolley_y" type="prismatic">
    <parent link="bridge_girder"/>
    <child link="trolley_carriage"/>
    <axis xyz="0 1 0"/>
    <limit lower="1.5" upper="{HALL_Y - 1.5:.1f}" effort="95000" velocity="{MAX_VY:.2f}"/>
  </joint>

  <link name="sway_gimbal_x">
    <inertial><mass value="50.0"/><inertia ixx="1" ixy="0" ixz="0" iyy="1" iyz="0" izz="1"/></inertial>
  </link>

  <joint name="sway_theta_x" type="revolute">
    <parent link="trolley_carriage"/>
    <child link="sway_gimbal_x"/>
    <origin xyz="0 0 {BRIDGE_Z - 0.9:.2f}"/>
    <axis xyz="0 1 0"/>
    <limit lower="-0.75" upper="0.75" effort="0" velocity="2.5"/>
    <dynamics damping="180.0"/>
  </joint>

  <link name="sway_gimbal_y">
    <inertial><mass value="50.0"/><inertia ixx="1" ixy="0" ixz="0" iyy="1" iyz="0" izz="1"/></inertial>
  </link>

  <joint name="sway_theta_y" type="revolute">
    <parent link="sway_gimbal_x"/>
    <child link="sway_gimbal_y"/>
    <axis xyz="1 0 0"/>
    <limit lower="-0.75" upper="0.75" effort="0" velocity="2.5"/>
    <dynamics damping="180.0"/>
  </joint>

  <link name="steel_coil_payload">
    <inertial>
      <mass value="16000.0"/>
      <inertia ixx="11000" ixy="0" ixz="0" iyy="8800" iyz="0" izz="11000"/>
    </inertial>
    <visual>
      <origin rpy="1.5708 0 0"/>
      <geometry><cylinder radius="{COIL_RADIUS:.2f}" length="{COIL_LENGTH:.2f}"/></geometry>
    </visual>
    <collision>
      <geometry><sphere radius="{COIL_RADIUS:.2f}"/></geometry>
    </collision>
  </link>

  <joint name="hoist_cable_L" type="prismatic">
    <parent link="sway_gimbal_y"/>
    <child link="steel_coil_payload"/>
    <axis xyz="0 0 -1"/>
    <limit lower="{CABLE_MIN:.2f}" upper="{CABLE_MAX:.2f}" effort="320000" velocity="{MAX_VL:.2f}"/>
  </joint>
</robot>
"""
    path.write_text(urdf, encoding="utf-8")


def write_isaaclab_adapter(path: Path) -> None:
    code = '''"""NVIDIA Isaac Lab DirectRLEnv Adapter for SteelCrane-IsaacRL.

Drop-in wrapper showing how the trained SteelCrane-PPO checkpoint (`ppo_eco_safe_best.pt`)
and calibrated Daewoo Steel factory telemetry attach to NVIDIA Isaac Lab (PhysX 5 GPU).
Requires an Isaac Sim / Isaac Lab workstation (`omni.isaac.lab` or `isaaclab`).
"""

from __future__ import annotations

import torch


def load_trained_steelcrane_policy(checkpoint_path: str, device: str = "cuda:0"):
    """Load the pknu-gpu trained Residual Actor-Critic policy for Isaac Sim inference."""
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
'''
    path.write_text(code, encoding="utf-8")


def main() -> None:
    ISAAC_DIR.mkdir(parents=True, exist_ok=True)
    usd_path = ISAAC_DIR / "steel_crane_bay.usda"
    urdf_path = ISAAC_DIR / "gantry_crane.urdf"
    adapter_path = ISAAC_DIR / "isaaclab_steelcrane_env.py"

    write_openusd_scene(usd_path)
    write_urdf(urdf_path)
    write_isaaclab_adapter(adapter_path)

    print(f"Exported OpenUSD scene  : {usd_path} ({usd_path.stat().st_size} bytes)")
    print(f"Exported Crane URDF     : {urdf_path} ({urdf_path.stat().st_size} bytes)")
    print(f"Exported IsaacLab bridge: {adapter_path} ({adapter_path.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
