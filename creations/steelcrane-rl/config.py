"""Shared physical, factory, and economic constants for SteelCrane-IsaacRL."""

from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parent
DATA_RAW = PROJECT_DIR / "data" / "raw" / "Steel_industry_data.csv"
DATA_PROC_DIR = PROJECT_DIR / "data" / "processed"
OUTPUTS_DIR = PROJECT_DIR / "outputs"
ANIM_DIR = PROJECT_DIR / "animations"
ISAAC_DIR = PROJECT_DIR / "isaac_export"

# --- Steelworks Hall Geometry (meters) ---
HALL_X = 36.0       # Bridge span travel [0, 36] m
HALL_Y = 22.0       # Trolley cross travel [0, 22] m
BRIDGE_Z = 14.0     # Overhead girder elevation (m)
CABLE_MIN = 2.5     # Shortest cable (payload top clearance -> z_p = 11.5 m)
CABLE_MAX = 11.5    # Longest cable (floor pickup -> z_p = 2.5 m)
COIL_RADIUS = 1.05  # Hot-rolled steel coil radius (m)
COIL_LENGTH = 1.65  # Steel coil width (m)

# --- 3D Steelworks Obstacles: [x_min, x_max, y_min, y_max, z_top, name] ---
# Placed across the central steelworks bay between West pickup (x~3.5-8.5) and East delivery (x~27.5-32.5)
OBSTACLES = [
    {
        "id": "eaf_furnace",
        "name": "Electric Arc Furnace (EAF)",
        "name_kr": "전기로 (EAF) 안전구역",
        "x_min": 12.0, "x_max": 18.0,
        "y_min": 3.0,  "y_max": 11.0,
        "z_top": 7.4,
        "color": "#ff5722",
        "updraft": True,
    },
    {
        "id": "rolling_mill",
        "name": "Hot Strip Rolling Mill",
        "name_kr": "열간압연기 (Rolling Mill)",
        "x_min": 19.5, "x_max": 25.5,
        "y_min": 10.5, "y_max": 19.0,
        "z_top": 6.2,
        "color": "#3b82f6",
        "updraft": False,
    },
    {
        "id": "coil_rack",
        "name": "Intermediate Coil Buffer Stack",
        "name_kr": "중간 코일 적재대",
        "x_min": 12.5, "x_max": 17.5,
        "y_min": 14.0, "y_max": 20.0,
        "z_top": 5.4,
        "color": "#eab308",
        "updraft": False,
    },
]

# --- Crane Physical Parameters (Heavy 22t Industrial Steelworks Bridge Crane) ---
GRAVITY = 9.81
BRIDGE_MASS = 38_000.0   # kg (bridge girder + drives)
TROLLEY_MASS = 7_500.0   # kg (trolley carriage + hoist drum)
MAX_VX = 3.2             # m/s bridge max speed (192 m/min modern coil crane)
MAX_VY = 2.4             # m/s trolley max speed
MAX_VL = 1.0             # m/s hoist cable max speed (60 m/min high-speed hoist)
MAX_AX = 1.40            # m/s^2 bridge max accel
MAX_AY = 1.40            # m/s^2 trolley max accel
MAX_AL = 0.75            # m/s^2 hoist max accel
SWAY_DAMPING = 0.045     # natural aerodynamic/wire rope angular damping (1/s)
MOTOR_EFF = 0.85         # motor + gearbox electrical efficiency
REGEN_EFF = 0.62         # VFD regenerative braking energy recovery efficiency
AUX_POWER_KW = 6.5       # crane cabin, PLC, brakes, cooling fan standby power (kW)

# --- Simulation Timing ---
SIM_DT = 0.05            # Control step = 50 ms (20 Hz real PLC/VFD rate)
SUBSTEPS = 1             # Single RK4 step at 50 ms (truncation error < 2e-6 for 4.5s pendulum period)
MAX_STEPS = 680          # 34.0 seconds max episode horizon

# --- Payload Mass Range (22-ton class steel coil overhead crane) ---
COIL_MASS_MIN = 6_000.0   # kg (Light coil)
COIL_MASS_MAX = 22_000.0  # kg (Heavy hot-rolled steel coil)
PLANT_PEAK_CAP_KW = 500.0 # Factory KEPCO peak-shaving contract cap (Train P95=403.4 kW + ~97 kW headroom)

# --- KEPCO Industrial High-Voltage (산업용(을) 고압A 선택II) Tariff (KRW) ---
KEPCO_TOU_KRW = {
    "off_peak": 96.2,     # 경부하 (23:00-09:00 & weekends)
    "mid_peak": 148.5,    # 중간부하 (09-10, 12-13, 17-23 weekdays)
    "on_peak": 232.8,     # 최대부하 (10-12, 13-17 weekdays)
}
KEPCO_DEMAND_CHARGE_KRW_PER_KW_MONTH = 8_320.0  # 기본요금 피크연동제 (원/kW·월)

# --- Factory Fleet Economics ---
CRANES_IN_PLANT = 4          # Typical 4-bay steel coil factory (Gwangyang scale)
TRANSFERS_PER_CRANE_DAY = 96 # ~4 transfers/hour * 24h continuous steelworks
OPERATING_DAYS_YEAR = 330
RETROFIT_COST_KRW_PER_CRANE = 38_000_000  # PLC/VFD edge AI gateway + IMU sway sensor + commissioning
