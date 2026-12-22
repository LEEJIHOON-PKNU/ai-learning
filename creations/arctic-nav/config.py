"""Configuration and domain constants for ArcticNav-Busan.

Defines paths, NOAA OISST v2.1 high-resolution (0.25 deg) spatial grids,
temporal splits, port coordinates, Northern Sea Route (NSR) waypoints,
chokepoint bounding boxes, ship ice-class parameters, and 2026 Panstar Acro
pilot voyage metadata.
"""

from pathlib import Path
from typing import Dict, List, Tuple

# ---------------------------------------------------------------------------
# Project & Data Paths
# ---------------------------------------------------------------------------
PROJECT_DIR = Path(r"C:\ocean-ai\work\creations\arctic-nav")
DATA_DIR = PROJECT_DIR / "data"
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"

LSMASK_PATH = RAW_DIR / "lsmask.oisst.nc"
ARCTIC_ML_PATH = PROCESSED_DIR / "arctic_ml.npz"
ROUTING_GRID_PATH = PROCESSED_DIR / "routing_grid.npz"
DATASET_META_PATH = PROCESSED_DIR / "dataset_meta.json"
SST_COMPARISON_PATH = PROCESSED_DIR / "sst_comparison.json"

# ---------------------------------------------------------------------------
# NOAA PSL THREDDS OISST v2.1 High-Res (0.25 deg) Endpoints
# ---------------------------------------------------------------------------
THREDDS_CATALOG_URL = (
    "https://psl.noaa.gov/thredds/catalog/Datasets/noaa.oisst.v2.highres/catalog.xml"
)
OPENDAP_BASE_URL = (
    "https://psl.noaa.gov/thredds/dodsC/Datasets/noaa.oisst.v2.highres/"
)
FILESERVER_BASE_URL = (
    "https://psl.noaa.gov/thredds/fileServer/Datasets/noaa.oisst.v2.highres/"
)
NCSS_BASE_URL = (
    "https://psl.noaa.gov/thredds/ncss/grid/Datasets/noaa.oisst.v2.highres/"
)

# ---------------------------------------------------------------------------
# Temporal Range & Leak-Free Splits (26 full years: 2001-2026)
# ---------------------------------------------------------------------------
START_YEAR = 2001
END_YEAR = 2026

TRAIN_START_YEAR = 2001
TRAIN_END_YEAR = 2022  # 22 full years; DOY climatology computed strictly here
VAL_YEARS = (2023, 2024)
TEST_2025_YEAR = 2025
TEST_2026_YEAR = 2026

# ---------------------------------------------------------------------------
# Spatial Grid Specifications (0..360 deg E, zero Bering wraparound)
# ---------------------------------------------------------------------------
GRID_RES_DEG = 0.25

# Routing Grid (Full NSR Domain: Busan to Rotterdam)
ROUTE_LAT_MIN = 34.0
ROUTE_LAT_MAX = 82.0
ROUTE_LON_MIN = 0.0
ROUTE_LON_MAX = 196.0
ROUTE_H = 192  # lat centers: 34.125 .. 81.875
ROUTE_W = 784  # lon centers:  0.125 .. 195.875

# Arctic ML Grid (Sea Ice + SST Prediction; both dims divisible by 16 for U-Net)
ML_LAT_MIN = 58.0
ML_LAT_MAX = 82.0
ML_LON_MIN = 12.0
ML_LON_MAX = 196.0
ML_H = 96   # 16 * 6;  lat centers: 58.125 .. 81.875
ML_W = 736  # 16 * 46; lon centers: 12.125 .. 195.875

# Exact embedding offsets of ML grid inside Routing grid
ML_LAT_OFFSET = 96  # lat_route[96:192] == lat_ml
ML_LON_OFFSET = 48  # lon_route[48:784] == lon_ml

# Strait cells manually opened in ocean_mask_route: list of (row, col) tuples.
# Verified on NOAA lsmask.oisst.nc: Korea Strait, Tsugaru Strait, Soya Strait,
# Bering Strait, Long Strait, Sannikov Strait, Dmitri Laptev Strait,
# Vilkitsky Strait, and Kara Gate are ALL naturally open in 4- and 8-connected
# BFS at 0.25 deg resolution. No cells needed manual opening.
OPENED_STRAIT_CELLS: List[Tuple[int, int]] = []

# ---------------------------------------------------------------------------
# Port Coordinates (lat_deg_N, lon_deg_E in 0..360 convention)
# ---------------------------------------------------------------------------
PORTS: Dict[str, Dict[str, object]] = {
    "Busan": {
        "lat": 35.10,
        "lon": 129.04,
        "country": "South Korea",
        "in_routing_grid": True,
        "role": "Primary origin / East Asia NSR hub",
    },
    "Rotterdam": {
        "lat": 51.92,
        "lon": 4.48,
        "country": "Netherlands",
        "in_routing_grid": True,
        "role": "Primary destination / Europe hub (snaps to North Sea approach ~52.125N, 4.375E)",
    },
    "Murmansk": {
        "lat": 68.97,
        "lon": 33.08,
        "country": "Russia",
        "in_routing_grid": True,
        "role": "Western NSR ice-free hub / icebreaker base",
    },
    "Vladivostok": {
        "lat": 43.12,
        "lon": 131.89,
        "country": "Russia",
        "in_routing_grid": True,
        "role": "East Sea / Far East hub",
    },
    "Shanghai": {
        "lat": 31.23,
        "lon": 121.47,
        "country": "China",
        "in_routing_grid": False,  # South of ROUTE_LAT_MIN=34.0N
        "role": "Reference East Asian port (outside 34N routing grid boundary)",
    },
    "Tokyo": {
        "lat": 35.65,
        "lon": 139.77,
        "country": "Japan",
        "in_routing_grid": True,
        "role": "Reference Pacific East Asian port",
    },
}

# ---------------------------------------------------------------------------
# Key NSR Waypoints (Busan -> Rotterdam via Northern Sea Route)
# ---------------------------------------------------------------------------
NSR_WAYPOINTS: List[Dict[str, object]] = [
    {"name": "Busan", "lat": 35.10, "lon": 129.04},
    {"name": "Korea_Strait", "lat": 35.125, "lon": 129.875},
    {"name": "East_Sea_Central", "lat": 40.00, "lon": 135.00},
    {"name": "Soya_Strait", "lat": 45.75, "lon": 142.00},
    {"name": "Kuril_Pacific_Approach", "lat": 47.00, "lon": 153.00},
    {"name": "Kamchatka_East", "lat": 54.00, "lon": 164.00},
    {"name": "Bering_Sea_North", "lat": 62.00, "lon": 185.00},
    {"name": "Bering_Strait", "lat": 65.875, "lon": 191.00},
    {"name": "Chukchi_South", "lat": 68.50, "lon": 185.00},
    {"name": "Long_Strait_Wrangel", "lat": 70.375, "lon": 180.00},
    {"name": "East_Siberian_Sea", "lat": 72.00, "lon": 162.00},
    {"name": "Sannikov_Strait", "lat": 74.50, "lon": 140.00},
    {"name": "Laptev_Sea", "lat": 76.00, "lon": 122.00},
    {"name": "Vilkitsky_Strait", "lat": 77.875, "lon": 103.50},
    {"name": "Kara_Sea_North", "lat": 75.50, "lon": 80.00},
    {"name": "Kara_Gate", "lat": 70.50, "lon": 58.00},
    {"name": "Barents_Sea", "lat": 71.00, "lon": 36.00},
    {"name": "North_Cape", "lat": 71.50, "lon": 25.50},
    {"name": "Norwegian_Sea", "lat": 65.00, "lon": 6.00},
    {"name": "North_Sea", "lat": 56.00, "lon": 4.00},
    {"name": "Rotterdam", "lat": 51.92, "lon": 4.48},
]

# ---------------------------------------------------------------------------
# Six NSR Chokepoints (exact schema-locked order)
# ---------------------------------------------------------------------------
CHOKEPOINT_NAMES: List[str] = [
    "bering_strait",
    "wrangel_chukchi",
    "east_siberian",
    "laptev_sannikov",
    "vilkitsky_strait",
    "kara_gate",
]

CHOKEPOINT_BOXES: Dict[str, Dict[str, object]] = {
    "bering_strait": {
        "label": "Bering Strait",
        "lat_min": 64.5,
        "lat_max": 67.5,
        "lon_min": 188.0,
        "lon_max": 194.0,
    },
    "wrangel_chukchi": {
        "label": "Wrangel Island / Chukchi Sea (Long Strait)",
        "lat_min": 68.5,
        "lat_max": 73.5,
        "lon_min": 174.0,
        "lon_max": 186.0,
    },
    "east_siberian": {
        "label": "East Siberian Sea (Ayon Ice Massif)",
        "lat_min": 69.0,
        "lat_max": 74.5,
        "lon_min": 150.0,
        "lon_max": 174.0,
    },
    "laptev_sannikov": {
        "label": "Laptev Sea / Sannikov & Dmitri Laptev Straits",
        "lat_min": 72.0,
        "lat_max": 76.5,
        "lon_min": 134.0,
        "lon_max": 150.0,
    },
    "vilkitsky_strait": {
        "label": "Vilkitsky Strait & Taimyr Massif",
        "lat_min": 76.5,
        "lat_max": 79.5,
        "lon_min": 98.0,
        "lon_max": 110.0,
    },
    "kara_gate": {
        "label": "Kara Gate (Karskiye Vorota) & SW Kara Sea",
        "lat_min": 69.0,
        "lat_max": 72.5,
        "lon_min": 55.0,
        "lon_max": 64.0,
    },
}

# Reference SST Comparative Analysis Zones (Busan Strait vs Barents Sea + 6 Chokepoints)
SST_COMPARISON_EXTRA_BOXES: Dict[str, Dict[str, object]] = {
    "busan_strait": {
        "label": "Busan Strait (Korea Strait)",
        "lat_min": 34.5,
        "lat_max": 36.0,
        "lon_min": 128.5,
        "lon_max": 130.5,
    },
    "barents_sea": {
        "label": "Barents Sea (Atlantification Gate)",
        "lat_min": 70.0,
        "lat_max": 76.0,
        "lon_min": 25.0,
        "lon_max": 45.0,
    },
}

# ---------------------------------------------------------------------------
# Ship Class Parameters (NSR Ice-Class Operational Envelope)
# ---------------------------------------------------------------------------
SHIP_CLASSES: Dict[str, Dict[str, object]] = {
    "OpenWater": {
        "description": "Non-ice-strengthened conventional container vessel",
        "max_sic": 0.15,
        "escort_sic_threshold": 0.10,
        "open_water_speed_kn": 18.0,
        "min_ice_speed_kn": 6.0,
        "fuel_mt_per_day_open": 48.0,
        "ice_fuel_multiplier_max": 1.35,
        "daily_charter_usd": 24000.0,
        "icebreaker_fee_usd_per_nm": 120.0,
    },
    "Ice1A_Arc4": {
        "description": "Ice Class 1A / Russian Arc4 (e.g., 2,700 TEU pilot container vessel)",
        "max_sic": 0.45,
        "escort_sic_threshold": 0.30,
        "open_water_speed_kn": 16.5,
        "min_ice_speed_kn": 7.5,
        "fuel_mt_per_day_open": 42.0,
        "ice_fuel_multiplier_max": 1.55,
        "daily_charter_usd": 28000.0,
        "icebreaker_fee_usd_per_nm": 95.0,
    },
    "Ice1ASuper_Arc5": {
        "description": "Ice Class 1A Super / Russian Arc5 medium ice-class cargo vessel",
        "max_sic": 0.65,
        "escort_sic_threshold": 0.45,
        "open_water_speed_kn": 16.0,
        "min_ice_speed_kn": 9.0,
        "fuel_mt_per_day_open": 46.0,
        "ice_fuel_multiplier_max": 1.65,
        "daily_charter_usd": 33000.0,
        "icebreaker_fee_usd_per_nm": 75.0,
    },
    "Arc7": {
        "description": "Independent Arctic icebreaking cargo/LNG vessel (Arc7)",
        "max_sic": 0.95,
        "escort_sic_threshold": 0.85,
        "open_water_speed_kn": 17.5,
        "min_ice_speed_kn": 11.5,
        "fuel_mt_per_day_open": 62.0,
        "ice_fuel_multiplier_max": 1.85,
        "daily_charter_usd": 55000.0,
        "icebreaker_fee_usd_per_nm": 0.0,
    },
}

# Fuel & Emissions Reference Constants
VLSFO_PRICE_USD_PER_MT = 620.0
CO2_TONNES_PER_MT_VLSFO = 3.114  # IMO Fourth GHG Study factor

# ---------------------------------------------------------------------------
# 2026 Panstar Acro Pilot Voyage Metadata (Busan <-> Rotterdam NSR Trial)
# ---------------------------------------------------------------------------
PANSTAR_ACRO_VOYAGE: Dict[str, object] = {
    "vessel_name": "Panstar Acro",
    "operator": "Panstar Line / Korea NSR Pilot Program",
    "origin_port": "Busan",
    "destination_port": "Rotterdam",
    "departure_date": "2026-08-22",
    "return_date": "2026-10-11",
    "window_days": 51,  # Inclusive Aug 22 .. Oct 11
    "capacity_teu": 2700,
    "outbound_teu": 737,
    "inbound_teu": 0,
    "outbound_load_factor": round(737 / 2700, 4),
    "inbound_load_factor": 0.0,
    "ship_class": "Ice1A_Arc4",
    "reference_suez_distance_nm": 10744.0,
    "reference_nsr_distance_nm": 7200.0,
}
