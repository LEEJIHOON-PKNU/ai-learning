"""2026 Panstar Acro Calibrated BEP, ESG & Busan Port Economics Simulator.

Models:
1. Voyage-level round-trip Break-Even Point (BEP) & ESG economics for NSR,
   Suez Canal, and Cape of Good Hope (Red Sea detour), calibrated transparently
   to the 2026 Panstar Acro pilot voyage (2,700 TEU Arc4, 50-day round trip,
   737 TEU outbound, 0 TEU paid inbound / 1,743 empty returns, ~38B KRW subsidy,
   ~40B KRW net loss with subsidy / ~78B KRW without subsidy).
2. 2D BEP heatmap (vessel TEU x back-haul load %) and route comparison curves.
3. East Asia 5-Port NSR Hub Competitiveness Matrix (Busan, Shanghai, Ningbo,
   Tokyo, Vladivostok) using true spherical Haversine distances.
4. Cargo Time-Value (working-capital & inventory holding savings) across cargo
   value tiers (General, Auto Parts, Cold-Chain/Bio, EV Batteries/Semiconductors).
5. Busan Port Value-Added Economic Impact (2026 Pilot -> 2030 Regular -> 2040 Hub).

All economic parameters are exported in `formula_params` so the frontend HTML
dashboard can run the exact same equations interactively in JavaScript.
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

# ---------------------------------------------------------------------------
# Spherical Geometry Constants & Helpers
# ---------------------------------------------------------------------------
EARTH_RADIUS_KM = 6371.0088
KM_PER_NM = 1.852
NM_PER_KM = 1.0 / KM_PER_NM


def haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Exact spherical Haversine great-circle distance in kilometers."""
    p1 = math.radians(lat1)
    p2 = math.radians(lat2)
    dp = math.radians(lat2 - lat1)
    dl = math.radians(lon2 - lon1)
    a = math.sin(dp * 0.5) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl * 0.5) ** 2
    return 2.0 * EARTH_RADIUS_KM * math.asin(min(1.0, math.sqrt(max(0.0, a))))


def polyline_haversine_km(points: List[Tuple[float, float]]) -> float:
    """Total spherical Haversine distance (km) along a sequence of (lat, lon) points."""
    total = 0.0
    for i in range(len(points) - 1):
        total += haversine_km(points[i][0], points[i][1], points[i + 1][0], points[i + 1][1])
    return total


# ---------------------------------------------------------------------------
# Calibrated Formula Parameters (Shared 1:1 with Dashboard JavaScript)
# ---------------------------------------------------------------------------
FORMULA_PARAMS: Dict[str, Any] = {
    "version": "1.1.0",
    "fx_krw_per_usd": 1380.0,
    "krw_per_eok": 1e8,  # 1 억원 = 100,000,000 KRW
    "ref_teu": 2700.0,
    # Economies-of-scale exponents: cost(TEU) = base_2700 * (TEU / 2700)^exp
    "scale_exp_tc_opex": 0.65,
    "scale_exp_fuel": 0.60,
    "scale_exp_insurance": 0.70,
    "scale_exp_port_canal": 0.65,
    "scale_exp_icebreaker": 0.65,
    # Freight rates ($/TEU)
    "outbound_rate_usd_per_teu": 2100.0,
    "inbound_rate_usd_per_teu": 1250.0,
    # Cargo handling & repositioning ($/TEU, carrier-side stevedoring/lashing/equipment)
    "laden_handling_usd_per_teu": 220.0,
    "empty_reposition_usd_per_teu": 180.0,
    # Fuel prices ($/tonne) & IMO emission factors
    "mgo_price_usd_per_t": 820.0,     # Polar Code >= 60N distillate (DMA/MGO)
    "vlsfo_price_usd_per_t": 580.0,   # Open-ocean < 60N low-sulfur fuel oil
    "co2_factor_mgo": 3.206,          # t CO2 / t MGO (IMO 4th GHG Study)
    "co2_factor_vlsfo": 3.114,        # t CO2 / t VLSFO (IMO 4th GHG Study)
    "bc_factor_mgo_kg_per_t": 0.18,   # Base open-water kg BC / t MGO
    "bc_factor_vlsfo_kg_per_t": 0.35, # Base open-water kg BC / t VLSFO
    # 2026 EU ETS Maritime (100% phase-in from 2026; 50% scope on extra-EU voyages)
    "eu_ets_scope_share": 0.50,
    "eu_ets_carbon_price_usd_per_t": 85.0,
    # Government / industry pilot subsidy (toggleable; 38.0 억원)
    "pilot_subsidy_krw_eok": 38.0,
    # Route-specific baselines at reference 2,700 TEU (round trip Busan <-> Rotterdam)
    "routes": {
        "nsr": {
            "label": "Northern Sea Route (NSR)",
            "oneway_distance_km": 13800.0,
            "oneway_distance_nm": 13800.0 * NM_PER_KM,
            "oneway_sailing_days": 22.0,
            "port_turnaround_days_rt": 6.0,
            "round_trip_days": 50.0,  # Matches Panstar Acro Aug 22 - Oct 11, 2026
            "daily_tc_opex_usd_2700": 60000.0,  # Arc4 ice-class charter + Polar Code crew/OPEX
            "fuel_mgo_t_rt_2700": 1480.0,       # Polar Code (>= 60N) round-trip MGO tonnes
            "fuel_vlsfo_t_rt_2700": 1070.0,     # Sub-60N round-trip VLSFO tonnes
            "arctic_bc_kg_rt_2700": 420.0,      # Realized Arctic BC (overridden by router)
            "total_bc_kg_rt_2700": 795.0,
            "base_insurance_usd_rt_2700": 420000.0,
            "polar_insurance_surcharge_pct": 0.40,  # +40% H&M/P&I Polar transit surcharge
            "canal_or_admin_fee_usd_rt_2700": 440000.0,  # NSR transit admin & mandatory ice pilotage (2 legs)
            "port_dues_usd_rt_2700": 520000.0,  # Busan + Rotterdam + polar berth/pilot ops
            # Icebreaker escort fee tiers (per round trip, $0 if max_icec < 0.35!)
            "icebreaker_tier1_icec": 0.35,      # Standby / partial escort trigger
            "icebreaker_tier1_usd_rt_2700": 440000.0,  # $220k per leg
            "icebreaker_tier2_icec": 0.50,      # Heavy nuclear icebreaker escort trigger
            "icebreaker_tier2_usd_rt_2700": 1100000.0,  # $550k per leg
        },
        "suez": {
            "label": "Suez Canal Route",
            "oneway_distance_km": 20100.0,
            "oneway_distance_nm": 20100.0 * NM_PER_KM,  # 10,853 NM
            "oneway_sailing_days": 34.5,  # 14.5-15 kn incl. canal transit & waiting
            "port_turnaround_days_rt": 5.0,
            "round_trip_days": 74.0,
            "daily_tc_opex_usd_2700": 38000.0,  # Conventional non-ice-class 2,700 TEU
            "fuel_mgo_t_rt_2700": 0.0,
            "fuel_vlsfo_t_rt_2700": 3560.0,     # ~69 sailing days @ ~51.6 t/day VLSFO
            "arctic_bc_kg_rt_2700": 0.0,
            "total_bc_kg_rt_2700": 1246.0,
            "base_insurance_usd_rt_2700": 380000.0,
            "polar_insurance_surcharge_pct": 0.15,  # Mild Red Sea / Suez elevated marine war risk
            "canal_or_admin_fee_usd_rt_2700": 780000.0,  # ~$390k per leg Suez Canal toll (2,700 TEU)
            "port_dues_usd_rt_2700": 420000.0,
            "icebreaker_tier1_icec": 99.0,
            "icebreaker_tier1_usd_rt_2700": 0.0,
            "icebreaker_tier2_icec": 99.0,
            "icebreaker_tier2_usd_rt_2700": 0.0,
        },
        "cape": {
            "label": "Cape of Good Hope (Red Sea Detour)",
            "oneway_distance_km": 25000.0,
            "oneway_distance_nm": 25000.0 * NM_PER_KM,  # 13,499 NM
            "oneway_sailing_days": 42.0,
            "port_turnaround_days_rt": 5.0,
            "round_trip_days": 89.0,
            "daily_tc_opex_usd_2700": 38000.0,  # Conventional non-ice-class 2,700 TEU
            "fuel_mgo_t_rt_2700": 0.0,
            "fuel_vlsfo_t_rt_2700": 4400.0,     # ~84 sailing days @ ~52.4 t/day VLSFO
            "arctic_bc_kg_rt_2700": 0.0,
            "total_bc_kg_rt_2700": 1540.0,
            "base_insurance_usd_rt_2700": 400000.0,
            "polar_insurance_surcharge_pct": 0.0,  # Avoids Red Sea war zone & Polar zone
            "canal_or_admin_fee_usd_rt_2700": 0.0,  # No Suez Canal toll
            "port_dues_usd_rt_2700": 440000.0,
            "icebreaker_tier1_icec": 99.0,
            "icebreaker_tier1_usd_rt_2700": 0.0,
            "icebreaker_tier2_icec": 99.0,
            "icebreaker_tier2_usd_rt_2700": 0.0,
        },
    },
    # 2026 Panstar Acro actual pilot preset
    "panstar_2026_preset": {
        "vessel_teu": 2700,
        "outbound_teu": 737,
        "inbound_teu": 0,
        "empty_reposition_teu": 1743,
        "outbound_load_pct": round(737.0 / 2700.0 * 100.0, 4),
        "inbound_load_pct": 0.0,
        "round_trip_days": 50.0,
        "max_icec": 0.22,
        "subsidy_krw_eok": 38.0,
    },
    # Cargo time-value default parameters (shared with JS slider)
    "cargo_time_value": {
        "default_annual_carry_rate": 0.14,  # 14%/yr (WACC + trade finance + obsolescence + safety stock)
        "tiers": [
            {
                "id": "general_cargo",
                "name": "General Cargo / Machinery",
                "name_kr": "일반 화물 / 기계류",
                "value_usd_per_teu": 45000.0,
                "annual_carry_rate": 0.10,
            },
            {
                "id": "auto_parts",
                "name": "Automotive Parts / EV Components",
                "name_kr": "자동차 부품 / 전장부품",
                "value_usd_per_teu": 120000.0,
                "annual_carry_rate": 0.14,
            },
            {
                "id": "cold_chain_bio",
                "name": "Cold-Chain / Pharma & Bio",
                "name_kr": "콜드체인 / 바이오·의약품",
                "value_usd_per_teu": 220000.0,
                "annual_carry_rate": 0.16,
            },
            {
                "id": "ev_battery_semi",
                "name": "EV Batteries / Semiconductors / High-Tech",
                "name_kr": "이차전지 / 반도체 / 첨단전자",
                "value_usd_per_teu": 300000.0,
                "annual_carry_rate": 0.18,
            },
        ],
    },
}


def get_formula_params() -> Dict[str, Any]:
    """Return a clean deep copy of the exact BEP & Port Economics parameters."""
    import copy
    return copy.deepcopy(FORMULA_PARAMS)


def usd_to_krw_eok(usd: float, fx: float = FORMULA_PARAMS["fx_krw_per_usd"]) -> float:
    """Convert USD to Korean 억원 (100M KRW)."""
    return (usd * fx) / 1e8


def krw_eok_to_usd(eok: float, fx: float = FORMULA_PARAMS["fx_krw_per_usd"]) -> float:
    """Convert Korean 억원 (100M KRW) to USD."""
    return (eok * 1e8) / fx


# ---------------------------------------------------------------------------
# Core Round-Trip BEP & ESG Evaluator (Exact JS-Parity Equation)
# ---------------------------------------------------------------------------
def evaluate_voyage_bep(
    vessel_teu: float = 2700.0,
    outbound_load_pct: float = 85.0,
    inbound_load_pct: float = 50.0,
    route_type: str = "nsr",
    include_subsidy: bool = False,
    subsidy_krw_eok: Optional[float] = None,
    outbound_rate_usd: Optional[float] = None,
    inbound_rate_usd: Optional[float] = None,
    mgo_price_usd: Optional[float] = None,
    vlsfo_price_usd: Optional[float] = None,
    carbon_price_usd: Optional[float] = None,
    round_trip_days: Optional[float] = None,
    fuel_mgo_t_2700: Optional[float] = None,
    fuel_vlsfo_t_2700: Optional[float] = None,
    arctic_bc_kg_2700: Optional[float] = None,
    total_bc_kg_2700: Optional[float] = None,
    max_icec: float = 0.22,
    empty_reposition_teu: Optional[float] = None,
    outbound_teu_override: Optional[float] = None,
    inbound_teu_override: Optional[float] = None,
    params: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Compute transparent round-trip voyage revenue, costs, profit, BEP & ESG.

    Parameters
    ----------
    vessel_teu : float
        Nominal container capacity of vessel (e.g. 2700, 4500, 6500 TEU).
    outbound_load_pct : float
        Busan -> Europe revenue load factor in percent [0..100].
    inbound_load_pct : float
        Europe -> Busan back-haul revenue load factor in percent [0..100].
    route_type : str
        One of "nsr", "suez", "cape".
    include_subsidy : bool
        Whether to add the pilot subsidy (default 38 억원) to net profit.
    max_icec : float
        Peak realized sea-ice concentration along voyage; triggers tiered
        icebreaker escort fee on NSR if >= 0.35 ($0 if < 0.35).
    """
    p = params if params is not None else FORMULA_PARAMS
    if route_type not in p["routes"]:
        raise ValueError(f"Unknown route_type: {route_type}")
    rp = p["routes"][route_type]

    fx = float(p["fx_krw_per_usd"])
    ref_teu = float(p["ref_teu"])
    size_ratio = max(100.0, float(vessel_teu)) / ref_teu

    # Scale factors
    s_tc = size_ratio ** float(p["scale_exp_tc_opex"])
    s_fuel = size_ratio ** float(p["scale_exp_fuel"])
    s_ins = size_ratio ** float(p["scale_exp_insurance"])
    s_port = size_ratio ** float(p["scale_exp_port_canal"])
    s_ice = size_ratio ** float(p["scale_exp_icebreaker"])

    # Cargo volumes
    if outbound_teu_override is not None:
        out_teu = float(outbound_teu_override)
        out_pct = out_teu / vessel_teu * 100.0
    else:
        out_pct = float(outbound_load_pct)
        out_teu = float(vessel_teu) * (out_pct / 100.0)

    if inbound_teu_override is not None:
        in_teu = float(inbound_teu_override)
        in_pct = in_teu / vessel_teu * 100.0
    else:
        in_pct = float(inbound_load_pct)
        in_teu = float(vessel_teu) * (in_pct / 100.0)

    total_laden_teu = out_teu + in_teu
    if empty_reposition_teu is not None:
        empty_teu = float(empty_reposition_teu)
    else:
        empty_teu = abs(out_teu - in_teu)

    # Prices & rates
    out_rate = float(p["outbound_rate_usd_per_teu"] if outbound_rate_usd is None else outbound_rate_usd)
    in_rate = float(p["inbound_rate_usd_per_teu"] if inbound_rate_usd is None else inbound_rate_usd)
    p_mgo = float(p["mgo_price_usd_per_t"] if mgo_price_usd is None else mgo_price_usd)
    p_vlsfo = float(p["vlsfo_price_usd_per_t"] if vlsfo_price_usd is None else vlsfo_price_usd)
    p_co2 = float(p["eu_ets_carbon_price_usd_per_t"] if carbon_price_usd is None else carbon_price_usd)

    # Duration & fuel physics (scaled from 2,700 TEU reference)
    rt_days = float(rp["round_trip_days"] if round_trip_days is None else round_trip_days)
    mgo_ref = float(rp["fuel_mgo_t_rt_2700"] if fuel_mgo_t_2700 is None else fuel_mgo_t_2700)
    vlsfo_ref = float(rp["fuel_vlsfo_t_rt_2700"] if fuel_vlsfo_t_2700 is None else fuel_vlsfo_t_2700)
    mgo_t = mgo_ref * s_fuel
    vlsfo_t = vlsfo_ref * s_fuel
    total_fuel_t = mgo_t + vlsfo_t

    # Emissions
    co2_t = mgo_t * float(p["co2_factor_mgo"]) + vlsfo_t * float(p["co2_factor_vlsfo"])
    abc_ref = float(rp["arctic_bc_kg_rt_2700"] if arctic_bc_kg_2700 is None else arctic_bc_kg_2700)
    tbc_ref = float(rp["total_bc_kg_rt_2700"] if total_bc_kg_2700 is None else total_bc_kg_2700)
    arctic_bc_kg = abc_ref * s_fuel
    total_bc_kg = tbc_ref * s_fuel

    # 1. Revenue
    outbound_rev_usd = out_teu * out_rate
    inbound_rev_usd = in_teu * in_rate
    total_rev_usd = outbound_rev_usd + inbound_rev_usd

    # 2. Cost breakdown
    tc_opex_usd = float(rp["daily_tc_opex_usd_2700"]) * s_tc * rt_days
    fuel_mgo_usd = mgo_t * p_mgo
    fuel_vlsfo_usd = vlsfo_t * p_vlsfo
    fuel_total_usd = fuel_mgo_usd + fuel_vlsfo_usd

    base_ins_usd = float(rp["base_insurance_usd_rt_2700"]) * s_ins
    polar_surcharge_usd = base_ins_usd * float(rp["polar_insurance_surcharge_pct"])
    insurance_total_usd = base_ins_usd + polar_surcharge_usd

    # Icebreaker escort fee ($0 solo if max_icec < 0.35 on NSR)
    if route_type == "nsr":
        if max_icec >= float(rp["icebreaker_tier2_icec"]):
            icebreaker_fee_usd = float(rp["icebreaker_tier2_usd_rt_2700"]) * s_ice
            icebreaker_tier = "heavy_nuclear_escort"
        elif max_icec >= float(rp["icebreaker_tier1_icec"]):
            icebreaker_fee_usd = float(rp["icebreaker_tier1_usd_rt_2700"]) * s_ice
            icebreaker_tier = "standby_partial_escort"
        else:
            icebreaker_fee_usd = 0.0
            icebreaker_tier = "solo_no_escort"
    else:
        icebreaker_fee_usd = 0.0
        icebreaker_tier = "not_applicable"

    canal_admin_usd = float(rp["canal_or_admin_fee_usd_rt_2700"]) * s_port
    port_dues_usd = float(rp["port_dues_usd_rt_2700"]) * s_port

    laden_handling_usd = total_laden_teu * float(p["laden_handling_usd_per_teu"])
    empty_handling_usd = empty_teu * float(p["empty_reposition_usd_per_teu"])
    cargo_handling_usd = laden_handling_usd + empty_handling_usd

    eu_ets_usd = co2_t * float(p["eu_ets_scope_share"]) * p_co2

    fixed_voyage_cost_usd = (
        tc_opex_usd
        + fuel_total_usd
        + insurance_total_usd
        + icebreaker_fee_usd
        + canal_admin_usd
        + port_dues_usd
        + eu_ets_usd
    )
    total_cost_usd = fixed_voyage_cost_usd + cargo_handling_usd

    # 3. Subsidy & Net Profit
    sub_eok = float(p["pilot_subsidy_krw_eok"] if subsidy_krw_eok is None else subsidy_krw_eok)
    subsidy_usd = krw_eok_to_usd(sub_eok, fx) if include_subsidy else 0.0

    profit_no_sub_usd = total_rev_usd - total_cost_usd
    profit_with_sub_usd = profit_no_sub_usd + subsidy_usd
    profit_usd = profit_with_sub_usd if include_subsidy else profit_no_sub_usd

    roi_pct = (profit_usd / total_cost_usd * 100.0) if total_cost_usd > 0 else 0.0
    cost_per_laden_teu_usd = (total_cost_usd / total_laden_teu) if total_laden_teu > 0 else None
    co2_per_laden_teu_t = (co2_t / total_laden_teu) if total_laden_teu > 0 else None
    annualized_rotations = 365.0 / rt_days
    profit_per_vessel_day_usd = profit_usd / rt_days

    # Analytical break-even inbound back-haul % (holding outbound_load_pct fixed,
    # assuming inbound <= outbound so each extra inbound TEU reduces empty return by 1 TEU!)
    # Contribution margin per inbound TEU = inbound_rate - laden_handling + empty_reposition
    # (Wait: if inbound > outbound, each extra inbound TEU adds empty_reposition instead.)
    in_margin_below_out = in_rate - float(p["laden_handling_usd_per_teu"]) + float(p["empty_reposition_usd_per_teu"])
    # Cost at inbound=0 (with standard empty_teu = out_teu):
    cost_at_in0 = (
        fixed_voyage_cost_usd
        + out_teu * float(p["laden_handling_usd_per_teu"])
        + out_teu * float(p["empty_reposition_usd_per_teu"])
    )
    deficit_at_in0 = cost_at_in0 - outbound_rev_usd - subsidy_usd
    if deficit_at_in0 <= 0.0:
        bep_inbound_pct = 0.0
    else:
        needed_in_teu = deficit_at_in0 / in_margin_below_out if in_margin_below_out > 0 else float("inf")
        if needed_in_teu <= out_teu:
            bep_inbound_pct = (needed_in_teu / vessel_teu) * 100.0
        else:
            # Past out_teu, extra inbound TEU increases imbalance
            rem_deficit = deficit_at_in0 - out_teu * in_margin_below_out
            in_margin_above_out = in_rate - float(p["laden_handling_usd_per_teu"]) - float(p["empty_reposition_usd_per_teu"])
            extra_teu = rem_deficit / in_margin_above_out if in_margin_above_out > 0 else float("inf")
            bep_inbound_pct = ((out_teu + extra_teu) / vessel_teu) * 100.0

    # Also compute analytical break-even balanced load factor (out_pct == in_pct == L, empty=0)
    balanced_rev_per_teu = out_rate + in_rate
    balanced_var_per_teu = 2.0 * float(p["laden_handling_usd_per_teu"])
    balanced_margin = balanced_rev_per_teu - balanced_var_per_teu
    bep_balanced_load_pct = (
        max(0.0, (fixed_voyage_cost_usd - subsidy_usd) / (vessel_teu * balanced_margin) * 100.0)
        if balanced_margin > 0
        else None
    )

    return {
        "route_type": route_type,
        "route_label": rp["label"],
        "vessel_teu": int(round(vessel_teu)),
        "outbound_load_pct": round(out_pct, 2),
        "inbound_load_pct": round(in_pct, 2),
        "outbound_teu": round(out_teu, 1),
        "inbound_teu": round(in_teu, 1),
        "total_laden_teu": round(total_laden_teu, 1),
        "empty_reposition_teu": round(empty_teu, 1),
        "round_trip_days": round(rt_days, 2),
        "oneway_distance_km": round(float(rp["oneway_distance_km"]), 1),
        "oneway_distance_nm": round(float(rp["oneway_distance_nm"]), 1),
        "max_icec": round(float(max_icec), 3),
        "icebreaker_tier": icebreaker_tier,
        "include_subsidy": bool(include_subsidy),
        "revenue": {
            "outbound_usd": round(outbound_rev_usd, 2),
            "inbound_usd": round(inbound_rev_usd, 2),
            "total_usd": round(total_rev_usd, 2),
            "total_krw_eok": round(usd_to_krw_eok(total_rev_usd, fx), 2),
        },
        "costs_usd": {
            "tc_opex": round(tc_opex_usd, 2),
            "fuel_mgo": round(fuel_mgo_usd, 2),
            "fuel_vlsfo": round(fuel_vlsfo_usd, 2),
            "fuel_total": round(fuel_total_usd, 2),
            "insurance_base": round(base_ins_usd, 2),
            "insurance_polar_surcharge": round(polar_surcharge_usd, 2),
            "insurance_total": round(insurance_total_usd, 2),
            "icebreaker_escort": round(icebreaker_fee_usd, 2),
            "canal_or_nsr_admin": round(canal_admin_usd, 2),
            "port_dues": round(port_dues_usd, 2),
            "cargo_handling_laden": round(laden_handling_usd, 2),
            "cargo_handling_empty": round(empty_handling_usd, 2),
            "cargo_handling_total": round(cargo_handling_usd, 2),
            "eu_ets_carbon": round(eu_ets_usd, 2),
            "fixed_voyage_cost": round(fixed_voyage_cost_usd, 2),
            "total": round(total_cost_usd, 2),
        },
        "costs_krw_eok": {
            "tc_opex": round(usd_to_krw_eok(tc_opex_usd, fx), 2),
            "fuel_total": round(usd_to_krw_eok(fuel_total_usd, fx), 2),
            "insurance_total": round(usd_to_krw_eok(insurance_total_usd, fx), 2),
            "icebreaker_escort": round(usd_to_krw_eok(icebreaker_fee_usd, fx), 2),
            "canal_or_nsr_admin": round(usd_to_krw_eok(canal_admin_usd, fx), 2),
            "port_dues": round(usd_to_krw_eok(port_dues_usd, fx), 2),
            "cargo_handling_total": round(usd_to_krw_eok(cargo_handling_usd, fx), 2),
            "eu_ets_carbon": round(usd_to_krw_eok(eu_ets_usd, fx), 2),
            "total": round(usd_to_krw_eok(total_cost_usd, fx), 2),
        },
        "subsidy_usd": round(subsidy_usd, 2),
        "subsidy_krw_eok": round(sub_eok if include_subsidy else 0.0, 2),
        "net_profit_no_subsidy_usd": round(profit_no_sub_usd, 2),
        "net_profit_no_subsidy_krw_eok": round(usd_to_krw_eok(profit_no_sub_usd, fx), 2),
        "net_profit_usd": round(profit_usd, 2),
        "net_profit_krw_eok": round(usd_to_krw_eok(profit_usd, fx), 2),
        "roi_pct": round(roi_pct, 2),
        "cost_per_laden_teu_usd": round(cost_per_laden_teu_usd, 2) if cost_per_laden_teu_usd is not None else None,
        "profit_per_vessel_day_usd": round(profit_per_vessel_day_usd, 2),
        "annualized_rotations": round(annualized_rotations, 2),
        "bep_inbound_load_pct": round(bep_inbound_pct, 2) if math.isfinite(bep_inbound_pct) else None,
        "bep_inbound_achievable": bool(math.isfinite(bep_inbound_pct) and bep_inbound_pct <= 100.0),
        "bep_balanced_load_pct": round(bep_balanced_load_pct, 2) if bep_balanced_load_pct is not None else None,
        "esg": {
            "fuel_mgo_t": round(mgo_t, 1),
            "fuel_vlsfo_t": round(vlsfo_t, 1),
            "fuel_total_t": round(total_fuel_t, 1),
            "co2_t": round(co2_t, 1),
            "co2_per_laden_teu_t": round(co2_per_laden_teu_t, 3) if co2_per_laden_teu_t is not None else None,
            "arctic_bc_kg": round(arctic_bc_kg, 2),
            "total_bc_kg": round(total_bc_kg, 2),
        },
    }


# ---------------------------------------------------------------------------
# 1. 2026 Panstar Acro Calibration Audit
# ---------------------------------------------------------------------------
def evaluate_panstar_2026_calibration(nsr_physics: Optional[Dict[str, float]] = None) -> Dict[str, Any]:
    """Verify exact calibration to 2026 Panstar Acro pilot voyage reported results."""
    preset = FORMULA_PARAMS["panstar_2026_preset"]
    kwargs: Dict[str, Any] = {
        "vessel_teu": preset["vessel_teu"],
        "outbound_teu_override": preset["outbound_teu"],
        "inbound_teu_override": preset["inbound_teu"],
        "empty_reposition_teu": preset["empty_reposition_teu"],
        "route_type": "nsr",
        "round_trip_days": preset["round_trip_days"],
        "max_icec": preset["max_icec"],
    }
    if nsr_physics is not None:
        # Keep the reported 50-day Panstar Acro pilot calendar while also recording
        # router-simulated physics side-by-side!
        pass

    without_sub = evaluate_voyage_bep(include_subsidy=False, **kwargs)
    with_sub = evaluate_voyage_bep(include_subsidy=True, **kwargs)

    # Also compute router-driven Panstar Acro actual if router physics supplied
    router_driven = None
    if nsr_physics is not None:
        r_kwargs = dict(kwargs)
        r_kwargs["round_trip_days"] = float(nsr_physics.get("round_trip_days", preset["round_trip_days"]))
        r_kwargs["fuel_mgo_t_2700"] = float(nsr_physics.get("fuel_mgo_t", FORMULA_PARAMS["routes"]["nsr"]["fuel_mgo_t_rt_2700"]))
        r_kwargs["fuel_vlsfo_t_2700"] = float(nsr_physics.get("fuel_vlsfo_t", FORMULA_PARAMS["routes"]["nsr"]["fuel_vlsfo_t_rt_2700"]))
        r_kwargs["arctic_bc_kg_2700"] = float(nsr_physics.get("arctic_bc_kg", FORMULA_PARAMS["routes"]["nsr"]["arctic_bc_kg_rt_2700"]))
        r_kwargs["total_bc_kg_2700"] = float(nsr_physics.get("total_bc_kg", FORMULA_PARAMS["routes"]["nsr"]["total_bc_kg_rt_2700"]))
        r_kwargs["max_icec"] = float(nsr_physics.get("max_icec", preset["max_icec"]))
        router_driven = {
            "without_subsidy": evaluate_voyage_bep(include_subsidy=False, **r_kwargs),
            "with_subsidy": evaluate_voyage_bep(include_subsidy=True, **r_kwargs),
        }

    return {
        "reported_benchmarks": {
            "vessel": "Panstar Acro (2,700 TEU, Arc4 ice-class)",
            "voyage_dates": "2026-08-22 to 2026-10-11 (50-day round trip)",
            "outbound_teu": 737,
            "outbound_load_pct": round(737.0 / 2700.0 * 100.0, 2),
            "inbound_teu": 0,
            "empty_returns_teu": 1743,
            "subsidy_krw_eok": 38.0,
            "reported_loss_with_subsidy_krw_eok": -40.0,
            "reported_loss_without_subsidy_krw_eok": -78.0,
        },
        "without_subsidy": without_sub,
        "with_subsidy": with_sub,
        "router_driven_2026": router_driven,
        "calibration_error_krw_eok": {
            "with_subsidy": round(with_sub["net_profit_krw_eok"] - (-40.0), 2),
            "without_subsidy": round(without_sub["net_profit_krw_eok"] - (-78.0), 2),
        },
    }


# ---------------------------------------------------------------------------
# 2. 2D BEP Heatmap & Route Comparison Curves
# ---------------------------------------------------------------------------
def compute_bep_heatmap_2d(
    nsr_physics: Optional[Dict[str, float]] = None,
    outbound_load_pct: float = 85.0,
    include_subsidy: bool = False,
) -> Dict[str, Any]:
    """Compute 2D BEP grid over vessel_teu x backhaul_load_pct for NSR."""
    vessel_sizes = [2700, 3500, 4500, 5500, 6500]
    backhaul_pcts = [0, 15, 30, 45, 60, 75, 90]

    phys_kwargs: Dict[str, Any] = {}
    if nsr_physics is not None:
        phys_kwargs = {
            "round_trip_days": float(nsr_physics.get("round_trip_days", 50.0)),
            "fuel_mgo_t_2700": float(nsr_physics.get("fuel_mgo_t", 1480.0)),
            "fuel_vlsfo_t_2700": float(nsr_physics.get("fuel_vlsfo_t", 1070.0)),
            "arctic_bc_kg_2700": float(nsr_physics.get("arctic_bc_kg", 420.0)),
            "total_bc_kg_2700": float(nsr_physics.get("total_bc_kg", 795.0)),
            "max_icec": float(nsr_physics.get("max_icec", 0.22)),
        }

    profit_krw_eok_grid: List[List[float]] = []
    profit_usd_grid: List[List[float]] = []
    roi_pct_grid: List[List[float]] = []
    cost_per_teu_grid: List[List[float]] = []
    bep_backhaul_by_teu: Dict[str, Optional[float]] = {}
    cells: List[Dict[str, Any]] = []

    for teu in vessel_sizes:
        row_eok, row_usd, row_roi, row_cpt = [], [], [], []
        for bh in backhaul_pcts:
            res = evaluate_voyage_bep(
                vessel_teu=teu,
                outbound_load_pct=outbound_load_pct,
                inbound_load_pct=bh,
                route_type="nsr",
                include_subsidy=include_subsidy,
                **phys_kwargs,
            )
            row_eok.append(res["net_profit_krw_eok"])
            row_usd.append(res["net_profit_usd"])
            row_roi.append(res["roi_pct"])
            row_cpt.append(res["cost_per_laden_teu_usd"])
            cells.append(
                {
                    "vessel_teu": teu,
                    "backhaul_load_pct": bh,
                    "outbound_load_pct": outbound_load_pct,
                    "net_profit_krw_eok": res["net_profit_krw_eok"],
                    "net_profit_usd": res["net_profit_usd"],
                    "roi_pct": res["roi_pct"],
                    "cost_per_laden_teu_usd": res["cost_per_laden_teu_usd"],
                    "profitable": res["net_profit_usd"] >= 0.0,
                }
            )
            bep_backhaul_by_teu[str(teu)] = res["bep_inbound_load_pct"]
        profit_krw_eok_grid.append(row_eok)
        profit_usd_grid.append(row_usd)
        roi_pct_grid.append(row_roi)
        cost_per_teu_grid.append(row_cpt)

    return {
        "outbound_load_pct": outbound_load_pct,
        "include_subsidy": include_subsidy,
        "vessel_teu_axis": vessel_sizes,
        "backhaul_load_pct_axis": backhaul_pcts,
        "profit_krw_eok_matrix": profit_krw_eok_grid,
        "profit_usd_matrix": profit_usd_grid,
        "roi_pct_matrix": roi_pct_grid,
        "cost_per_laden_teu_usd_matrix": cost_per_teu_grid,
        "bep_backhaul_pct_by_teu": bep_backhaul_by_teu,
        "cells": cells,
    }


def compute_route_comparison_curves(
    nsr_physics: Optional[Dict[str, float]] = None,
    outbound_load_pct: float = 85.0,
    reference_backhaul_pct: float = 60.0,
) -> Dict[str, Any]:
    """Compare NSR vs Suez Canal vs Cape of Good Hope across TEU and back-haul %."""
    vessel_sizes = [2700, 3500, 4500, 5500, 6500]
    backhaul_pcts = [0, 15, 30, 45, 60, 75, 90]

    nsr_phys_kwargs: Dict[str, Any] = {}
    if nsr_physics is not None:
        nsr_phys_kwargs = {
            "round_trip_days": float(nsr_physics.get("round_trip_days", 50.0)),
            "fuel_mgo_t_2700": float(nsr_physics.get("fuel_mgo_t", 1480.0)),
            "fuel_vlsfo_t_2700": float(nsr_physics.get("fuel_vlsfo_t", 1070.0)),
            "arctic_bc_kg_2700": float(nsr_physics.get("arctic_bc_kg", 420.0)),
            "total_bc_kg_2700": float(nsr_physics.get("total_bc_kg", 795.0)),
            "max_icec": float(nsr_physics.get("max_icec", 0.22)),
        }

    # Curve A: By Vessel Size (at outbound=85%, inbound=60%)
    by_vessel_teu: Dict[str, List[Dict[str, Any]]] = {"nsr": [], "suez": [], "cape": []}
    for rtype in ["nsr", "suez", "cape"]:
        extra = nsr_phys_kwargs if rtype == "nsr" else {}
        for teu in vessel_sizes:
            res = evaluate_voyage_bep(
                vessel_teu=teu,
                outbound_load_pct=outbound_load_pct,
                inbound_load_pct=reference_backhaul_pct,
                route_type=rtype,
                include_subsidy=False,
                **extra,
            )
            by_vessel_teu[rtype].append(
                {
                    "vessel_teu": teu,
                    "round_trip_days": res["round_trip_days"],
                    "net_profit_krw_eok": res["net_profit_krw_eok"],
                    "net_profit_usd": res["net_profit_usd"],
                    "roi_pct": res["roi_pct"],
                    "cost_per_laden_teu_usd": res["cost_per_laden_teu_usd"],
                    "profit_per_vessel_day_usd": res["profit_per_vessel_day_usd"],
                    "bep_inbound_load_pct": res["bep_inbound_load_pct"],
                    "bep_balanced_load_pct": res["bep_balanced_load_pct"],
                    "co2_t": res["esg"]["co2_t"],
                    "co2_per_laden_teu_t": res["esg"]["co2_per_laden_teu_t"],
                    "arctic_bc_kg": res["esg"]["arctic_bc_kg"],
                }
            )

    # Curve B: By Back-haul % at commercial target 4,500 TEU (outbound=85%)
    by_backhaul_4500: Dict[str, List[Dict[str, Any]]] = {"nsr": [], "suez": [], "cape": []}
    for rtype in ["nsr", "suez", "cape"]:
        extra = nsr_phys_kwargs if rtype == "nsr" else {}
        for bh in backhaul_pcts:
            res = evaluate_voyage_bep(
                vessel_teu=4500,
                outbound_load_pct=outbound_load_pct,
                inbound_load_pct=bh,
                route_type=rtype,
                include_subsidy=False,
                **extra,
            )
            by_backhaul_4500[rtype].append(
                {
                    "backhaul_load_pct": bh,
                    "net_profit_krw_eok": res["net_profit_krw_eok"],
                    "net_profit_usd": res["net_profit_usd"],
                    "roi_pct": res["roi_pct"],
                    "cost_per_laden_teu_usd": res["cost_per_laden_teu_usd"],
                    "profit_per_vessel_day_usd": res["profit_per_vessel_day_usd"],
                }
            )

    return {
        "outbound_load_pct": outbound_load_pct,
        "reference_backhaul_pct": reference_backhaul_pct,
        "by_vessel_teu": by_vessel_teu,
        "by_backhaul_at_4500_teu": by_backhaul_4500,
    }


def compute_ai_routing_economic_value(
    routing_results: Optional[Dict[str, Any]] = None,
    vessel_teu: int = 4500,
) -> Dict[str, Any]:
    """Quantify direct USD / 억원 economic value of AI Dynamic & Eco routing vs Static."""
    if routing_results is None:
        return {
            "available": False,
            "note": "Populated once 04_route_and_bep.py executes full 2026 simulations.",
        }

    fx = FORMULA_PARAMS["fx_krw_per_usd"]

    def _eval_leg_pair(out_m: Dict[str, Any], in_m: Dict[str, Any], teu: int) -> Dict[str, Any]:
        rt_days = float(out_m["sailing_days"]) + float(in_m["sailing_days"]) + 6.0
        mgo_t = float(out_m["fuel_mgo_t"]) + float(in_m["fuel_mgo_t"])
        vlsfo_t = float(out_m["fuel_vlsfo_t"]) + float(in_m["fuel_vlsfo_t"])
        abc_kg = float(out_m["arctic_bc_kg"]) + float(in_m["arctic_bc_kg"])
        tbc_kg = float(out_m["total_bc_kg"]) + float(in_m["total_bc_kg"])
        max_ice = max(float(out_m["max_icec"]), float(in_m["max_icec"]))
        return evaluate_voyage_bep(
            vessel_teu=teu,
            outbound_load_pct=85.0,
            inbound_load_pct=60.0,
            route_type="nsr",
            include_subsidy=False,
            round_trip_days=rt_days,
            fuel_mgo_t_2700=mgo_t,
            fuel_vlsfo_t_2700=vlsfo_t,
            arctic_bc_kg_2700=abc_kg,
            total_bc_kg_2700=tbc_kg,
            max_icec=max_ice,
        )

    out_block = routing_results.get("panstar_2026_outbound", {}).get("strategies", {})
    in_block = routing_results.get("panstar_2026_inbound", {}).get("strategies", {})
    strat_evals: Dict[str, Any] = {}
    for s in ["static_departure", "ai_dynamic_safe", "ai_eco_routing", "oracle_hindsight"]:
        if s in out_block and s in in_block:
            strat_evals[s] = _eval_leg_pair(out_block[s]["metrics"], in_block[s]["metrics"], vessel_teu)

    # Also aggregate freeze-up sweep savings (Sep 15 - Oct 15 where ice dynamics dominate!)
    sweep = routing_results.get("departure_sweep_2026", [])
    freezeup_savings_usd: List[float] = []
    all_sweep_savings_usd: List[float] = []
    escort_avoided_count = 0
    for row in sweep:
        st = row.get("strategies", {})
        if "static_departure" in st and "ai_dynamic_safe" in st:
            sm = st["static_departure"]
            am = st["ai_dynamic_safe"]
            # Evaluate one-way incremental cost difference (scaled to 4,500 TEU)
            s_bep = evaluate_voyage_bep(
                vessel_teu=vessel_teu,
                outbound_load_pct=85.0,
                inbound_load_pct=60.0,
                route_type="nsr",
                round_trip_days=float(sm["sailing_days"]) * 2.0 + 6.0,
                fuel_mgo_t_2700=float(sm["fuel_mgo_t"]) * 2.0,
                fuel_vlsfo_t_2700=float(sm["fuel_vlsfo_t"]) * 2.0,
                max_icec=float(sm["max_icec"]),
            )
            a_bep = evaluate_voyage_bep(
                vessel_teu=vessel_teu,
                outbound_load_pct=85.0,
                inbound_load_pct=60.0,
                route_type="nsr",
                round_trip_days=float(am["sailing_days"]) * 2.0 + 6.0,
                fuel_mgo_t_2700=float(am["fuel_mgo_t"]) * 2.0,
                fuel_vlsfo_t_2700=float(am["fuel_vlsfo_t"]) * 2.0,
                max_icec=float(am["max_icec"]),
            )
            oneway_saving = (s_bep["costs_usd"]["total"] - a_bep["costs_usd"]["total"]) * 0.5
            all_sweep_savings_usd.append(oneway_saving)
            if row.get("departure_date", "") >= "2026-09-10":
                freezeup_savings_usd.append(oneway_saving)
            if float(sm["max_icec"]) >= 0.35 and float(am["max_icec"]) < 0.35:
                escort_avoided_count += 1

    panstar_savings_vs_static = None
    if "static_departure" in strat_evals and "ai_dynamic_safe" in strat_evals:
        diff_usd = strat_evals["static_departure"]["costs_usd"]["total"] - strat_evals["ai_dynamic_safe"]["costs_usd"]["total"]
        panstar_savings_vs_static = {
            "cost_saving_usd": round(diff_usd, 2),
            "cost_saving_krw_eok": round(usd_to_krw_eok(diff_usd, fx), 2),
            "days_saved": round(
                strat_evals["static_departure"]["round_trip_days"] - strat_evals["ai_dynamic_safe"]["round_trip_days"],
                2,
            ),
            "co2_saved_t": round(
                strat_evals["static_departure"]["esg"]["co2_t"] - strat_evals["ai_dynamic_safe"]["esg"]["co2_t"],
                1,
            ),
            "arctic_bc_saved_kg": round(
                strat_evals["static_departure"]["esg"]["arctic_bc_kg"] - strat_evals["ai_dynamic_safe"]["esg"]["arctic_bc_kg"],
                2,
            ),
        }

    eco_vs_static = None
    if "static_departure" in strat_evals and "ai_eco_routing" in strat_evals:
        diff_usd = strat_evals["static_departure"]["costs_usd"]["total"] - strat_evals["ai_eco_routing"]["costs_usd"]["total"]
        eco_vs_static = {
            "cost_saving_usd": round(diff_usd, 2),
            "cost_saving_krw_eok": round(usd_to_krw_eok(diff_usd, fx), 2),
            "co2_saved_t": round(
                strat_evals["static_departure"]["esg"]["co2_t"] - strat_evals["ai_eco_routing"]["esg"]["co2_t"],
                1,
            ),
            "arctic_bc_saved_kg": round(
                strat_evals["static_departure"]["esg"]["arctic_bc_kg"] - strat_evals["ai_eco_routing"]["esg"]["arctic_bc_kg"],
                2,
            ),
        }

    avg_all = float(np.mean(all_sweep_savings_usd)) if all_sweep_savings_usd else 0.0
    max_all = float(np.max(all_sweep_savings_usd)) if all_sweep_savings_usd else 0.0
    avg_freeze = float(np.mean(freezeup_savings_usd)) if freezeup_savings_usd else 0.0
    max_freeze = float(np.max(freezeup_savings_usd)) if freezeup_savings_usd else 0.0

    return {
        "available": True,
        "reference_vessel_teu": vessel_teu,
        "panstar_2026_rt_by_strategy": strat_evals,
        "ai_dynamic_vs_static_panstar_2026": panstar_savings_vs_static,
        "ai_eco_vs_static_panstar_2026": eco_vs_static,
        "sweep_2026_oneway_savings": {
            "num_departures": len(all_sweep_savings_usd),
            "avg_saving_usd": round(avg_all, 2),
            "avg_saving_krw_eok": round(usd_to_krw_eok(avg_all, fx), 2),
            "max_saving_usd": round(max_all, 2),
            "max_saving_krw_eok": round(usd_to_krw_eok(max_all, fx), 2),
            "freezeup_sep_oct_avg_saving_usd": round(avg_freeze, 2),
            "freezeup_sep_oct_avg_saving_krw_eok": round(usd_to_krw_eok(avg_freeze, fx), 2),
            "freezeup_sep_oct_max_saving_usd": round(max_freeze, 2),
            "freezeup_sep_oct_max_saving_krw_eok": round(usd_to_krw_eok(max_freeze, fx), 2),
            "icebreaker_escort_avoided_departures": escort_avoided_count,
        },
    }


# ---------------------------------------------------------------------------
# 3. East Asia 5-Port NSR Hub Competitiveness Matrix (항만 경제성 1)
# ---------------------------------------------------------------------------
BERING_STRAIT_COORD = (65.7, 191.0)
ROTTERDAM_COORD = (51.92, 4.48)

# Common Arctic sea-lane waypoints from Bering Strait to Rotterdam
ARCTIC_LEG_WAYPOINTS: List[Tuple[float, float]] = [
    (65.70, 191.00),   # Bering Strait
    (68.50, 185.00),   # Chukchi Sea
    (70.40, 180.00),   # Long Strait (Wrangel Island)
    (72.20, 162.00),   # East Siberian Sea
    (74.50, 140.00),   # Sannikov Strait
    (76.20, 122.00),   # Laptev Sea
    (77.90, 103.50),   # Vilkitsky Strait
    (75.50, 80.00),    # Kara Sea
    (70.50, 58.00),    # Kara Gate
    (71.20, 36.00),    # Barents Sea
    (71.50, 25.50),    # North Cape
    (65.00, 6.00),     # Norwegian Sea
    (56.00, 4.00),     # North Sea
    (52.125, 4.375),   # Rotterdam approach
]


def compute_port_competitiveness(nsr_arctic_leg_km: Optional[float] = None) -> Dict[str, Any]:
    """Compute East Asia 5-Port NSR Hub Competitiveness Matrix with true spherical distances."""
    arctic_leg_km = (
        float(nsr_arctic_leg_km)
        if nsr_arctic_leg_km is not None
        else polyline_haversine_km(ARCTIC_LEG_WAYPOINTS)
    )

    # Maritime approach waypoints from each East Asian port to Bering Strait (65.7N, 191.0E)
    port_specs: List[Dict[str, Any]] = [
        {
            "id": "busan",
            "name": "Busan New Port",
            "name_kr": "부산항 신항",
            "country": "South Korea",
            "lat": 35.10,
            "lon": 129.04,
            "approach_waypoints": [
                (35.10, 129.04), (35.50, 130.50), (40.50, 135.50),
                (45.75, 142.00), (47.50, 152.00), (54.00, 164.00),
                (61.50, 184.00), BERING_STRAIT_COORD,
            ],
            "suez_distance_km": 20100.0,
            "cape_distance_km": 25000.0,
            "winter_ice_free": True,
            "winter_ice_risk_days": 0,
            "annual_throughput_m_teu": 24.4,
            "transshipment_share_pct": 52.0,
            "transshipment_thc_usd_per_teu": 115.0,
            "avg_turnaround_hours": 14.5,
            "feeder_consolidation_usd_per_teu": 165.0,  # Central to Korea + N.China + W.Japan
            "geopolitical_sanction_status": "Full global P&I / OECD / IMO unrestricted access",
            "scores_base": {
                "ice_free_reliability": 98.0,
                "feeder_efficiency": 96.0,
                "geopolitical_access": 96.0,
            },
        },
        {
            "id": "shanghai",
            "name": "Shanghai (Yangshan)",
            "name_kr": "상하이항 (양산)",
            "country": "China",
            "lat": 31.23,
            "lon": 121.47,
            "approach_waypoints": [
                (31.23, 121.47), (33.50, 126.50), (35.10, 129.50),
                (40.50, 135.50), (45.75, 142.00), (47.50, 152.00),
                (54.00, 164.00), (61.50, 184.00), BERING_STRAIT_COORD,
            ],
            "suez_distance_km": 19500.0,
            "cape_distance_km": 24400.0,
            "winter_ice_free": True,
            "winter_ice_risk_days": 0,
            "annual_throughput_m_teu": 51.5,
            "transshipment_share_pct": 21.0,
            "transshipment_thc_usd_per_teu": 145.0,
            "avg_turnaround_hours": 22.0,  # Higher congestion & tidal window
            "feeder_consolidation_usd_per_teu": 195.0,
            "geopolitical_sanction_status": "Cabotage restrictions for foreign feeders; US/EU tariff friction",
            "scores_base": {
                "ice_free_reliability": 94.0,
                "feeder_efficiency": 85.0,
                "geopolitical_access": 74.0,
            },
        },
        {
            "id": "ningbo",
            "name": "Ningbo-Zhoushan",
            "name_kr": "닝보-저우산항",
            "country": "China",
            "lat": 29.87,
            "lon": 121.88,
            "approach_waypoints": [
                (29.87, 121.88), (33.20, 126.80), (35.10, 129.50),
                (40.50, 135.50), (45.75, 142.00), (47.50, 152.00),
                (54.00, 164.00), (61.50, 184.00), BERING_STRAIT_COORD,
            ],
            "suez_distance_km": 19300.0,
            "cape_distance_km": 24200.0,
            "winter_ice_free": True,
            "winter_ice_risk_days": 0,
            "annual_throughput_m_teu": 39.3,
            "transshipment_share_pct": 18.0,
            "transshipment_thc_usd_per_teu": 140.0,
            "avg_turnaround_hours": 21.5,
            "feeder_consolidation_usd_per_teu": 210.0,
            "geopolitical_sanction_status": "Cabotage restrictions; farther south from NSR corridor",
            "scores_base": {
                "ice_free_reliability": 94.0,
                "feeder_efficiency": 83.0,
                "geopolitical_access": 74.0,
            },
        },
        {
            "id": "tokyo",
            "name": "Tokyo / Yokohama",
            "name_kr": "도쿄/요코하마항",
            "country": "Japan",
            "lat": 35.62,
            "lon": 139.78,
            "approach_waypoints": [
                (35.62, 139.78), (38.00, 143.00), (44.00, 150.00),
                (53.00, 164.00), (61.50, 184.00), BERING_STRAIT_COORD,
            ],
            "suez_distance_km": 20800.0,
            "cape_distance_km": 25700.0,
            "winter_ice_free": True,
            "winter_ice_risk_days": 0,
            "annual_throughput_m_teu": 7.7,
            "transshipment_share_pct": 12.0,
            "transshipment_thc_usd_per_teu": 205.0,  # High labor & port dues
            "avg_turnaround_hours": 18.0,
            "feeder_consolidation_usd_per_teu": 245.0,  # Off-axis from China/Korea cargo
            "geopolitical_sanction_status": "Full global P&I / OECD / IMO unrestricted access",
            "scores_base": {
                "ice_free_reliability": 96.0,
                "feeder_efficiency": 70.0,
                "geopolitical_access": 94.0,
            },
        },
        {
            "id": "vladivostok",
            "name": "Vladivostok",
            "name_kr": "블라디보스토크항",
            "country": "Russia",
            "lat": 43.12,
            "lon": 131.89,
            "approach_waypoints": [
                (43.12, 131.89), (45.75, 142.00), (47.50, 152.00),
                (54.00, 164.00), (61.50, 184.00), BERING_STRAIT_COORD,
            ],
            "suez_distance_km": 21100.0,
            "cape_distance_km": 26000.0,
            "winter_ice_free": False,
            "winter_ice_risk_days": 95,  # Dec-Mar fast ice in Peter the Great Gulf
            "annual_throughput_m_teu": 1.6,
            "transshipment_share_pct": 8.0,
            "transshipment_thc_usd_per_teu": 190.0,
            "avg_turnaround_hours": 38.0,  # Severe crane/berth & customs bottleneck
            "feeder_consolidation_usd_per_teu": 310.0,  # High sanction/insurance & sparse feeders
            "geopolitical_sanction_status": "Restricted: EU/US sanctions, Western P&I & mainline exclusions",
            "scores_base": {
                "ice_free_reliability": 48.0,
                "feeder_efficiency": 36.0,
                "geopolitical_access": 18.0,
            },
        },
    ]

    # Reference 4,500 TEU mainline NSR marginal distance cost ($/TEU per 1,000 km)
    # (~$1,680 ocean cost per laden TEU over ~13,800 km -> ~$122/TEU per 1,000 km;
    # incremental voyage distance cost is ~60% variable fuel + TC = ~$72/TEU per 1,000 km)
    mainline_var_usd_per_teu_per_1000km = 72.0
    busan_nsr_ref_km = polyline_haversine_km(port_specs[0]["approach_waypoints"]) + arctic_leg_km

    rows: List[Dict[str, Any]] = []
    for sp in port_specs:
        gc_bering_km = haversine_km(sp["lat"], sp["lon"], BERING_STRAIT_COORD[0], BERING_STRAIT_COORD[1])
        sea_bering_km = polyline_haversine_km(sp["approach_waypoints"])
        nsr_total_km = sea_bering_km + arctic_leg_km
        suez_km = float(sp["suez_distance_km"])
        cape_km = float(sp["cape_distance_km"])

        dist_saving_vs_suez_km = suez_km - nsr_total_km
        dist_saving_vs_suez_pct = dist_saving_vs_suez_km / suez_km * 100.0

        # Effective sailing days one-way (NSR avg ~14.2 kn = 631 km/day; Suez 14.5 kn + 1.5d wait = 582 km/day)
        nsr_days_oneway = nsr_total_km / (14.2 * KM_PER_NM * 24.0)
        suez_days_oneway = suez_km / (14.5 * KM_PER_NM * 24.0) + 1.8
        days_saved_vs_suez = suez_days_oneway - nsr_days_oneway

        # Consolidated East Asia Hub Transshipment Cost ($/TEU)
        # = Feeder consolidation + Port T/S THC + Turnaround delay + Mainline NSR delta vs Busan
        turnaround_cost_usd = (sp["avg_turnaround_hours"] / 24.0) * 28.0  # ~$28/TEU-day vessel+cargo dwell
        mainline_delta_usd = (nsr_total_km - busan_nsr_ref_km) / 1000.0 * mainline_var_usd_per_teu_per_1000km
        sanction_risk_premium_usd = 0.0 if sp["id"] in ("busan", "tokyo") else (45.0 if sp["id"] in ("shanghai", "ningbo") else 260.0)
        consolidated_hub_cost_usd_per_teu = (
            sp["feeder_consolidation_usd_per_teu"]
            + sp["transshipment_thc_usd_per_teu"]
            + turnaround_cost_usd
            + max(-95.0, mainline_delta_usd)
            + sanction_risk_premium_usd
        )

        # Normalized 0-100 subscores
        # (a) NSR Distance Advantage Score: maps saving_pct [20%..42%] -> [62..96]
        dist_score = max(40.0, min(98.0, 45.0 + dist_saving_vs_suez_pct * 1.35))
        # (e) Hub Cost Competitiveness Score: lower $/TEU is better ($280 -> 96, $750 -> 25)
        cost_score = max(15.0, min(98.0, 100.0 - (consolidated_hub_cost_usd_per_teu - 270.0) * 0.16))

        ice_score = sp["scores_base"]["ice_free_reliability"]
        feeder_score = sp["scores_base"]["feeder_efficiency"]
        geo_score = sp["scores_base"]["geopolitical_access"]

        # Weighted Composite NSR Hub Index (100 max)
        # Weights: Distance 20%, Ice-Free 15%, Feeder/Efficiency 25%, Geopolitical 20%, Hub Cost 20%
        composite = (
            0.20 * dist_score
            + 0.15 * ice_score
            + 0.25 * feeder_score
            + 0.20 * geo_score
            + 0.20 * cost_score
        )

        rows.append(
            {
                "id": sp["id"],
                "name": sp["name"],
                "name_kr": sp["name_kr"],
                "name_ko": sp["name_kr"],
                "port_ko": sp["name_kr"],
                "country": sp["country"],
                "lat": sp["lat"],
                "lon": sp["lon"],
                "gc_to_bering_km": round(gc_bering_km, 1),
                "gc_to_bering_nm": round(gc_bering_km * NM_PER_KM, 1),
                "sea_to_bering_km": round(sea_bering_km, 1),
                "nsr_to_rotterdam_km": round(nsr_total_km, 1),
                "nsr_to_rotterdam_nm": round(nsr_total_km * NM_PER_KM, 1),
                "nsr_dist_nm": round(nsr_total_km * NM_PER_KM, 1),
                "suez_to_rotterdam_km": round(suez_km, 1),
                "cape_to_rotterdam_km": round(cape_km, 1),
                "dist_saving_vs_suez_km": round(dist_saving_vs_suez_km, 1),
                "dist_saving_vs_suez_pct": round(dist_saving_vs_suez_pct, 1),
                "suez_saving_pct": round(dist_saving_vs_suez_pct, 1),
                "nsr_days_oneway": round(nsr_days_oneway, 1),
                "suez_days_oneway": round(suez_days_oneway, 1),
                "days_saved_vs_suez": round(days_saved_vs_suez, 1),
                "winter_ice_free": sp["winter_ice_free"],
                "winter_ice_risk_days": sp["winter_ice_risk_days"],
                "annual_throughput_m_teu": sp["annual_throughput_m_teu"],
                "transshipment_share_pct": sp["transshipment_share_pct"],
                "transshipment_thc_usd_per_teu": sp["transshipment_thc_usd_per_teu"],
                "avg_turnaround_hours": sp["avg_turnaround_hours"],
                "consolidated_hub_cost_usd_per_teu": round(consolidated_hub_cost_usd_per_teu, 1),
                "transshipment_score": round(feeder_score, 1),
                "bunkering_repair_score": round(0.5 * ice_score + 0.5 * cost_score, 1),
                "composite_score": round(composite, 1),
                "hub_cost_breakdown_usd": {
                    "feeder_consolidation": sp["feeder_consolidation_usd_per_teu"],
                    "transshipment_thc": sp["transshipment_thc_usd_per_teu"],
                    "turnaround_dwell": round(turnaround_cost_usd, 1),
                    "mainline_distance_delta": round(mainline_delta_usd, 1),
                    "sanction_risk_premium": sanction_risk_premium_usd,
                },
                "geopolitical_sanction_status": sp["geopolitical_sanction_status"],
                "scores": {
                    "nsr_distance_advantage": round(dist_score, 1),
                    "winter_ice_free_reliability": round(ice_score, 1),
                    "feeder_turnaround_efficiency": round(feeder_score, 1),
                    "geopolitical_accessibility": round(geo_score, 1),
                    "hub_cost_competitiveness": round(cost_score, 1),
                    "composite_hub_index": round(composite, 1),
                },
            }
        )

    rows.sort(key=lambda r: r["scores"]["composite_hub_index"], reverse=True)
    for rank, row in enumerate(rows, start=1):
        row["rank"] = rank

    return {
        "bering_strait_reference": {"lat": BERING_STRAIT_COORD[0], "lon": BERING_STRAIT_COORD[1]},
        "arctic_leg_bering_to_rotterdam_km": round(arctic_leg_km, 1),
        "scoring_weights": {
            "nsr_distance_advantage": 0.20,
            "winter_ice_free_reliability": 0.15,
            "feeder_turnaround_efficiency": 0.25,
            "geopolitical_accessibility": 0.20,
            "hub_cost_competitiveness": 0.20,
        },
        "ports": rows,
        "key_finding": (
            f"Busan New Port ranks #1 (Index {rows[0]['scores']['composite_hub_index']}/100) "
            f"with the lowest East Asia NSR consolidation cost (${rows[0]['consolidated_hub_cost_usd_per_teu']}/TEU), "
            f"combining year-round ice-free deep-water access, 52% transshipment scale, unrestricted global P&I coverage, "
            f"and ~{rows[0]['dist_saving_vs_suez_km']:,.0f} km ({rows[0]['dist_saving_vs_suez_pct']}%) distance savings vs Suez."
        ),
    }


# ---------------------------------------------------------------------------
# 4. Cargo Time-Value / Inventory Holding Savings (항만 경제성 2)
# ---------------------------------------------------------------------------
def compute_cargo_time_value(
    nsr_oneway_days: Optional[float] = None,
    suez_oneway_days: Optional[float] = None,
    cape_oneway_days: Optional[float] = None,
    nsr_physics: Optional[Dict[str, float]] = None,
) -> Dict[str, Any]:
    """Compute working-capital / inventory holding savings from faster NSR transit."""
    rp_nsr = FORMULA_PARAMS["routes"]["nsr"]
    rp_suez = FORMULA_PARAMS["routes"]["suez"]
    rp_cape = FORMULA_PARAMS["routes"]["cape"]

    d_nsr = float(rp_nsr["oneway_sailing_days"] if nsr_oneway_days is None else nsr_oneway_days)
    d_suez = float(rp_suez["oneway_sailing_days"] if suez_oneway_days is None else suez_oneway_days)
    d_cape = float(rp_cape["oneway_sailing_days"] if cape_oneway_days is None else cape_oneway_days)

    days_saved_suez = max(0.0, d_suez - d_nsr)
    days_saved_cape = max(0.0, d_cape - d_nsr)

    nsr_phys_kwargs: Dict[str, Any] = {}
    if nsr_physics is not None:
        nsr_phys_kwargs = {
            "round_trip_days": float(nsr_physics.get("round_trip_days", 50.0)),
            "fuel_mgo_t_2700": float(nsr_physics.get("fuel_mgo_t", 1480.0)),
            "fuel_vlsfo_t_2700": float(nsr_physics.get("fuel_vlsfo_t", 1070.0)),
            "max_icec": float(nsr_physics.get("max_icec", 0.22)),
        }

    # Real-world market benchmark: 14,000 TEU ULCV on Suez / Cape (85% out / 50% in)
    b_suez_ulcv = evaluate_voyage_bep(vessel_teu=14000, outbound_load_pct=85.0, inbound_load_pct=50.0, route_type="suez")
    b_cape_ulcv = evaluate_voyage_bep(vessel_teu=14000, outbound_load_pct=85.0, inbound_load_pct=50.0, route_type="cape")
    ulcv_suez_cpt = float(b_suez_ulcv["cost_per_laden_teu_usd"])
    ulcv_cape_cpt = float(b_cape_ulcv["cost_per_laden_teu_usd"])

    # Compute NSR vs Suez / Cape ocean cost premium per laden TEU across vessel sizes (at 85% out / 50% in)
    ocean_premium_by_teu: Dict[int, Dict[str, float]] = {}
    for teu in [2700, 3500, 4500, 5500, 6500]:
        b_nsr = evaluate_voyage_bep(vessel_teu=teu, outbound_load_pct=85.0, inbound_load_pct=50.0, route_type="nsr", **nsr_phys_kwargs)
        b_suez = evaluate_voyage_bep(vessel_teu=teu, outbound_load_pct=85.0, inbound_load_pct=50.0, route_type="suez")
        b_cape = evaluate_voyage_bep(vessel_teu=teu, outbound_load_pct=85.0, inbound_load_pct=50.0, route_type="cape")
        ocean_premium_by_teu[teu] = {
            "nsr_cost_per_teu_usd": b_nsr["cost_per_laden_teu_usd"],
            "suez_cost_per_teu_usd": b_suez["cost_per_laden_teu_usd"],
            "cape_cost_per_teu_usd": b_cape["cost_per_laden_teu_usd"],
            "suez_ulcv_14000_cost_per_teu_usd": ulcv_suez_cpt,
            "cape_ulcv_14000_cost_per_teu_usd": ulcv_cape_cpt,
            "nsr_minus_suez_usd": round(b_nsr["cost_per_laden_teu_usd"] - b_suez["cost_per_laden_teu_usd"], 2),
            "nsr_minus_cape_usd": round(b_nsr["cost_per_laden_teu_usd"] - b_cape["cost_per_laden_teu_usd"], 2),
            "nsr_minus_suez_ulcv_usd": round(b_nsr["cost_per_laden_teu_usd"] - ulcv_suez_cpt, 2),
            "nsr_minus_cape_ulcv_usd": round(b_nsr["cost_per_laden_teu_usd"] - ulcv_cape_cpt, 2),
        }

    # Evaluate each cargo tier
    tier_results: List[Dict[str, Any]] = []
    for t in FORMULA_PARAMS["cargo_time_value"]["tiers"]:
        val = float(t["value_usd_per_teu"])
        rate = float(t["annual_carry_rate"])
        sav_suez = val * rate * (days_saved_suez / 365.0)
        sav_cape = val * rate * (days_saved_cape / 365.0)

        # Net shipper+carrier value per TEU (Time-Value Savings - Ocean Cost Premium)
        net_vs_suez_2700 = sav_suez - ocean_premium_by_teu[2700]["nsr_minus_suez_usd"]
        net_vs_suez_4500 = sav_suez - ocean_premium_by_teu[4500]["nsr_minus_suez_usd"]
        net_vs_suez_ulcv_2700 = sav_suez - ocean_premium_by_teu[2700]["nsr_minus_suez_ulcv_usd"]
        net_vs_suez_ulcv_4500 = sav_suez - ocean_premium_by_teu[4500]["nsr_minus_suez_ulcv_usd"]
        net_vs_cape_ulcv_2700 = sav_cape - ocean_premium_by_teu[2700]["nsr_minus_cape_ulcv_usd"]
        net_vs_cape_ulcv_4500 = sav_cape - ocean_premium_by_teu[4500]["nsr_minus_cape_ulcv_usd"]

        tier_results.append(
            {
                "id": t["id"],
                "name": t["name"],
                "name_kr": t["name_kr"],
                "value_usd_per_teu": val,
                "annual_carry_rate_pct": round(rate * 100.0, 1),
                "time_value_saving_vs_suez_usd_per_teu": round(sav_suez, 2),
                "time_value_saving_vs_cape_usd_per_teu": round(sav_cape, 2),
                "net_value_vs_suez_at_2700_teu_usd": round(net_vs_suez_2700, 2),
                "net_value_vs_suez_at_4500_teu_usd": round(net_vs_suez_4500, 2),
                "net_value_vs_suez_ulcv_at_2700_teu_usd": round(net_vs_suez_ulcv_2700, 2),
                "net_value_vs_suez_ulcv_at_4500_teu_usd": round(net_vs_suez_ulcv_4500, 2),
                "net_value_vs_cape_ulcv_at_2700_teu_usd": round(net_vs_cape_ulcv_2700, 2),
                "net_value_vs_cape_ulcv_at_4500_teu_usd": round(net_vs_cape_ulcv_4500, 2),
                "viable_today_on_2700_vs_suez": bool(net_vs_suez_2700 > 0.0),
                "viable_today_on_2700_vs_suez_ulcv": bool(net_vs_suez_ulcv_2700 > 0.0),
                "viable_on_4500_vs_suez_ulcv": bool(net_vs_suez_ulcv_4500 > 0.0),
                "viable_today_on_2700_vs_cape_ulcv": bool(net_vs_cape_ulcv_2700 > 0.0),
            }
        )

    # Break-even cargo value ($/TEU) at default 14%/yr carry rate vs 14,000 TEU Suez/Cape ULCV
    def_rate = float(FORMULA_PARAMS["cargo_time_value"]["default_annual_carry_rate"])
    bep_cargo_value_by_teu: Dict[str, Dict[str, Any]] = {}
    for teu, prem in ocean_premium_by_teu.items():
        p_suez_ulcv = prem["nsr_minus_suez_ulcv_usd"]
        p_cape_ulcv = prem["nsr_minus_cape_ulcv_usd"]
        bep_val_suez = (
            0.0 if p_suez_ulcv <= 0.0 else (p_suez_ulcv / (def_rate * (days_saved_suez / 365.0)) if days_saved_suez > 0 else None)
        )
        bep_val_cape = (
            0.0 if p_cape_ulcv <= 0.0 else (p_cape_ulcv / (def_rate * (days_saved_cape / 365.0)) if days_saved_cape > 0 else None)
        )
        bep_cargo_value_by_teu[str(teu)] = {
            "nsr_ocean_premium_vs_same_size_suez_usd": prem["nsr_minus_suez_usd"],
            "nsr_ocean_premium_vs_suez_ulcv_14000_usd": p_suez_ulcv,
            "nsr_ocean_premium_vs_cape_ulcv_14000_usd": p_cape_ulcv,
            "bep_cargo_value_vs_suez_ulcv_usd": round(bep_val_suez, 0) if bep_val_suez is not None else None,
            "bep_cargo_value_vs_cape_ulcv_usd": round(bep_val_cape, 0) if bep_val_cape is not None else None,
        }

    return {
        "transit_days": {
            "nsr_oneway": round(d_nsr, 2),
            "suez_oneway": round(d_suez, 2),
            "cape_oneway": round(d_cape, 2),
            "days_saved_vs_suez": round(days_saved_suez, 2),
            "days_saved_vs_cape": round(days_saved_cape, 2),
        },
        "suez_ulcv_14000_benchmark_cost_per_teu_usd": ulcv_suez_cpt,
        "cape_ulcv_14000_benchmark_cost_per_teu_usd": ulcv_cape_cpt,
        "formula_equation": "time_value_usd_per_teu = cargo_value_usd * annual_carry_rate * (days_saved / 365)",
        "default_annual_carry_rate_pct": round(def_rate * 100.0, 1),
        "tiers": tier_results,
        "bep_cargo_value_by_vessel_teu": bep_cargo_value_by_teu,
    }


# ---------------------------------------------------------------------------
# 5. Busan Port Value-Added Economic Impact (해양수도 부산 항만서비스 3.0)
# ---------------------------------------------------------------------------
def compute_busan_port_impact(nsr_physics: Optional[Dict[str, float]] = None) -> Dict[str, Any]:
    """Model Busan Port value-added & maritime cluster impact across 2026 -> 2030 -> 2040."""
    fx = float(FORMULA_PARAMS["fx_krw_per_usd"])
    ref_teu = float(FORMULA_PARAMS["ref_teu"])
    s_exp_fuel = float(FORMULA_PARAMS["scale_exp_fuel"])
    regional_multiplier = 1.85  # KMI / Bank of Korea Busan maritime production inducement multiplier

    # Base 2,700 TEU round-trip fuel consumption (tonnes)
    base_mgo_t = float(nsr_physics.get("fuel_mgo_t", 1480.0)) if nsr_physics else 1480.0
    base_vlsfo_t = float(nsr_physics.get("fuel_vlsfo_t", 1070.0)) if nsr_physics else 1070.0
    base_rt_fuel_t = base_mgo_t + base_vlsfo_t

    scenarios_spec = [
        {
            "id": "2026_pilot",
            "year": 2026,
            "label": "2026 Pilot Trial",
            "label_kr": "2026 시범운항 (실증)",
            "round_trips_per_year": 1,
            "avg_vessel_teu": 2700,
            "outbound_load_pct": 27.3,
            "inbound_load_pct": 0.0,
            "empty_teu_per_rt": 1743.0,
            "transshipment_feeder_ratio": 0.15,  # Pilot direct cargo mostly
            "port_revenue_per_teu_move_usd": 135.0,  # Terminal THC + port dues + tug/pilotage
            "busan_bunkering_capture_share": 0.75,   # Takes 75% of Arctic fuel at Busan
            "eco_fuel_blended_price_usd_per_t": 800.0,  # MGO / low-sulfur blend
            "eco_fuel_mix": "85% MGO / 15% VLSFO",
            "mro_polar_service_usd_per_rt": 240000.0,   # Polar prep, inspection, chandlery, crew
            "jobs_per_krw_100eok": 52.0,
        },
        {
            "id": "2030_regular",
            "year": 2030,
            "label": "2030 Regular Summer Liner",
            "label_kr": "2030 하계 정기항로 (7~10월)",
            "round_trips_per_year": 30,
            "avg_vessel_teu": 4500,
            "outbound_load_pct": 85.0,
            "inbound_load_pct": 55.0,
            "empty_teu_per_rt": None,  # Computed as abs(out - in)
            "transshipment_feeder_ratio": 0.48,  # Busan New Port East Asia hub consolidation
            "port_revenue_per_teu_move_usd": 145.0,
            "busan_bunkering_capture_share": 0.80,
            "eco_fuel_blended_price_usd_per_t": 890.0,  # MGO + LNG + Green Methanol blend
            "eco_fuel_mix": "55% MGO / 30% LNG / 15% Green Methanol",
            "mro_polar_service_usd_per_rt": 310000.0,   # Ice-class MRO, polar logistics, AI nav ops
            "jobs_per_krw_100eok": 52.0,
        },
        {
            "id": "2040_expanded",
            "year": 2040,
            "label": "2040 Expanded Arctic Hub",
            "label_kr": "2040 북극항로 글로벌 거점허브",
            "round_trips_per_year": 150,
            "avg_vessel_teu": 5500,
            "outbound_load_pct": 88.0,
            "inbound_load_pct": 68.0,
            "empty_teu_per_rt": None,
            "transshipment_feeder_ratio": 0.55,  # Dominant NE Asia Arctic T/S mega-hub
            "port_revenue_per_teu_move_usd": 155.0,
            "busan_bunkering_capture_share": 0.85,
            "eco_fuel_blended_price_usd_per_t": 980.0,  # High Green Methanol / e-Fuel share
            "eco_fuel_mix": "25% MGO / 30% Bio-LNG / 45% Green Methanol",
            "mro_polar_service_usd_per_rt": 420000.0,   # Full Polar MRO dock, Arctic finance/insurance
            "jobs_per_krw_100eok": 52.0,
        },
    ]

    scenarios_out: List[Dict[str, Any]] = []
    for sc in scenarios_spec:
        rt = int(sc["round_trips_per_year"])
        teu = float(sc["avg_vessel_teu"])
        out_teu = teu * (sc["outbound_load_pct"] / 100.0)
        in_teu = teu * (sc["inbound_load_pct"] / 100.0)
        empty_teu = float(sc["empty_teu_per_rt"]) if sc["empty_teu_per_rt"] is not None else abs(out_teu - in_teu)

        # Busan port handles outbound loading + inbound discharge + empty moves + transshipment feeder moves
        mainline_teu_per_rt = out_teu + in_teu + empty_teu
        ts_feeder_teu_per_rt = (out_teu + in_teu) * sc["transshipment_feeder_ratio"] * 2.0  # Feeder unload + mainline load
        annual_teu_moves = rt * (mainline_teu_per_rt + ts_feeder_teu_per_rt)
        annual_laden_teu = rt * (out_teu + in_teu)

        # 1. Container Handling & Transshipment Revenue
        handling_rev_usd = annual_teu_moves * sc["port_revenue_per_teu_move_usd"]

        # 2. Eco-Fuel Bunkering Demand & Revenue
        rt_fuel_t = base_rt_fuel_t * ((teu / ref_teu) ** s_exp_fuel)
        bunkering_tonnes = rt * rt_fuel_t * sc["busan_bunkering_capture_share"]
        bunkering_gross_usd = bunkering_tonnes * sc["eco_fuel_blended_price_usd_per_t"]
        # Direct local port value-added from bunkering (supply margin + STS barge + terminal storage = 22% of gross)
        bunkering_va_usd = bunkering_gross_usd * 0.22

        # 3. Ice-Class Ship Repair / MRO / Polar Logistics Services
        mro_polar_usd = rt * sc["mro_polar_service_usd_per_rt"]

        # 4. Totals (Gross Direct Port Turnover & Pure Local Value-Added & Regional Impact)
        total_direct_turnover_usd = handling_rev_usd + bunkering_gross_usd + mro_polar_usd
        total_local_va_usd = handling_rev_usd + bunkering_va_usd + mro_polar_usd
        total_regional_impact_usd = total_local_va_usd * regional_multiplier

        handling_eok = usd_to_krw_eok(handling_rev_usd, fx)
        bunkering_gross_eok = usd_to_krw_eok(bunkering_gross_usd, fx)
        bunkering_va_eok = usd_to_krw_eok(bunkering_va_usd, fx)
        mro_polar_eok = usd_to_krw_eok(mro_polar_usd, fx)
        direct_turnover_eok = usd_to_krw_eok(total_direct_turnover_usd, fx)
        local_va_eok = usd_to_krw_eok(total_local_va_usd, fx)
        regional_impact_eok = usd_to_krw_eok(total_regional_impact_usd, fx)
        est_jobs = int(round((regional_impact_eok / 100.0) * sc["jobs_per_krw_100eok"]))

        scenarios_out.append(
            {
                "id": sc["id"],
                "year": sc["year"],
                "label": sc["label"],
                "label_kr": sc["label_kr"],
                "stage_ko": sc["label_kr"],
                "round_trips_per_year": rt,
                "annual_calls": rt * 2,  # Outbound + inbound Busan port calls per RT
                "avg_vessel_teu": int(teu),
                "annual_laden_teu": round(annual_laden_teu, 0),
                "nsr_teu": int(round(annual_teu_moves)),
                "annual_port_teu_moves": round(annual_teu_moves, 0),
                "bunkering_tonnes": round(bunkering_tonnes, 0),
                "eco_fuel_mix": sc["eco_fuel_mix"],
                # Direct dashboard-friendly top-level 억원 fields
                "transshipment_eok": round(handling_eok, 1),
                "bunkering_eok": round(bunkering_va_eok, 1),
                "bunkering_gross_eok": round(bunkering_gross_eok, 1),
                "repair_eok": round(mro_polar_eok, 1),
                "total_eok": round(regional_impact_eok, 1),
                "revenue_krw_eok": {
                    "container_handling_ts": round(handling_eok, 1),
                    "eco_bunkering_gross": round(bunkering_gross_eok, 1),
                    "eco_bunkering_value_added": round(bunkering_va_eok, 1),
                    "mro_polar_services": round(mro_polar_eok, 1),
                    "total_direct_port_turnover": round(direct_turnover_eok, 1),
                    "total_direct_local_value_added": round(local_va_eok, 1),
                    "total_regional_economic_impact": round(regional_impact_eok, 1),
                },
                "revenue_usd_m": {
                    "container_handling_ts": round(handling_rev_usd / 1e6, 2),
                    "eco_bunkering_gross": round(bunkering_gross_usd / 1e6, 2),
                    "eco_bunkering_value_added": round(bunkering_va_usd / 1e6, 2),
                    "mro_polar_services": round(mro_polar_usd / 1e6, 2),
                    "total_direct_port_turnover": round(total_direct_turnover_usd / 1e6, 2),
                    "total_regional_economic_impact": round(total_regional_impact_usd / 1e6, 2),
                },
                "estimated_jobs": est_jobs,
            }
        )

    return {
        "initiative": "해양수도 부산 항만서비스 3.0 — NSR Arctic Maritime Cluster",
        "regional_multiplier": regional_multiplier,
        "bunkering_local_va_ratio": 0.22,
        "scenarios": scenarios_out,
    }


# ---------------------------------------------------------------------------
# Master Builder for outputs/bep_analysis.json
# ---------------------------------------------------------------------------
def build_full_bep_analysis(routing_results: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """Assemble the complete BEP + Port Economics analysis payload."""
    nsr_physics: Optional[Dict[str, float]] = None
    nsr_oneway_days: Optional[float] = None
    nsr_arctic_leg_km: Optional[float] = None

    if routing_results is not None:
        out_ai = routing_results.get("panstar_2026_outbound", {}).get("strategies", {}).get("ai_dynamic_safe", {})
        in_ai = routing_results.get("panstar_2026_inbound", {}).get("strategies", {}).get("ai_dynamic_safe", {})
        if out_ai and in_ai:
            om = out_ai["metrics"]
            im = in_ai["metrics"]
            nsr_oneway_days = float(om["sailing_days"])
            nsr_physics = {
                "round_trip_days": round(float(om["sailing_days"]) + float(im["sailing_days"]) + 6.0, 2),
                "fuel_mgo_t": round(float(om["fuel_mgo_t"]) + float(im["fuel_mgo_t"]), 1),
                "fuel_vlsfo_t": round(float(om["fuel_vlsfo_t"]) + float(im["fuel_vlsfo_t"]), 1),
                "arctic_bc_kg": round(float(om["arctic_bc_kg"]) + float(im["arctic_bc_kg"]), 2),
                "total_bc_kg": round(float(om["total_bc_kg"]) + float(im["total_bc_kg"]), 2),
                "max_icec": round(max(float(om["max_icec"]), float(im["max_icec"])), 3),
            }

    formula_params = get_formula_params()
    if nsr_physics is not None:
        formula_params["router_calibrated_2026_nsr"] = nsr_physics

    pc_full = compute_port_competitiveness(nsr_arctic_leg_km)
    bpi_full = compute_busan_port_impact(nsr_physics)
    cal = evaluate_panstar_2026_calibration(nsr_physics)
    hm = compute_bep_heatmap_2d(nsr_physics, outbound_load_pct=85.0, include_subsidy=False)

    return {
        "formula_params": formula_params,
        "params": {
            "krw_per_usd": formula_params["fx_krw_per_usd"],
            "nsr_dist_nm": round(formula_params["routes"]["nsr"]["oneway_distance_nm"], 1),
            "suez_dist_nm": round(formula_params["routes"]["suez"]["oneway_distance_nm"], 1),
            "cape_dist_nm": round(formula_params["routes"]["cape"]["oneway_distance_nm"], 1),
            "nsr_days_rt": formula_params["routes"]["nsr"]["round_trip_days"],
            "suez_days_rt": formula_params["routes"]["suez"]["round_trip_days"],
            "cape_days_rt": formula_params["routes"]["cape"]["round_trip_days"],
            "freight_out_usd_per_teu": formula_params["outbound_rate_usd_per_teu"],
            "freight_in_usd_per_teu": formula_params["inbound_rate_usd_per_teu"],
            "mgo_usd_per_mt": formula_params["mgo_price_usd_per_t"],
            "vlsfo_usd_per_mt": formula_params["vlsfo_price_usd_per_t"],
            "eu_ets_usd_per_t_co2": formula_params["eu_ets_carbon_price_usd_per_t"],
            "cargo_holding_apr": formula_params["cargo_time_value"]["default_annual_carry_rate"],
        },
        "bep_headline_ko": (
            f"2026 팬스타 아크로 실증(2,700 TEU, 복화 0%)은 보조금 반영 시 {cal['with_subsidy']['net_profit_krw_eok']:+.1f}억원 "
            f"(미반영 {cal['without_subsidy']['net_profit_krw_eok']:+.1f}억원) 적자이나, "
            f"4,500 TEU 내빙선 + 유럽 복화 {hm['bep_backhaul_pct_by_teu']['4500']}% 이상 확보 시 순수 상업 흑자(BEP) 달성."
        ),
        "panstar_2026_calibration": cal,
        "heatmap_2d": hm,
        "heatmap_2d_conservative": compute_bep_heatmap_2d(nsr_physics, outbound_load_pct=75.0, include_subsidy=False),
        "route_comparison_curves": compute_route_comparison_curves(nsr_physics),
        "ai_routing_economic_value": compute_ai_routing_economic_value(routing_results),
        # List formats directly consumed by 05_build_dashboard.py + full metadata objects
        "port_competitiveness": pc_full["ports"],
        "port_competitiveness_meta": {k: v for k, v in pc_full.items() if k != "ports"},
        "cargo_time_value": compute_cargo_time_value(nsr_oneway_days=nsr_oneway_days, nsr_physics=nsr_physics),
        "busan_port_impact": bpi_full["scenarios"],
        "busan_port_impact_meta": {k: v for k, v in bpi_full.items() if k != "scenarios"},
    }


# ---------------------------------------------------------------------------
# Self-Contained Unit Tests
# ---------------------------------------------------------------------------
def run_bep_unit_tests(verbose: bool = True) -> Dict[str, Any]:
    """Run strict numerical & calibration unit tests on BEP + Port Economics."""
    analysis = build_full_bep_analysis(routing_results=None)

    # 1. Verify Panstar Acro 2026 calibration (~-40B KRW with subsidy, ~-78B KRW without)
    cal = analysis["panstar_2026_calibration"]
    loss_no_sub = cal["without_subsidy"]["net_profit_krw_eok"]
    loss_with_sub = cal["with_subsidy"]["net_profit_krw_eok"]
    assert -81.0 <= loss_no_sub <= -75.0, f"Expected ~-78B KRW without subsidy, got {loss_no_sub}"
    assert -43.0 <= loss_with_sub <= -37.0, f"Expected ~-40B KRW with subsidy, got {loss_with_sub}"
    assert abs((loss_with_sub - loss_no_sub) - 38.0) < 0.05, "Subsidy delta must equal 38.0 억원"
    assert cal["without_subsidy"]["costs_usd"]["icebreaker_escort"] == 0.0, "Solo Arc4 <0.35 ice must have $0 escort fee"

    # 2. Verify icebreaker tier activation
    esc1 = evaluate_voyage_bep(vessel_teu=2700, outbound_load_pct=85, inbound_load_pct=50, max_icec=0.40)
    esc2 = evaluate_voyage_bep(vessel_teu=2700, outbound_load_pct=85, inbound_load_pct=50, max_icec=0.58)
    assert esc1["costs_usd"]["icebreaker_escort"] > 0.0
    assert esc2["costs_usd"]["icebreaker_escort"] > esc1["costs_usd"]["icebreaker_escort"]

    # 3. Verify economies of scale & back-haul monotonicity in 2D heatmap
    hm = analysis["heatmap_2d"]
    mat = np.array(hm["profit_krw_eok_matrix"])
    assert mat.shape == (5, 7), f"Expected (5, 7) heatmap, got {mat.shape}"
    assert np.all(np.diff(mat, axis=1) > 0), "Profit must strictly increase with back-haul load %"
    # At 60% back-haul, profit should increase with vessel size
    assert np.all(np.diff(mat[:, 4]) > 0), "Profit at 60% back-haul must increase with vessel TEU"
    assert mat[0, 0] < 0 and mat[-1, -1] > 0, "Heatmap must span loss (2700 TEU/0%) to profit (6500 TEU/90%)"

    # 4. Verify East Asia 5-Port Hub Competitiveness Matrix
    pc_list = analysis["port_competitiveness"]
    assert len(pc_list) == 5
    assert pc_list[0]["id"] == "busan", f"Expected Busan #1 NSR hub, got {pc_list[0]['id']}"
    busan_row = pc_list[0]
    assert 12500 <= busan_row["nsr_to_rotterdam_km"] <= 14800, f"Unrealistic Busan NSR dist: {busan_row['nsr_to_rotterdam_km']}"

    # 5. Verify Cargo Time-Value calculations
    ctv = analysis["cargo_time_value"]
    tiers = {t["id"]: t for t in ctv["tiers"]}
    assert tiers["ev_battery_semi"]["time_value_saving_vs_suez_usd_per_teu"] > 1000.0
    assert tiers["ev_battery_semi"]["viable_today_on_2700_vs_suez"] is True
    assert tiers["ev_battery_semi"]["time_value_saving_vs_suez_usd_per_teu"] > tiers["general_cargo"]["time_value_saving_vs_suez_usd_per_teu"]

    # 6. Verify Busan Port 2026 -> 2030 -> 2040 scaling
    bpi = analysis["busan_port_impact"]
    assert len(bpi) == 3
    impacts = [s["revenue_krw_eok"]["total_regional_economic_impact"] for s in bpi]
    assert impacts[0] < impacts[1] < impacts[2], f"Busan impact must grow 2026->2030->2040: {impacts}"

    if verbose:
        print("=== BEP & Port Economics Unit Test Audit ===")
        print(f"  Panstar Acro 2026 (NO subsidy)  : {loss_no_sub:+.2f} 억원 (${cal['without_subsidy']['net_profit_usd']:,.0f}) [Target: -78.0 억원]")
        print(f"  Panstar Acro 2026 (WITH 38억 sub): {loss_with_sub:+.2f} 억원 (${cal['with_subsidy']['net_profit_usd']:,.0f}) [Target: -40.0 억원]")
        print(f"  BEP Back-Haul % (@85% outbound) : {hm['bep_backhaul_pct_by_teu']}")
        print(f"  5-Port Hub Ranking              : " + ", ".join(f"#{p['rank']} {p['id']}({p['scores']['composite_hub_index']})" for p in pc_list))
        print(f"  Busan NSR Dist / Saving vs Suez : {busan_row['nsr_to_rotterdam_km']:,.0f} km / -{busan_row['dist_saving_vs_suez_km']:,.0f} km (-{busan_row['dist_saving_vs_suez_pct']}%)")
        print(f"  Cargo Time-Value (vs Suez, 12.5d): General=${tiers['general_cargo']['time_value_saving_vs_suez_usd_per_teu']:.0f}, "
              f"Auto=${tiers['auto_parts']['time_value_saving_vs_suez_usd_per_teu']:.0f}, "
              f"EV/Semi=${tiers['ev_battery_semi']['time_value_saving_vs_suez_usd_per_teu']:.0f}/TEU")
        print(f"  Busan Port Regional Impact      : 2026={impacts[0]:,.1f}억 -> 2030={impacts[1]:,.1f}억 -> 2040={impacts[2]:,.1f}억원")
        print("  ALL BEP & PORT ECONOMICS ASSERTIONS PASSED!")

    return analysis


if __name__ == "__main__":
    run_bep_unit_tests(verbose=True)
