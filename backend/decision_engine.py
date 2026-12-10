"""
Adaptive Multi-Tier Hydroponic State-Action Decision Algorithm (AM-HSDA) Engine.
Translates multi-modal sensor telemetry, vision model inferences, and growth stages
into deterministic control and remediation actions.
"""

import math
from typing import Dict, Any, Optional

class DecisionEngine:
    def __init__(self, reservoir_volume_liters: float = 50.0):
        """
        Initialize the Decision Engine.
        
        Args:
            reservoir_volume_liters: Total volume of nutrient reservoir (default: 50.0 L).
        """
        self.v_tank = reservoir_volume_liters
        
        # Titration & Dosing constants
        self.beta_buffer = 0.082       # Buffer neutralization index (mmol / (L * pH))
        self.c_acid = 1.15             # Molar concentration of dilute H3PO4 (mol/L)
        self.kappa_salt = 0.0024       # Conductivity contribution coefficient ((mS/cm) / (ml/L))
        self.q_pump = 100.0            # Peristaltic pump flow rate (ml / minute)
        self.max_single_dose_ml = 15.0 # Hardware safety cutoff per dosing cycle

        # Stage-aware target boundaries
        self.stage_targets = {
            "EARLY": {
                "ph_min": 5.8, "ph_max": 6.2, "ph_opt": 6.0,
                "ec_min": 0.8, "ec_max": 1.2, "ec_opt": 1.0,
                "vpd_min": 0.4, "vpd_max": 0.8
            },
            "MIDDLE": {
                "ph_min": 5.8, "ph_max": 6.5, "ph_opt": 6.0,
                "ec_min": 1.2, "ec_max": 1.6, "ec_opt": 1.4,
                "vpd_min": 0.8, "vpd_max": 1.2
            },
            "INTERMEDIATE": {
                "ph_min": 5.8, "ph_max": 6.5, "ph_opt": 6.0,
                "ec_min": 1.2, "ec_max": 1.6, "ec_opt": 1.4,
                "vpd_min": 0.8, "vpd_max": 1.2
            },
            "LATE": {
                "ph_min": 5.8, "ph_max": 6.5, "ph_opt": 6.2,
                "ec_min": 1.6, "ec_max": 2.0, "ec_opt": 1.8,
                "vpd_min": 1.0, "vpd_max": 1.5
            },
            "MATURE": {
                "ph_min": 5.8, "ph_max": 6.5, "ph_opt": 6.2,
                "ec_min": 1.6, "ec_max": 2.0, "ec_opt": 1.8,
                "vpd_min": 1.0, "vpd_max": 1.5
            }
        }

    def compute_vpd(self, temp_c: float, humidity_pct: float) -> float:
        """
        Calculate Vapor Pressure Deficit (VPD) in kiloPascals (kPa).
        Formula: VPD = VPsat * (1 - RH / 100)
        VPsat = 0.61078 * exp((17.27 * T) / (T + 237.3))
        """
        if temp_c is None or humidity_pct is None:
            return 1.0
        # Tetens equation for saturation vapor pressure
        vpsat = 0.61078 * math.exp((17.27 * temp_c) / (temp_c + 237.3))
        vpd = vpsat * (1.0 - (max(0.0, min(100.0, humidity_pct)) / 100.0))
        return round(max(0.0, vpd), 2)

    def evaluate_state(
        self,
        sensors: Optional[Dict[str, Any]] = None,
        predictions: Optional[Dict[str, Any]] = None,
        plant_id: str = "C01_P01"
    ) -> Dict[str, Any]:
        """
        Core AM-HSDA Decision Execution: Maps multi-sensor states and model predictions
        into structured actions for the 5 fundamental cases.
        """
        sensors = sensors or {}
        predictions = predictions or {}

        # 1. Extract Telemetry & Set defaults (safeguard against None values)
        temp_air = sensors.get("temperature") if sensors.get("temperature") is not None else 25.0
        humidity = sensors.get("humidity") if sensors.get("humidity") is not None else 60.0
        ph_val = sensors.get("ph") if sensors.get("ph") is not None else 6.0
        ec_val = sensors.get("ec") if sensors.get("ec") is not None else 1.2
        water_temp = sensors.get("water_temperature") if sensors.get("water_temperature") is not None else (temp_air - 2.0 if temp_air is not None else 23.0)

        vpd = self.compute_vpd(temp_air, humidity)

        # 2. Extract Vision & Tabular Inferences (safeguard against None values)
        health_pred = predictions.get("health") or {}
        raw_health = health_pred.get("label")
        health_label = str(raw_health).upper() if raw_health else "HEALTHY"
        health_conf = health_pred.get("confidence") if health_pred.get("confidence") is not None else 0.95

        growth_pred = predictions.get("growth") or {}
        raw_growth = growth_pred.get("label")
        growth_stage = str(raw_growth).upper() if raw_growth else "MIDDLE"

        nutrient_pred = predictions.get("nutrient") or {}
        raw_nutrient = nutrient_pred.get("label")
        nutrient_label = str(raw_nutrient).upper() if raw_nutrient else "OPTIMAL"

        # Resolve Stage Targets (use copy to prevent mutating class defaults)
        targets = self.stage_targets.get(growth_stage, self.stage_targets["MIDDLE"]).copy()

        # Default action container
        action_payload = {
            "algorithm": "AM-HSDA v1.0",
            "evaluated_plant_id": plant_id,
            "biophysical_metrics": {
                "vpd_kpa": vpd,
                "vpd_status": "OPTIMAL" if (targets["vpd_min"] <= vpd <= targets["vpd_max"]) else ("HIGH" if vpd > targets["vpd_max"] else "LOW"),
                "water_temperature": water_temp
            },
            "active_stage": growth_stage,
            "targets": targets,
            "cases_triggered": [],
            "primary_case": "CASE_5_NOMINAL",
            "urgency": "NORMAL",
            "actuations": {
                "fogger_misting": {"active": False, "duration_seconds": 0},
                "exhaust_fans": {"active": False, "fan1": False, "fan2": False},
                "circulation_pump": {"active": True, "mode": "STANDARD"},
                "acid_dosing_ml": 0.0,
                "fertilizer_stock_ml": 0.0,
                "water_flush_liters": 0.0
            },
            "remediation_summary": "System operating within stage-optimal physiological equilibrium.",
            "botanical_instructions": []
        }

        # =========================================================================
        # CASE 1: Microclimate Heat & Transpiration Stress (VPD / Heat Warning)
        # =========================================================================
        if temp_air > 35.0 or vpd > 1.8:
            action_payload["cases_triggered"].append("CASE_1_HEAT_VPD_STRESS")
            action_payload["primary_case"] = "CASE_1_HEAT_VPD_STRESS"
            action_payload["urgency"] = "CRITICAL"
            action_payload["actuations"]["fogger_misting"] = {
                "active": True,
                "duration_seconds": 120,
                "reason": f"High ambient thermal stress ({temp_air}°C) and VPD ({vpd} kPa)."
            }
            action_payload["actuations"]["exhaust_fans"] = {
                "active": True,
                "fan1": True,
                "fan2": True,
                "reason": f"High ambient thermal stress ({temp_air}°C). Dual exhaust fans venting enclosure."
            }
            # Scale down target EC by 15% to prevent salt burn during rapid transpiration
            targets["ec_opt"] = round(targets["ec_opt"] * 0.85, 2)
            action_payload["botanical_instructions"].append(
                "Activate high-pressure misting to rehydrate canopy boundary layer. Dual exhaust fans ON. EC setpoint scaled down by 15% to avoid salt toxicity."
            )

        # =========================================================================
        # CASE 2: Root-Zone Thermal Hypoxia (Water Temp > 28°C)
        # =========================================================================
        if water_temp > 28.0:
            action_payload["cases_triggered"].append("CASE_2_ROOT_ZONE_HYPOXIA")
            if action_payload["urgency"] != "CRITICAL":
                action_payload["primary_case"] = "CASE_2_ROOT_ZONE_HYPOXIA"
                action_payload["urgency"] = "HIGH"
            action_payload["actuations"]["exhaust_fans"] = {
                "active": True,
                "fan1": True,
                "fan2": True,
                "reason": f"Nutrient solution temp ({water_temp}°C) exceeds 28°C. Dual exhaust cooling active."
            }
            action_payload["actuations"]["circulation_pump"] = {
                "active": True,
                "mode": "CONTINUOUS_100",
                "reason": "Continuous flow active to maximize natural surface dissolved oxygen."
            }
            action_payload["botanical_instructions"].append(
                f"Root-zone thermal warning ({water_temp}°C > 28°C). Circulation pump set to continuous 100% to boost dissolved oxygen; dual exhaust fans active to vent microclimate heat."
            )

        # =========================================================================
        # CASE 3: Chemical & Nutrient Imbalance (Titration Dosing Math)
        # =========================================================================
        # Sub-case 3a: pH Elevation (Needs Acid)
        if ph_val > targets["ph_max"]:
            action_payload["cases_triggered"].append("CASE_3A_PH_ELEVATION")
            delta_ph = ph_val - targets["ph_opt"]
            v_acid = (self.v_tank * delta_ph * self.beta_buffer) / self.c_acid
            v_acid = round(min(v_acid, self.max_single_dose_ml), 2)
            action_payload["actuations"]["acid_dosing_ml"] = v_acid
            action_payload["botanical_instructions"].append(
                f"pH drift ({ph_val} > {targets['ph_max']}). Calculated dose: {v_acid} ml of 10% H3PO4 pH-Down with 15-min mixing lockout."
            )

        # Sub-case 3b: EC Depletion (Needs Fertilizer Stock A & B)
        if ec_val < targets["ec_min"] or nutrient_label == "NUTRIENT_DEFICIENT":
            action_payload["cases_triggered"].append("CASE_3B_NUTRIENT_DEFICIENCY")
            delta_ec = max(0.1, targets["ec_opt"] - ec_val)
            v_stock = (self.v_tank * delta_ec) / (self.kappa_salt * 1000.0) # calibrated ml
            v_stock = round(min(v_stock, self.max_single_dose_ml * 2), 1)
            action_payload["actuations"]["fertilizer_stock_ml"] = v_stock
            action_payload["botanical_instructions"].append(
                f"Nutrient depletion detected (EC: {ec_val} mS/cm). Calculated twin-stock dose: {v_stock} ml of Stock A & B."
            )

        # Sub-case 3c: EC Overconcentration (Needs Dilution)
        elif ec_val > targets["ec_max"] or nutrient_label == "NUTRIENT_HIGH":
            action_payload["cases_triggered"].append("CASE_3C_NUTRIENT_TOXICITY")
            v_flush = round(self.v_tank * (1.0 - (targets["ec_opt"] / ec_val)), 1)
            action_payload["actuations"]["water_flush_liters"] = max(1.0, v_flush)
            action_payload["botanical_instructions"].append(
                f"EC overconcentration ({ec_val} mS/cm). Trigger fresh water top-up valve for {v_flush} L dilution."
            )

        # =========================================================================
        # CASE 4: Pathological Disease Outbreak (Visual Health)
        # =========================================================================
        if health_label not in ["HEALTHY", "OPTIMAL"] and health_conf >= 0.70:
            action_payload["cases_triggered"].append("CASE_4_PATHOLOGICAL_OUTBREAK")
            if action_payload["urgency"] == "NORMAL":
                action_payload["primary_case"] = "CASE_4_PATHOLOGICAL_OUTBREAK"
                action_payload["urgency"] = "HIGH"
            action_payload["botanical_instructions"].append(
                f"Pathological foliar lesion detected: [{health_label}] (Confidence: {int(health_conf*100)}%). Quarantine plant {plant_id} and prepare organic bio-fungicide foliar spray."
            )

        # Set final primary case if multiple triggered
        if len(action_payload["cases_triggered"]) > 0:
            if "CASE_1_HEAT_VPD_STRESS" in action_payload["cases_triggered"]:
                action_payload["primary_case"] = "CASE_1_HEAT_VPD_STRESS"
            elif "CASE_4_PATHOLOGICAL_OUTBREAK" in action_payload["cases_triggered"]:
                action_payload["primary_case"] = "CASE_4_PATHOLOGICAL_OUTBREAK"
            elif any(c.startswith("CASE_3") for c in action_payload["cases_triggered"]):
                action_payload["primary_case"] = "CASE_3_NUTRIENT_DEVIATION"
            elif "CASE_2_ROOT_ZONE_HYPOXIA" in action_payload["cases_triggered"]:
                action_payload["primary_case"] = "CASE_2_ROOT_ZONE_HYPOXIA"

            action_payload["remediation_summary"] = " | ".join(action_payload["botanical_instructions"])

        return action_payload
