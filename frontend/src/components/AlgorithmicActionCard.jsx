import React, { useState } from "react";
import { Zap, Droplets, Wind, AlertTriangle, CheckCircle2, FlaskConical, Sliders, ShieldAlert } from "lucide-react";

export const AlgorithmicActionCard = ({ decision, onScenarioChange, currentScenario, loading }) => {
  const [simLoading, setSimLoading] = useState(false);

  if (!decision) return null;

  const {
    primary_case = "CASE_5_NOMINAL",
    urgency = "NORMAL",
    biophysical_metrics = {},
    actuations = {},
    botanical_instructions = [],
    active_stage = "MIDDLE"
  } = decision;

  const vpd = biophysical_metrics.vpd_kpa ?? 1.0;
  const vpdStatus = biophysical_metrics.vpd_status || "OPTIMAL";
  const waterTemp = biophysical_metrics.water_temperature;

  const getUrgencyBadge = (u) => {
    switch (u) {
      case "CRITICAL":
        return { label: "CRITICAL ACTION", bg: "rgba(244, 63, 94, 0.15)", text: "#FB7185", border: "rgba(244, 63, 94, 0.4)", icon: AlertTriangle };
      case "HIGH":
        return { label: "ACTION REQUIRED", bg: "rgba(245, 158, 11, 0.15)", text: "#FBBF24", border: "rgba(245, 158, 11, 0.4)", icon: ShieldAlert };
      default:
        return { label: "EQUILIBRIUM", bg: "rgba(16, 185, 129, 0.15)", text: "#34D399", border: "rgba(16, 185, 129, 0.4)", icon: CheckCircle2 };
    }
  };

  const badge = getUrgencyBadge(urgency);
  const BadgeIcon = badge.icon;

  const handleSelectScenario = async (scenId) => {
    setSimLoading(true);
    try {
      if (onScenarioChange) {
        await onScenarioChange(scenId);
      }
    } finally {
      setSimLoading(false);
    }
  };

  // Case readable title
  const getCaseReadableTitle = (c) => {
    switch (c) {
      case "CASE_1_HEAT_VPD_STRESS":
        return "Case 1: Microclimate Heat & VPD Stress Protocol";
      case "CASE_2_ROOT_ZONE_HYPOXIA":
        return "Case 2: Root-Zone Thermal Hypoxia Mitigation";
      case "CASE_3A_PH_ELEVATION":
        return "Case 3A: Alkaline pH Acid Neutralization Titration";
      case "CASE_3B_NUTRIENT_DEFICIENCY":
        return "Case 3B: Nutrient Depletion Twin-Stock Dosing";
      case "CASE_3C_NUTRIENT_TOXICITY":
        return "Case 3C: Solute Toxicity Fresh Water Dilution";
      case "CASE_4_PATHOLOGICAL_OUTBREAK":
        return "Case 4: Pathological Quarantine & Foliar Bio-Remedy";
      default:
        return "Case 5: Stage-Optimal Physiological Equilibrium";
    }
  };

  return (
    <div className="card animate-fade-in" style={{ borderLeft: `4px solid ${badge.text}` }}>
      {/* Header with Case Title and Urgency Badge */}
      <div style={{ display: "flex", justifyContent: "space-between", alignItems: "flex-start", marginBottom: "1.25rem", flexWrap: "wrap", gap: "0.75rem" }}>
        <div>
          <div style={{ display: "flex", alignItems: "center", gap: "0.5rem", marginBottom: "0.35rem" }}>
            <Zap size={18} className="text-accent" />
            <span className="text-xs text-secondary font-medium" style={{ textTransform: "uppercase", letterSpacing: "0.05em" }}>
              AM-HSDA Decision Engine (Stage: {active_stage})
            </span>
          </div>
          <h3 style={{ margin: 0, fontSize: "1.15rem", color: "#FFFFFF" }}>
            {getCaseReadableTitle(primary_case)}
          </h3>
        </div>

        <div style={{
          display: "inline-flex",
          alignItems: "center",
          gap: "0.4rem",
          padding: "0.35rem 0.75rem",
          borderRadius: "999px",
          background: badge.bg,
          border: `1px solid ${badge.border}`,
          color: badge.text,
          fontSize: "0.75rem",
          fontWeight: 600,
          letterSpacing: "0.05em"
        }}>
          <BadgeIcon size={14} />
          {badge.label}
        </div>
      </div>

      {/* Grid of Biophysical & Actuation Metrics */}
      <div style={{ display: "grid", gridTemplateColumns: "repeat(auto-fit, minmax(130px, 1fr))", gap: "0.75rem", marginBottom: "1.25rem" }}>
        {/* Metric 1: VPD */}
        <div className="metric-tile" style={{ padding: "0.85rem" }}>
          <span className="text-xs text-secondary font-medium">VPD Deficit</span>
          <span className="font-semibold text-primary" style={{ fontSize: "1.1rem", marginTop: "0.2rem" }}>
            {vpd} <span className="text-xs text-muted font-normal">kPa</span>
          </span>
          <span className={`text-xs ${vpdStatus === "OPTIMAL" ? "text-ok" : "text-warning"}`} style={{ marginTop: "0.2rem", fontWeight: 500 }}>
            {vpdStatus === "OPTIMAL" ? "● Transpiration Safe" : "▲ High Stress Risk"}
          </span>
        </div>

        {/* Metric 2: Misting Solenoid */}
        <div className="metric-tile" style={{ padding: "0.85rem" }}>
          <div style={{ display: "flex", alignItems: "center", gap: "0.35rem" }}>
            <Wind size={13} className="text-secondary" />
            <span className="text-xs text-secondary font-medium">Canopy Misting</span>
          </div>
          <span className="font-semibold" style={{ fontSize: "1.1rem", marginTop: "0.2rem", color: actuations.fogger_misting?.active ? "#34D399" : "var(--text-muted)" }}>
            {actuations.fogger_misting?.active ? `${actuations.fogger_misting.duration_seconds}s Pulse` : "Standby"}
          </span>
          <span className="text-xs text-muted" style={{ marginTop: "0.2rem" }}>
            {actuations.fogger_misting?.active ? "Active Cooling" : "Zero Heat Shock"}
          </span>
        </div>

        {/* Metric 3: Acid Dosing */}
        <div className="metric-tile" style={{ padding: "0.85rem" }}>
          <div style={{ display: "flex", alignItems: "center", gap: "0.35rem" }}>
            <FlaskConical size={13} className="text-secondary" />
            <span className="text-xs text-secondary font-medium">Acid Dose (10%)</span>
          </div>
          <span className="font-semibold" style={{ fontSize: "1.1rem", marginTop: "0.2rem", color: actuations.acid_dosing_ml > 0 ? "#FBBF24" : "var(--text-muted)" }}>
            {actuations.acid_dosing_ml > 0 ? `${actuations.acid_dosing_ml} ml` : "0.0 ml"}
          </span>
          <span className="text-xs text-muted" style={{ marginTop: "0.2rem" }}>
            {actuations.acid_dosing_ml > 0 ? "pH Down Required" : "pH in Buffer"}
          </span>
        </div>

        {/* Metric 4: Fertilizer Stock Dosing */}
        <div className="metric-tile" style={{ padding: "0.85rem" }}>
          <div style={{ display: "flex", alignItems: "center", gap: "0.35rem" }}>
            <Droplets size={13} className="text-secondary" />
            <span className="text-xs text-secondary font-medium">Stock A+B Dose</span>
          </div>
          <span className="font-semibold" style={{ fontSize: "1.1rem", marginTop: "0.2rem", color: actuations.fertilizer_stock_ml > 0 ? "#38BDF8" : "var(--text-muted)" }}>
            {actuations.fertilizer_stock_ml > 0 ? `${actuations.fertilizer_stock_ml} ml` : "0.0 ml"}
          </span>
          <span className="text-xs text-muted" style={{ marginTop: "0.2rem" }}>
            {actuations.fertilizer_stock_ml > 0 ? "EC Compensation" : "Conductivity OK"}
          </span>
        </div>
      </div>

      {/* Algorithmic Botanical Instructions */}
      {botanical_instructions.length > 0 && (
        <div style={{
          background: "rgba(0, 0, 0, 0.25)",
          border: "1px solid var(--border-subtle)",
          borderRadius: "var(--radius-sm)",
          padding: "1rem",
          marginBottom: "1.25rem"
        }}>
          <span className="text-xs text-secondary font-medium" style={{ display: "block", marginBottom: "0.5rem", textTransform: "uppercase", letterSpacing: "0.05em" }}>
            Executed Control Protocol:
          </span>
          <ul style={{ paddingLeft: "1.2rem", margin: 0 }}>
            {botanical_instructions.map((inst, i) => (
              <li key={i} className="text-sm" style={{ color: "#E2E8F0", marginBottom: "0.35rem" }}>
                {inst}
              </li>
            ))}
          </ul>
        </div>
      )}

      {/* Mode Switcher: Live Hardware Telemetry vs Simulation Mode */}
      <div style={{
        borderTop: "1px solid var(--border-subtle)",
        paddingTop: "1.1rem",
        display: "flex",
        flexDirection: "column",
        gap: "0.85rem"
      }}>
        <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", flexWrap: "wrap", gap: "0.5rem" }}>
          <div style={{ display: "flex", alignItems: "center", gap: "0.5rem" }}>
            <Sliders size={16} className="text-accent" />
            <span className="text-xs font-semibold text-secondary" style={{ textTransform: "uppercase", letterSpacing: "0.05em" }}>
              Operational Telemetry Mode:
            </span>
          </div>

          {/* Toggle Pills: LIVE vs SIMULATION */}
          <div style={{
            display: "inline-flex",
            background: "rgba(0, 0, 0, 0.4)",
            padding: "3px",
            borderRadius: "8px",
            border: "1px solid var(--border-subtle)"
          }}>
            <button
              onClick={() => handleSelectScenario("nominal")}
              disabled={simLoading || loading}
              style={{
                display: "inline-flex",
                alignItems: "center",
                gap: "0.4rem",
                padding: "0.35rem 0.85rem",
                borderRadius: "6px",
                border: "none",
                fontSize: "0.75rem",
                fontWeight: (currentScenario === "nominal" || !currentScenario) ? 600 : 450,
                background: (currentScenario === "nominal" || !currentScenario) ? "linear-gradient(135deg, #10B981 0%, #059669 100%)" : "transparent",
                color: (currentScenario === "nominal" || !currentScenario) ? "#FFFFFF" : "var(--text-muted)",
                cursor: "pointer",
                transition: "all 0.2s ease"
              }}
            >
              <span style={{ width: "6px", height: "6px", borderRadius: "50%", background: (currentScenario === "nominal" || !currentScenario) ? "#A7F3D0" : "var(--text-muted)" }}></span>
              Live Hardware
            </button>

            <button
              onClick={() => {
                if (currentScenario === "nominal" || !currentScenario) {
                  handleSelectScenario("heat_stress");
                }
              }}
              disabled={simLoading || loading}
              style={{
                display: "inline-flex",
                alignItems: "center",
                gap: "0.4rem",
                padding: "0.35rem 0.85rem",
                borderRadius: "6px",
                border: "none",
                fontSize: "0.75rem",
                fontWeight: (currentScenario && currentScenario !== "nominal") ? 600 : 450,
                background: (currentScenario && currentScenario !== "nominal") ? "linear-gradient(135deg, #F59E0B 0%, #D97706 100%)" : "transparent",
                color: (currentScenario && currentScenario !== "nominal") ? "#FFFFFF" : "var(--text-muted)",
                cursor: "pointer",
                transition: "all 0.2s ease"
              }}
            >
              <Zap size={12} />
              Simulation Mode
            </button>
          </div>
        </div>

        {/* If in Live Mode */}
        {(currentScenario === "nominal" || !currentScenario) ? (
          <div style={{
            display: "flex",
            alignItems: "center",
            justifyContent: "space-between",
            background: "rgba(16, 185, 129, 0.08)",
            border: "1px solid rgba(16, 185, 129, 0.25)",
            borderRadius: "var(--radius-sm)",
            padding: "0.6rem 0.9rem"
          }}>
            <div style={{ display: "flex", alignItems: "center", gap: "0.5rem" }}>
              <span className="status-dot ok"></span>
              <span className="text-xs font-medium" style={{ color: "#A7F3D0" }}>
                Connected to Channel C01 physical sensors and camera pipeline
              </span>
            </div>
            <span className="text-xs text-muted">Real-time edge polling active</span>
          </div>
        ) : (
          /* If in Simulation Mode: Show Scenario Options */
          <div style={{
            background: "rgba(245, 158, 11, 0.08)",
            border: "1px solid rgba(245, 158, 11, 0.3)",
            borderRadius: "var(--radius-sm)",
            padding: "0.85rem"
          }}>
            <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", marginBottom: "0.6rem" }}>
              <span className="text-xs font-semibold" style={{ color: "#FDE68A", textTransform: "uppercase", letterSpacing: "0.05em" }}>
                Select Simulated Case to Test Algorithm:
              </span>
              <span className="text-xs" style={{ color: "#FCD34D" }}>
                Active: {currentScenario}
              </span>
            </div>

            <div style={{ display: "flex", gap: "0.45rem", flexWrap: "wrap" }}>
              {[
                { id: "heat_stress", label: "Case 1: Heat & VPD (39.5°C)" },
                { id: "hypoxia", label: "Case 2: Water Hypoxia (30.5°C)" },
                { id: "ph_drift", label: "Case 3A: pH Drift (7.3)" },
                { id: "nutrient_deficit", label: "Case 3B: Low EC (0.65)" },
                { id: "pathogen_outbreak", label: "Case 4: Foliar Pathogen" }
              ].map((scen) => {
                const isSelected = currentScenario === scen.id;
                return (
                  <button
                    key={scen.id}
                    onClick={() => handleSelectScenario(scen.id)}
                    disabled={simLoading || loading}
                    className="btn"
                    style={{
                      padding: "0.3rem 0.65rem",
                      fontSize: "0.75rem",
                      background: isSelected ? "linear-gradient(135deg, #F59E0B 0%, #D97706 100%)" : "rgba(0, 0, 0, 0.3)",
                      color: isSelected ? "#FFFFFF" : "var(--text-secondary)",
                      borderColor: isSelected ? "rgba(245, 158, 11, 0.7)" : "var(--border-subtle)",
                      fontWeight: isSelected ? 600 : 450
                    }}
                  >
                    {scen.label}
                  </button>
                );
              })}
            </div>
          </div>
        )}
      </div>
    </div>
  );
};
