import React, { useState } from "react";
import { Layers, RefreshCw, ShieldAlert, AlertTriangle, CheckCircle2 } from "lucide-react";

const RISK_STYLES = {
  CRITICAL: {
    border: "#F43F5E",
    bg: "rgba(244, 63, 94, 0.32)",
    badgeText: "#FDA4AF",
    label: "Critical (CASE 4)",
  },
  WATCH: {
    border: "#F59E0B",
    bg: "rgba(245, 158, 11, 0.28)",
    badgeText: "#FDE68A",
    label: "Contagion Watch Zone",
  },
  NORMAL: {
    border: "#10B981",
    bg: "rgba(16, 185, 129, 0.16)",
    badgeText: "#6EE7B7",
    label: "Healthy / Nominal",
  },
  EMPTY: {
    border: "#64748B",
    bg: "rgba(100, 116, 139, 0.22)",
    badgeText: "#94A3B8",
    label: "Empty Cup (No Plant)",
  },
};

export const ChannelTwinMap = ({
  channelOverview,
  selectedPlantId,
  onSelectPlant,
  onRefresh,
  loading,
}) => {
  const [hoveredCup, setHoveredCup] = useState(null);

  if (loading && !channelOverview) {
    return (
      <div className="card animate-fade-in" style={{ marginBottom: "1.5rem" }}>
        <div style={{ display: "flex", alignItems: "center", gap: "0.5rem", marginBottom: "0.75rem" }}>
          <Layers size={18} className="text-accent" />
          <h3 style={{ margin: 0, fontSize: "1.05rem" }}>Whole-Channel Spatial Digital Twin</h3>
        </div>
        <div className="text-sm text-muted">Running batch inference across Channel C01 cups...</div>
      </div>
    );
  }

  if (!channelOverview || !channelOverview.channel_image_url) {
    return null;
  }

  const {
    channel_id = "C01",
    capture_timestamp,
    image_size = { width: 1500, height: 250 },
    channel_image_url,
    summary = {},
    cups = [],
  } = channelOverview;

  const {
    total_cups = cups.length,
    healthy_count = 0,
    watch_count = 0,
    critical_count = 0,
    empty_count = 0,
    stage_counts = {},
  } = summary;

  const activeCup =
    hoveredCup || cups.find((c) => c.plant_id === selectedPlantId) || null;

  return (
    <div className="card animate-fade-in" style={{ marginBottom: "1.5rem" }}>
      {/* Header */}
      <div
        style={{
          display: "flex",
          justifyContent: "space-between",
          alignItems: "flex-start",
          flexWrap: "wrap",
          gap: "0.75rem",
          marginBottom: "1rem",
        }}
      >
        <div>
          <div style={{ display: "flex", alignItems: "center", gap: "0.5rem" }}>
            <Layers size={18} className="text-accent" />
            <h3 style={{ margin: 0, fontSize: "1.08rem" }}>
              Whole-Channel Spatial Digital Twin (Channel {channel_id})
            </h3>
          </div>
          <p className="text-xs text-muted" style={{ marginTop: "0.25rem" }}>
            Click any cup on the overhead channel map to inspect it &bull; Capture:{" "}
            {capture_timestamp || "N/A"}
          </p>
        </div>

        <div style={{ display: "flex", alignItems: "center", gap: "0.5rem", flexWrap: "wrap" }}>
          <span
            className="text-xs"
            style={{
              padding: "3px 8px",
              borderRadius: "999px",
              background: "rgba(16, 185, 129, 0.14)",
              color: "#6EE7B7",
              border: "1px solid rgba(16, 185, 129, 0.3)",
            }}
          >
            <CheckCircle2 size={11} style={{ display: "inline", marginRight: 4 }} />
            {healthy_count} Healthy
          </span>

          {watch_count > 0 && (
            <span
              className="text-xs"
              style={{
                padding: "3px 8px",
                borderRadius: "999px",
                background: "rgba(245, 158, 11, 0.16)",
                color: "#FDE68A",
                border: "1px solid rgba(245, 158, 11, 0.4)",
              }}
            >
              <ShieldAlert size={11} style={{ display: "inline", marginRight: 4 }} />
              {watch_count} Watch Zone
            </span>
          )}

          {critical_count > 0 && (
            <span
              className="text-xs"
              style={{
                padding: "3px 8px",
                borderRadius: "999px",
                background: "rgba(244, 63, 94, 0.18)",
                color: "#FDA4AF",
                border: "1px solid rgba(244, 63, 94, 0.45)",
              }}
            >
              <AlertTriangle size={11} style={{ display: "inline", marginRight: 4 }} />
              {critical_count} Critical
            </span>
          )}

          {empty_count > 0 && (
            <span
              className="text-xs"
              style={{
                padding: "3px 8px",
                borderRadius: "999px",
                background: "rgba(100, 116, 139, 0.18)",
                color: "#94A3B8",
                border: "1px solid rgba(100, 116, 139, 0.35)",
              }}
            >
              {empty_count} Empty
            </span>
          )}

          {onRefresh && (
            <button
              className="btn"
              onClick={onRefresh}
              disabled={loading}
              style={{ padding: "0.28rem 0.6rem", fontSize: "0.75rem" }}
              title="Re-run batch channel inference"
            >
              <RefreshCw size={12} />
            </button>
          )}
        </div>
      </div>

      {/* Interactive Overhead Map */}
      <div
        style={{
          position: "relative",
          width: "100%",
          aspectRatio: `${image_size.width} / ${image_size.height}`,
          borderRadius: "var(--radius-sm)",
          overflow: "hidden",
          border: "1px solid var(--border-strong)",
          background: "#060C18",
        }}
      >
        <img
          src={channel_image_url}
          alt={`Channel ${channel_id} Top-Down Twin`}
          style={{ width: "100%", height: "100%", objectFit: "fill", display: "block" }}
        />

        {cups.map((cup) => {
          const box = cup.bbox_warped || { x: 0, y: 0, w: 40, h: 25 };
          const styleCfg = RISK_STYLES[cup.risk_zone] || RISK_STYLES.NORMAL;
          const isSelected = cup.plant_id === selectedPlantId;

          return (
            <button
              key={cup.plant_id}
              type="button"
              onClick={() => onSelectPlant && onSelectPlant(cup.plant_id)}
              onMouseEnter={() => setHoveredCup(cup)}
              onMouseLeave={() => setHoveredCup(null)}
              title={`${cup.plant_id} | ${cup.growth?.label || "MIDDLE"} | ${cup.health?.label || "HEALTHY"} (${cup.risk_zone})`}
              style={{
                position: "absolute",
                left: `${(box.x / image_size.width) * 100}%`,
                top: `${(box.y / image_size.height) * 100}%`,
                width: `${(box.w / image_size.width) * 100}%`,
                height: `${(box.h / image_size.height) * 100}%`,
                background: styleCfg.bg,
                border: `2px solid ${styleCfg.border}`,
                borderRadius: "4px",
                cursor: "pointer",
                padding: 0,
                boxShadow: isSelected
                  ? "0 0 0 2px #FFFFFF, 0 0 12px #06B6D4"
                  : "none",
                zIndex: isSelected ? 3 : cup.risk_zone === "CRITICAL" ? 2 : 1,
                transition: "transform 0.12s ease, box-shadow 0.12s ease",
              }}
            />
          );
        })}
      </div>

      {/* Footer Inspection & Stage Summary */}
      <div
        style={{
          marginTop: "0.75rem",
          display: "flex",
          justifyContent: "space-between",
          alignItems: "center",
          flexWrap: "wrap",
          gap: "0.5rem",
          fontSize: "0.78rem",
          color: "var(--text-secondary)",
        }}
      >
        <div>
          {activeCup ? (
            <span>
              <strong style={{ color: "#FFFFFF" }}>{activeCup.plant_id}</strong> &bull; Stage:{" "}
              <strong style={{ color: "#34D399" }}>
                {activeCup.growth?.label || "--"}
              </strong>{" "}
              ({activeCup.growth?.canopy_coverage_pct ?? "--"}% canopy) &bull; Health:{" "}
              <strong
                style={{
                  color: (RISK_STYLES[activeCup.risk_zone] || RISK_STYLES.NORMAL).badgeText,
                }}
              >
                {activeCup.health?.label || "HEALTHY"}
              </strong>
              {activeCup.risk_zone === "WATCH" && activeCup.contagion_source && (
                <span style={{ color: "#FDE68A" }}>
                  {" "}
                  &bull; Near outbreak {activeCup.contagion_source} ({activeCup.contagion_distance_px}px)
                </span>
              )}
            </span>
          ) : (
            <span>Total Cups: {total_cups}</span>
          )}
        </div>

        <div className="text-xs text-muted">
          Stages ({total_cups}): EARLY {stage_counts.EARLY || 0} &bull; MIDDLE{" "}
          {stage_counts.MIDDLE || 0} &bull; LATE {stage_counts.LATE || 0}
        </div>
      </div>
    </div>
  );
};
