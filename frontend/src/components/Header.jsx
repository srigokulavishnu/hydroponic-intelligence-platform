import React from "react";
import { Sprout } from "lucide-react";
import { SystemStatus } from "./SystemStatus";

export const Header = ({ systemInfo, systemHealth, systemMode = "demo", onToggleMode }) => {
  const getStatusColor = (health) => {
    if (!health || health.status === "ERROR") return "error";
    if (health.status === "PARTIAL") return "warning";
    return "ok";
  };

  const statusColor = getStatusColor(systemHealth);
  const statusText = systemHealth ? `System ${systemHealth.status}` : "Connecting...";

  return (
    <header className="header">
      <div style={{ display: "flex", alignItems: "center", gap: "1rem" }}>
        <Sprout size={28} className="text-accent" />
        <div>
          <h2 style={{ marginBottom: "0.25rem" }}>
            {systemInfo?.project || "Adaptive Hydroponic Intelligence"}
          </h2>
          <div className="text-sm text-muted">
            {systemInfo?.system || "NFT"} &bull; {systemInfo?.crop || "PALAK"} &bull; Section {systemInfo?.section || "C01"}
          </div>
        </div>
      </div>

      <div style={{ display: "flex", alignItems: "center", gap: "1rem", flexWrap: "wrap" }}>
        {/* Live vs Demo Mode Toggle */}
        <div style={{ 
          display: "inline-flex", 
          alignItems: "center", 
          background: "rgba(0, 0, 0, 0.35)", 
          padding: "3px", 
          borderRadius: "8px", 
          border: "1px solid var(--border-subtle)" 
        }}>
          <button
            onClick={() => onToggleMode && onToggleMode("demo")}
            style={{
              padding: "0.35rem 0.75rem",
              borderRadius: "6px",
              border: "none",
              cursor: "pointer",
              fontSize: "0.75rem",
              fontWeight: 600,
              background: systemMode === "demo" ? "linear-gradient(135deg, #3B82F6 0%, #1D4ED8 100%)" : "transparent",
              color: systemMode === "demo" ? "#FFFFFF" : "var(--text-muted)",
              transition: "all 0.2s ease"
            }}
            title="Demonstrate AI models using offline 42-plant images & calibrated sensor telemetry"
          >
            🧪 Demo Mode (Dataset)
          </button>
          <button
            onClick={() => onToggleMode && onToggleMode("live")}
            style={{
              padding: "0.35rem 0.75rem",
              borderRadius: "6px",
              border: "none",
              cursor: "pointer",
              fontSize: "0.75rem",
              fontWeight: 600,
              background: systemMode === "live" ? "linear-gradient(135deg, #10B981 0%, #059669 100%)" : "transparent",
              color: systemMode === "live" ? "#FFFFFF" : "var(--text-muted)",
              transition: "all 0.2s ease"
            }}
            title="Stream directly from physical RTSP CCTV camera and live ESP32 sensor API"
          >
            🟢 Live Hardware Mode
          </button>
        </div>

        <div style={{ display: "flex", alignItems: "center", gap: "0.5rem" }} className="text-sm font-medium">
          <span className={`status-dot ${statusColor}`}></span>
          {statusText}
        </div>
        <div style={{ display: "flex", alignItems: "center" }}>
          <SystemStatus health={systemHealth} />
        </div>
      </div>
    </header>
  );
};
