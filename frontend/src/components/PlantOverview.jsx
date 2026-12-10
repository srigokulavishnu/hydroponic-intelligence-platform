import React from "react";
import { CameraOff, Image as ImageIcon } from "lucide-react";

export const PlantOverview = ({ plantId, plantState, loading, systemMode = "demo" }) => {
  // If the backend doesn't provide an image URL, we show a clean unavailable state.
  const imageUrl = plantState?.current_observation?.image_url || null;
  const imageStatus = plantState?.current_observation?.image_status || "Unknown";
  const activeMode = plantState?.mode || systemMode;

  return (
    <div className="card animate-fade-in">
      <div style={{ display: "flex", justifyContent: "space-between", alignItems: "flex-start", marginBottom: "1rem" }}>
        <div>
          <div style={{ display: "flex", alignItems: "center", gap: "0.5rem" }}>
            <h3 style={{ margin: 0 }}>{plantId || "Select a plant"}</h3>
            {activeMode === "demo" && (
              <span style={{ 
                fontSize: "0.7rem", 
                fontWeight: 600, 
                padding: "2px 8px", 
                borderRadius: "4px", 
                background: "rgba(59, 130, 246, 0.15)", 
                border: "1px solid rgba(59, 130, 246, 0.3)", 
                color: "#60A5FA" 
              }}>
                Dataset Crop Archive (Channel C01)
              </span>
            )}
            {activeMode === "live" && (
              <span style={{ 
                fontSize: "0.7rem", 
                fontWeight: 600, 
                padding: "2px 8px", 
                borderRadius: "4px", 
                background: "rgba(16, 185, 129, 0.15)", 
                border: "1px solid rgba(16, 185, 129, 0.3)", 
                color: "#34D399" 
              }}>
                Live RTSP Stream
              </span>
            )}
          </div>
          <p className="text-sm" style={{ marginTop: "0.25rem" }}>Palak plant observation & foliar inspection</p>
        </div>
        {plantState && (
          <div style={{ textAlign: "right" }}>
            <span className="text-xs text-muted" style={{ display: "block", marginBottom: "0.25rem" }}>Overall Status</span>
            <span className={`text-sm font-semibold text-${plantState.overall_status === "OK" ? "ok" : plantState.overall_status === "PARTIAL" ? "warning" : "error"}`}>
              {plantState.overall_status}
            </span>
          </div>
        )}
      </div>

      <div 
        style={{ 
          width: "100%", 
          aspectRatio: "16/9", 
          backgroundColor: "var(--bg-surface-hover)", 
          borderRadius: "var(--radius-md)",
          display: "flex",
          flexDirection: "column",
          alignItems: "center",
          justifyContent: "center",
          border: "1px dashed var(--border-strong)",
          overflow: "hidden",
          position: "relative"
        }}
      >
        {loading ? (
          <div className="text-muted" style={{ display: "flex", flexDirection: "column", alignItems: "center", gap: "0.5rem" }}>
            <div className="status-dot warning" style={{ animation: "fadeIn 1s infinite alternate" }}></div>
            <span className="text-sm">Loading image stream...</span>
          </div>
        ) : imageUrl ? (
          <img src={imageUrl} alt={`Crop of ${plantId}`} style={{ width: "100%", height: "100%", objectFit: "cover" }} />
        ) : (
          <div className="text-muted" style={{ display: "flex", flexDirection: "column", alignItems: "center", gap: "0.5rem" }}>
            {imageStatus === "OK" ? <ImageIcon size={32} /> : <CameraOff size={32} />}
            <span className="text-sm font-medium">Image unavailable via API</span>
            <span className="text-xs">Backend camera status: {imageStatus}</span>
          </div>
        )}
      </div>
    </div>
  );
};
