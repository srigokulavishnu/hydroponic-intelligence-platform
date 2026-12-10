import React from "react";
import { Search } from "lucide-react";

export const PlantSelector = ({ 
  plantsList, 
  selectedPlantId, 
  onSelect, 
  loading, 
  onRefresh, 
  systemMode = "demo", 
  onRandomize 
}) => {
  return (
    <div className="card" style={{ display: "flex", justifyContent: "space-between", alignItems: "center", marginBottom: "1.5rem", flexWrap: "wrap", gap: "0.75rem" }}>
      <div style={{ display: "flex", alignItems: "center", gap: "1rem" }}>
        <div style={{ position: "relative" }}>
          <Search size={16} className="text-muted" style={{ position: "absolute", left: "10px", top: "50%", transform: "translateY(-50%)" }} />
          <select 
            className="input" 
            style={{ paddingLeft: "2.25rem", width: "200px", appearance: "none", cursor: "pointer", fontWeight: "500" }}
            value={selectedPlantId || ""}
            onChange={(e) => onSelect(e.target.value)}
            disabled={loading}
          >
            <option value="">[ Select a plant... ]</option>
            {plantsList.map(p => (
              <option key={p} value={p}>{p}</option>
            ))}
          </select>
          <div style={{ position: "absolute", right: "12px", top: "50%", transform: "translateY(-50%)", pointerEvents: "none", color: "var(--text-muted)", fontSize: "12px" }}>▼</div>
        </div>
        <span className="text-sm text-secondary">
          {plantsList.length > 0 ? "Select a plant to view its current state" : "No plants available"}
        </span>
      </div>

      <div style={{ display: "flex", alignItems: "center", gap: "0.5rem" }}>
        {systemMode === "demo" && selectedPlantId && (
          <button 
            className="btn" 
            onClick={onRandomize} 
            disabled={loading}
            title="Randomize sensor telemetry to test AI predictions & AM-HSDA control logic"
            style={{ 
              background: "rgba(59, 130, 246, 0.15)", 
              border: "1px solid rgba(59, 130, 246, 0.4)", 
              color: "#60A5FA",
              fontSize: "0.85rem"
            }}
          >
            🎲 Randomize Telemetry
          </button>
        )}

        {selectedPlantId && (
          <button className="btn" onClick={onRefresh} disabled={loading} style={{ fontSize: "0.85rem" }}>
            {loading ? "Refreshing..." : "Refresh State"}
          </button>
        )}
      </div>
    </div>
  );
};
