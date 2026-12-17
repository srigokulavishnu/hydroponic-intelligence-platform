import { useState, useEffect, useCallback } from "react";
import { 
  fetchSystemInfo, 
  fetchPlantsList, 
  fetchPlantState, 
  fetchPlantHistory, 
  fetchSystemHealth, 
  setSimulationScenario, 
  fetchSimulationStatus,
  fetchSystemMode,
  setSystemMode,
  fetchChannelOverview
} from "../services/api";

export const usePlantData = () => {
  const [systemInfo, setSystemInfo] = useState(null);
  const [systemHealth, setSystemHealth] = useState(null);
  const [plantsList, setPlantsList] = useState([]);
  const [selectedPlantId, setSelectedPlantId] = useState("");
  
  const [plantState, setPlantState] = useState(null);
  const [plantHistory, setPlantHistory] = useState([]);
  const [channelOverview, setChannelOverview] = useState(null);
  const [channelLoading, setChannelLoading] = useState(false);
  const [simulationScenario, setSimulationScenarioState] = useState("nominal");
  const [systemMode, setSystemModeState] = useState("demo");
  
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState(null);
  
  const [chatMessages, setChatMessages] = useState([]);

  // Initialize System
  useEffect(() => {
    const initialize = async () => {
      try {
        const [info, health, plantsRes, simRes, modeRes] = await Promise.all([
          fetchSystemInfo(),
          fetchSystemHealth(),
          fetchPlantsList(),
          fetchSimulationStatus().catch(() => ({ active_scenario: "nominal" })),
          fetchSystemMode().catch(() => ({ mode: "demo" }))
        ]);
        
        setSystemInfo(info);
        setSystemHealth(health);
        setSimulationScenarioState(simRes?.active_scenario || "nominal");
        setSystemModeState(modeRes?.mode || "demo");
        
        if (plantsRes && plantsRes.plants && plantsRes.plants.length > 0) {
          setPlantsList(plantsRes.plants);
          // Auto-select first plant (e.g. C01_P01) for instant demonstration readiness
          if (!selectedPlantId) {
            setSelectedPlantId(plantsRes.plants[0]);
          }
        }
      } catch (err) {
        setError("Failed to initialize system. Please ensure the backend is running.");
      } finally {
        setLoading(false);
      }
    };
    initialize();
  }, []);

  // Fetch Whole-Channel Spatial Digital Twin overview
  const loadChannelOverview = useCallback(async (modeOverride = null, refresh = false) => {
    setChannelLoading(true);
    try {
      const activeMode = modeOverride || systemMode;
      const overview = await fetchChannelOverview(activeMode, refresh);
      setChannelOverview(overview);
    } catch (err) {
      // Non-fatal: keep single-plant view working if overview fails
      console.warn("Channel overview fetch failed:", err.message);
    } finally {
      setChannelLoading(false);
    }
  }, [systemMode]);

  useEffect(() => {
    loadChannelOverview();
  }, [loadChannelOverview]);

  // Fetch Plant Data
  const loadPlantData = useCallback(async (plantId, randomize = false, modeOverride = null) => {
    if (!plantId) return;
    setLoading(true);
    setError(null);
    try {
      const activeMode = modeOverride || systemMode;
      const [stateRes, historyRes] = await Promise.all([
        fetchPlantState(plantId, activeMode, randomize),
        fetchPlantHistory(plantId)
      ]);
      setPlantState(stateRes);
      setPlantHistory(historyRes.history || []);
      if (stateRes?.simulation_scenario) {
        setSimulationScenarioState(stateRes.simulation_scenario);
      }
      if (stateRes?.mode) {
        setSystemModeState(stateRes.mode);
      }
    } catch (err) {
      setError(`Unable to load data for ${plantId}: ${err.message}`);
      setPlantState(null);
      setPlantHistory([]);
    } finally {
      setLoading(false);
    }
  }, [systemMode]);

  // Trigger fetch on plant change
  useEffect(() => {
    if (selectedPlantId) {
      setChatMessages([]); // Clear chat history on plant change
      loadPlantData(selectedPlantId);
    }
  }, [selectedPlantId, loadPlantData]);

  const refreshData = () => {
    if (selectedPlantId) loadPlantData(selectedPlantId, false);
  };

  const randomizeTelemetry = () => {
    if (selectedPlantId) loadPlantData(selectedPlantId, true);
  };

  const toggleMode = async (newMode) => {
    try {
      setLoading(true);
      const res = await setSystemMode(newMode);
      setSystemModeState(res.mode || newMode);
      await loadChannelOverview(res.mode || newMode);
      if (selectedPlantId) {
        await loadPlantData(selectedPlantId, false, res.mode || newMode);
      }
    } catch (err) {
      setError(`Failed to switch mode: ${err.message}`);
    } finally {
      setLoading(false);
    }
  };

  const changeScenario = async (scenario) => {
    try {
      const res = await setSimulationScenario(scenario);
      setSimulationScenarioState(res.active_scenario || "nominal");
      await loadChannelOverview();
      if (selectedPlantId) {
        await loadPlantData(selectedPlantId);
      }
    } catch (err) {
      setError(`Failed to set scenario: ${err.message}`);
    }
  };

  return {
    systemInfo,
    systemHealth,
    plantsList,
    selectedPlantId,
    setSelectedPlantId,
    plantState,
    plantHistory,
    channelOverview,
    channelLoading,
    refreshChannelOverview: () => loadChannelOverview(null, true),
    simulationScenario,
    changeScenario,
    systemMode,
    toggleMode,
    randomizeTelemetry,
    loading,
    error,
    refreshData,
    chatMessages,
    setChatMessages
  };
};

export default usePlantData;

