const API_BASE_URL = import.meta.env.VITE_API_BASE_URL || "http://localhost:8000";

const handleResponse = async (response) => {
  if (!response.ok) {
    let errorMsg = `HTTP Error: ${response.status}`;
    try {
      const errData = await response.json();
      errorMsg = errData.detail || errorMsg;
    } catch (e) {
      // Ignored
    }
    throw new Error(errorMsg);
  }
  return response.json();
};

export const fetchSystemHealth = async () => {
  const res = await fetch(`${API_BASE_URL}/health`);
  return handleResponse(res);
};

export const fetchSystemInfo = async () => {
  const res = await fetch(`${API_BASE_URL}/api/system/info`);
  return handleResponse(res);
};

export const fetchPlantsList = async () => {
  const res = await fetch(`${API_BASE_URL}/api/plants`);
  return handleResponse(res);
};

export const fetchPlantState = async (plantId, mode = null, randomize = false) => {
  let url = `${API_BASE_URL}/api/plants/${plantId}/state?randomize=${randomize}`;
  if (mode) url += `&mode=${mode}`;
  const res = await fetch(url);
  return handleResponse(res);
};

export const fetchSystemMode = async () => {
  const res = await fetch(`${API_BASE_URL}/api/system/mode`);
  return handleResponse(res);
};

export const setSystemMode = async (mode) => {
  const res = await fetch(`${API_BASE_URL}/api/system/mode`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ mode }),
  });
  return handleResponse(res);
};

export const fetchPlantHistory = async (plantId, limit = 10) => {
  const res = await fetch(`${API_BASE_URL}/api/plants/${plantId}/history?limit=${limit}`);
  return handleResponse(res);
};

export const sendChatMessage = async (plantId, message, currentState = null, cropId = "PALAK") => {
  const res = await fetch(`${API_BASE_URL}/api/chat`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ plant_id: plantId, message, crop_id: cropId, current_state: currentState }),
  });
  return handleResponse(res);
};

export const fetchSimulationStatus = async () => {
  const res = await fetch(`${API_BASE_URL}/api/system/simulate`);
  return handleResponse(res);
};

export const setSimulationScenario = async (scenario) => {
  const res = await fetch(`${API_BASE_URL}/api/system/simulate`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ scenario }),
  });
  return handleResponse(res);
};

export const fetchChannelOverview = async (mode = null, refresh = false) => {
  let url = `${API_BASE_URL}/api/channel/overview?refresh=${refresh}`;
  if (mode) url += `&mode=${mode}`;
  const res = await fetch(url);
  return handleResponse(res);
};
