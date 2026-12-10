from pathlib import Path

file_path = Path("backend/app.py")
content = file_path.read_text(encoding="utf-8")

# 1. Add current_system_mode near current_simulation_scenario
old_var = "current_simulation_scenario: Optional[str] = None"
new_var = """current_simulation_scenario: Optional[str] = None
current_system_mode: str = "demo" # Default to demo so the dashboard works out-of-the-box without Wi-Fi"""

content = content.replace(old_var, new_var, 1)

# 2. Add mode endpoints and update get_plant_state
target_func = """@app.get("/api/plants/{plant_id}/state")
def get_plant_state(plant_id: str):"""

replacement_func = """@app.get("/api/system/mode")
def get_system_mode():
    \"\"\"Returns the current operating telemetry mode: 'demo' or 'live'.\"\"\"
    return {
        "mode": current_system_mode,
        "available_modes": [
            {"id": "demo", "name": "Offline Demo Mode (Dataset Archive)", "description": "Runs models on local 42-plant images & calibrated sensor telemetry without requiring active Wi-Fi."},
            {"id": "live", "name": "Live Hardware Telemetry Mode", "description": "Attempts real-time RTSP camera streaming and live IoT sensor logger API."}
        ]
    }

@app.post("/api/system/mode")
def set_system_mode(payload: Dict[str, Any] = Body(...)):
    \"\"\"Switches system telemetry mode between 'demo' and 'live'.\"\"\"
    global current_system_mode
    mode = payload.get("mode", "demo").lower()
    if mode not in ["demo", "live"]:
        raise HTTPException(status_code=400, detail="Invalid mode. Choose 'demo' or 'live'.")
    current_system_mode = mode
    return {"status": "OK", "mode": current_system_mode}

@app.get("/api/plants/{plant_id}/state")
def get_plant_state(plant_id: str, mode: Optional[str] = Query(None), randomize: bool = Query(False)):"""

content = content.replace(target_func, replacement_func, 1)

# 3. Update the call inside get_plant_state
target_call = """        # Live Inference Execution
        inference_result = model_loader.run_plant_inference(plant_id)"""

replacement_call = """        # Inference Execution (Live or Demo Mode)
        active_mode = mode or current_system_mode
        inference_result = model_loader.run_plant_inference(
            plant_id=plant_id,
            mode=active_mode,
            scenario=current_simulation_scenario,
            randomize=randomize
        )"""

content = content.replace(target_call, replacement_call, 1)

# 4. Add mode to returned dict
target_ret = """            "simulation_scenario": current_simulation_scenario,"""
replacement_ret = """            "mode": active_mode,
            "simulation_scenario": current_simulation_scenario,"""

content = content.replace(target_ret, replacement_ret, 1)

file_path.write_text(content, encoding="utf-8")
print("SUCCESS: app.py updated successfully!")
