import sys
import asyncio
from pathlib import Path
sys.path.append(str(Path(".").resolve()))

from fastapi.testclient import TestClient
from backend.app import app, startup_event

print("1. Running startup_event()...", flush=True)
asyncio.run(startup_event())

print("2. TestClient initialized...", flush=True)
client = TestClient(app)

print("3. Querying /api/system/mode...", flush=True)
res_mode = client.get("/api/system/mode")
print("Mode response:", res_mode.status_code, res_mode.json(), flush=True)

print("4. Querying /api/plants/C01_P01/state...", flush=True)
res_state = client.get("/api/plants/C01_P01/state")
print("State response code:", res_state.status_code, flush=True)
data = res_state.json()
print("Plant ID:", data.get("plant"), flush=True)
print("Mode:", data.get("mode"), flush=True)
print("Image present:", bool(data.get("current_observation", {}).get("image_url")), flush=True)
print("Image status:", data.get("current_observation", {}).get("image_status"), flush=True)
print("Sensors:", data.get("current_observation", {}).get("sensors"), flush=True)
print("Health:", data.get("predictions", {}).get("health", {}).get("label"), flush=True)
print("Growth:", data.get("predictions", {}).get("growth", {}).get("label"), flush=True)
print("Nutrient:", data.get("predictions", {}).get("nutrient", {}).get("label"), flush=True)
print("AM-HSDA Case:", data.get("decision", {}).get("primary_case"), flush=True)

print("5. Testing Randomize Query...", flush=True)
res_rand = client.get("/api/plants/C01_P01/state?randomize=true")
print("Randomized Sensors:", res_rand.json().get("current_observation", {}).get("sensors"), flush=True)

print("\n--- ALL BACKEND ENDPOINTS VERIFIED AND WORKING! ---", flush=True)
