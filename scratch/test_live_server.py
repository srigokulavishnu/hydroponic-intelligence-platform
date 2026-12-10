import subprocess
import time
import json
import urllib.request
import sys

print("Starting Uvicorn server in background on port 8000...", flush=True)
proc = subprocess.Popen(
    [sys.executable, "-m", "uvicorn", "backend.app:app", "--port", "8000", "--host", "127.0.0.1"],
    stdout=subprocess.PIPE,
    stderr=subprocess.PIPE,
    text=True
)

try:
    print("Waiting 6 seconds for models and server to initialize...", flush=True)
    time.sleep(6)
    
    # 1. Test /health
    print("\n--- 1. Testing GET http://127.0.0.1:8000/health ---", flush=True)
    req = urllib.request.Request("http://127.0.0.1:8000/health")
    with urllib.request.urlopen(req, timeout=5) as response:
        health_data = json.loads(response.read().decode())
        print(f"Status Code: {response.status}")
        print(f"Health Response: {health_data}")

    # 2. Test /api/system/mode
    print("\n--- 2. Testing GET http://127.0.0.1:8000/api/system/mode ---", flush=True)
    req = urllib.request.Request("http://127.0.0.1:8000/api/system/mode")
    with urllib.request.urlopen(req, timeout=5) as response:
        mode_data = json.loads(response.read().decode())
        print(f"Status Code: {response.status}")
        print(f"Active Mode: {mode_data.get('mode')}")

    # 3. Test /api/plants/C01_P01/state
    print("\n--- 3. Testing GET http://127.0.0.1:8000/api/plants/C01_P01/state ---", flush=True)
    req = urllib.request.Request("http://127.0.0.1:8000/api/plants/C01_P01/state")
    with urllib.request.urlopen(req, timeout=5) as response:
        state_data = json.loads(response.read().decode())
        print(f"Status Code: {response.status}")
        print(f"Plant ID: {state_data.get('plant', {}).get('plant_id')}")
        print(f"Mode: {state_data.get('mode')}")
        print(f"Image Status: {state_data.get('current_observation', {}).get('image_status')}")
        print(f"Image URL Length: {len(state_data.get('current_observation', {}).get('image_url') or '')} chars")
        print(f"Sensors: {state_data.get('current_observation', {}).get('sensors')}")
        print(f"Health Prediction: {state_data.get('predictions', {}).get('health')}")
        print(f"Growth Prediction: {state_data.get('predictions', {}).get('growth')}")
        print(f"Nutrient Prediction: {state_data.get('predictions', {}).get('nutrient')}")
        print(f"Decision Engine Case: {state_data.get('decision', {}).get('primary_case')}")
        print(f"Decision Urgency: {state_data.get('decision', {}).get('urgency')}")

    # 4. Test /api/plants/C01_P05/state?randomize=true
    print("\n--- 4. Testing GET http://127.0.0.1:8000/api/plants/C01_P05/state?randomize=true ---", flush=True)
    req = urllib.request.Request("http://127.0.0.1:8000/api/plants/C01_P05/state?randomize=true")
    with urllib.request.urlopen(req, timeout=5) as response:
        p5_data = json.loads(response.read().decode())
        print(f"Status Code: {response.status}")
        print(f"Plant ID: {p5_data.get('plant', {}).get('plant_id')}")
        print(f"Randomized Sensors: {p5_data.get('current_observation', {}).get('sensors')}")
        print(f"AM-HSDA Decision: {p5_data.get('decision', {}).get('primary_case')}")

    print("\n==============================================")
    print("SUCCESS: ALL BACKEND ENDPOINTS ARE FULLY OPERATIONAL!")
    print("==============================================")

finally:
    print("\nStopping Uvicorn process...", flush=True)
    proc.terminate()
    proc.wait(timeout=5)
    print("Server cleanly shut down.", flush=True)
