import sys
from pathlib import Path
sys.path.append(str(Path(".").resolve()))

print("A. Testing component initialization directly...", flush=True)
from backend.kb_loader import KBLoader
from backend.history_manager import HistoryManager
from backend.model_loader import ModelLoader
from backend.context_builder import ContextBuilder
from backend.llm_service import LLMService
from backend.decision_engine import DecisionEngine

BASE_DIR = Path(".").resolve()
kb_dir = str(BASE_DIR / "kb")
history_file = str(BASE_DIR / "history" / "plant_history.csv")

print("B. Initializing KBLoader...", flush=True)
kb_loader = KBLoader(kb_dir=kb_dir)

print("C. Initializing HistoryManager...", flush=True)
history_manager = HistoryManager(history_path=history_file)

print("D. Initializing ModelLoader...", flush=True)
model_loader = ModelLoader()

print("E. Initializing ContextBuilder...", flush=True)
context_builder = ContextBuilder(kb_loader=kb_loader, history_manager=history_manager)

print("F. Initializing LLMService...", flush=True)
llm_service = LLMService()

print("G. Initializing DecisionEngine...", flush=True)
decision_engine = DecisionEngine(reservoir_volume_liters=50.0)

print("H. Testing run_plant_inference...", flush=True)
res = model_loader.run_plant_inference("C01_P01", mode="demo", randomize=False)
print("Inference success:", res.get("status"), res.get("predictions"), flush=True)

print("ALL DIRECT CHECKS PASSED!", flush=True)
