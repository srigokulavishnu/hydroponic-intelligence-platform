from pathlib import Path

file_path = Path("backend/app.py")
content = file_path.read_text(encoding="utf-8")

# Let's fix get_plant_state
lines = content.splitlines()
new_lines = []
in_get_plant_state = False

for line in lines:
    if line.startswith("def get_plant_state("):
        in_get_plant_state = True
        new_lines.append(line)
        continue
    if in_get_plant_state and line.strip() == '"""' and lines[lines.index(line) - 1].strip().startswith("Does NOT"):
        new_lines.append(line)
        new_lines.append("    global current_simulation_scenario, current_system_mode")
        in_get_plant_state = False
        continue
    if line.strip() == "global current_simulation_scenario":
        continue
    new_lines.append(line)

fixed_content = "\n".join(new_lines) + "\n"
file_path.write_text(fixed_content, encoding="utf-8")
print("SUCCESS: Fixed global in app.py")
