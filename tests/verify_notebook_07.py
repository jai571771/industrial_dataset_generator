import json
import sys
from pathlib import Path

# Reconfigure stdout to use UTF-8 for displaying emojis
sys.stdout.reconfigure(encoding='utf-8')

# Path to the notebook
notebook_path = Path("notebooks") / "07_xgboost_model.ipynb"

if not notebook_path.exists():
    print(f"Error: Notebook not found at {notebook_path}")
    sys.exit(1)

print(f"Reading notebook: {notebook_path}")
with open(notebook_path, "r", encoding="utf-8") as f:
    notebook = json.load(f)

# Extract code cells
code_cells = [cell for cell in notebook["cells"] if cell["cell_type"] == "code"]
print(f"Found {len(code_cells)} code cells to verify.")

# Set non-interactive backend for matplotlib
import matplotlib
matplotlib.use('Agg')

globals_dict = {}

for idx, cell in enumerate(code_cells):
    print(f"\n--- Running Cell {idx + 1}/{len(code_cells)} ---")
    source_code = "".join(cell["source"])

    # Mock display function
    globals_dict["display"] = print

    try:
        exec(source_code, globals_dict)
        print(f"Cell {idx + 1} executed successfully.")
    except Exception as e:
        print(f"Error executing Cell {idx + 1}:")
        print(source_code)
        import traceback
        traceback.print_exc()
        sys.exit(1)

print("\nAll notebook code cells executed successfully!")
