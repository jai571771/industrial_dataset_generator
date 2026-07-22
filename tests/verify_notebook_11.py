import json
import sys
from pathlib import Path

sys.stdout.reconfigure(encoding='utf-8')

notebook_path = Path("notebooks") / "11_explainable_industrial_intelligence.ipynb"
if not notebook_path.exists():
    print(f"Error: Notebook not found at {notebook_path}")
    sys.exit(1)

print(f"Reading notebook: {notebook_path}")
with open(notebook_path, "r", encoding="utf-8") as f:
    notebook = json.load(f)

code_cells = [cell for cell in notebook["cells"] if cell["cell_type"] == "code"]
print(f"Found {len(code_cells)} code cells to verify.")

# Set matplotlib to non-interactive mode
import matplotlib
matplotlib.use('Agg')

globals_dict = {}
globals_dict["display"] = print

for idx, cell in enumerate(code_cells):
    print(f"\n--- Running Cell {idx + 1}/{len(code_cells)} ---")
    source_code = "".join(cell["source"])
    try:
        exec(source_code, globals_dict)
        print(f"✅ Cell {idx + 1} executed successfully.")
    except Exception as e:
        print(f"❌ Error in Cell {idx + 1}:")
        import traceback
        traceback.print_exc()
        sys.exit(1)

print("\n✅ All notebook code cells executed successfully!")
