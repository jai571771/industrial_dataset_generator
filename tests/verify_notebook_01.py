import json
import sys
from pathlib import Path

# Path to the notebook
notebook_path = Path("notebooks") / "01_dataset_understanding.ipynb"

if not notebook_path.exists():
    print(f"Error: Notebook not found at {notebook_path}")
    sys.exit(1)

print(f"Reading notebook: {notebook_path}")
with open(notebook_path, "r", encoding="utf-8") as f:
    notebook = json.load(f)

# Extract code cells
code_cells = [cell for cell in notebook["cells"] if cell["cell_type"] == "code"]
print(f"Found {len(code_cells)} code cells to verify.")

# We will execute the code cells in a shared global namespace
# Set non-interactive backend for matplotlib to prevent blocking on plt.show()
import matplotlib
matplotlib.use('Agg')

globals_dict = {}

for idx, cell in enumerate(code_cells):
    print(f"\n--- Running Cell {idx + 1}/{len(code_cells)} ---")
    source_lines = cell["source"]
    source_code = "".join(source_lines)
    
    # We strip out 'display(' and replace with print( or similar if we want,
    # but display() is built-in in IPython. In plain python, display is not defined
    # unless we define a mock display function.
    # Let's mock 'display' to just print.
    globals_dict["display"] = print
    
    try:
        # Execute the cell
        exec(source_code, globals_dict)
        print(f"Cell {idx + 1} executed successfully.")
    except Exception as e:
        print(f"Error executing Cell {idx + 1}:")
        print(source_code)
        import traceback
        traceback.print_exc()
        sys.exit(1)

print("\nAll notebook code cells executed successfully!")
