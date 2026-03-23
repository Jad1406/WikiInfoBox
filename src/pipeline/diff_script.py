import json
from pathlib import Path

from pipeline.ted import load_tree_json, extract_edit_script

BASE_DIR = Path(__file__).resolve().parent.parent.parent
DIFFS_DIR = BASE_DIR / "outputs" / "diffs"
EDIT_SCRIPTS_DIR = BASE_DIR / "outputs" / "edit_scripts"


def save_diff(country1, country2, comparison_result):
    """
    Saves the comparison result as a JSON diff file.
    """
    DIFFS_DIR.mkdir(parents=True, exist_ok=True)

    filename = f"{country1.lower()}_vs_{country2.lower()}_diff.json"
    file_path = DIFFS_DIR / filename

    with open(file_path, "w", encoding="utf-8") as file:
        json.dump(comparison_result, file, indent=4, ensure_ascii=False)

    print(f"Diff JSON saved to: {file_path}")


def generate_edit_script(country1, country2, comparison_result=None):
    """
    Extracts the edit script by backtracking through the Chawathe Dist matrix.

    Replaces the previous field-map comparison approach with the proper
    TED backtracking as defined in the lecture:
      - Navigate Dist[|A*|][|B*|] → Dist[0][0]
      - Collect Upd / Del / Ins operations in reverse
      - Reverse order and strip costless updates

    Each operation in the returned list has one of these shapes:
      {"op": "update", "a_index": i, "b_index": j, "from": "...", "to": "...", "cost": 1}
      {"op": "delete", "a_index": i, "label": "...", "depth": d}
      {"op": "insert", "b_index": j, "label": "...", "depth": d}
    """
    tree1 = load_tree_json(country1)
    tree2 = load_tree_json(country2)
    return extract_edit_script(tree1, tree2)


def save_edit_script(country1, country2, edit_script):
    """
    Saves the edit script as JSON.
    """
    EDIT_SCRIPTS_DIR.mkdir(parents=True, exist_ok=True)

    filename = f"{country1.lower()}_to_{country2.lower()}_edit_script.json"
    file_path = EDIT_SCRIPTS_DIR / filename

    with open(file_path, "w", encoding="utf-8") as file:
        json.dump(edit_script, file, indent=4, ensure_ascii=False)

    print(f"Edit script saved to: {file_path}")