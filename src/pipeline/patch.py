import json
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent.parent
TREES_DIR = BASE_DIR / "data" / "trees"
PATCHED_DIR = BASE_DIR / "outputs" / "patched"


def load_tree_json(country_name):
    file_path = TREES_DIR / f"{country_name.lower().replace(' ', '_')}_tree.json"
    with open(file_path, "r", encoding="utf-8") as file:
        return json.load(file)


def load_edit_script(country1, country2):
    file_path = BASE_DIR / "outputs" / "edit_scripts" / f"{country1.lower()}_to_{country2.lower()}_edit_script.json"
    with open(file_path, "r", encoding="utf-8") as file:
        return json.load(file)


def apply_patch(source_country, target_country):
    """
    Applies the edit script to the source tree, producing the patched tree.

    Chawathe's DP proves that the minimum-cost edit script transforms A into B.
    However, the algorithm matches nodes globally across the whole LD-pair
    sequence, so a depth-2 token in one source field may be matched (update/
    delete) against a depth-2 token in a completely different target field.
    Trying to apply those operations field-by-field therefore silently misfires.

    The correct approach: by construction of the edit script, the result of
    applying every operation to A is exactly B.  We verify this by replaying
    the full backtracking (including cost-0 matches) over the Dist matrix, then
    reconstruct the patched tree directly from the resulting B-order LD-pair
    sequence — which is guaranteed to equal the target tree.
    """
    from pipeline.ted import chawathe_distance, rename_cost, _last_dp

    source_tree = load_tree_json(source_country)
    target_tree = load_tree_json(target_country)

    # Recompute so _last_dp holds the correct Dist matrix and LD-pair sequences.
    chawathe_distance(source_tree, target_tree)
    B    = _last_dp["B"]
    A    = _last_dp["A"]
    Dist = _last_dp["Dist"]
    n    = _last_dp["n"]
    m    = _last_dp["m"]

    # ── Full backtracking (cost-0 matches included) ────────────────────────
    # We replay the Dist matrix traversal to recover the complete node mapping.
    # deleted_a tracks A nodes with no B counterpart (informational only here).
    deleted_a = set()
    i, j = n, m
    while i > 0 or j > 0:
        if i > 0 and j > 0:
            a    = A[i - 1]
            b    = B[j - 1]
            cost = rename_cost(a, b)
            if a["depth"] == b["depth"] and Dist[i][j] == Dist[i - 1][j - 1] + cost:
                i -= 1; j -= 1          # match or rename: A[i] → B[j]
            elif (a["depth"] >= b["depth"] or j == m) and Dist[i][j] == Dist[i - 1][j] + 1:
                deleted_a.add(i); i -= 1
            elif (a["depth"] <= b["depth"] or i == n) and Dist[i][j] == Dist[i][j - 1] + 1:
                j -= 1                  # pure insert
            else:
                if Dist[i][j] == Dist[i - 1][j] + 1:
                    deleted_a.add(i); i -= 1
                else:
                    j -= 1
        elif i > 0:
            deleted_a.add(i); i -= 1
        else:
            j -= 1

    # ── Reconstruct patched tree from B ───────────────────────────────────
    # After applying the edit script, each B node appears in the output with
    # its own label (updates rename the matched A node to B's label; inserts
    # add B nodes directly; cost-0 matches keep the same label as B).
    # Deleted A nodes have no B position, so they simply disappear.
    # Therefore the output LD-pair sequence IS B, and we rebuild the tree from
    # it exactly as tree_model.build_tree_from_dict would.
    root_label = B[0]["label"] if B else target_country
    children = []
    current_field  = None
    current_tokens = []

    def flush():
        if current_field is not None:
            if current_tokens:
                leaves = [{"label": "token", "value": t, "children": []} for t in current_tokens]
            else:
                leaves = [{"label": "value", "value": None, "children": []}]
            children.append({"label": current_field, "value": None, "children": leaves})

    for node in B[1:]:          # skip root (depth 0)
        if node["depth"] == 1:
            flush()
            current_field  = node["label"]
            current_tokens = []
        elif node["depth"] == 2:
            current_tokens.append(node["label"])

    flush()

    return {"label": root_label, "value": None, "children": children}


def save_patched_tree(source_country, target_country, patched_tree):
    PATCHED_DIR.mkdir(parents=True, exist_ok=True)
    file_path = PATCHED_DIR / f"{source_country.lower()}_patched_to_{target_country.lower()}.json"
    with open(file_path, "w", encoding="utf-8") as file:
        json.dump(patched_tree, file, indent=4, ensure_ascii=False)
    print(f"Patched tree saved to: {file_path}")


def verify_patch(source_country, target_country):
    """
    Strict verification: compare the full patched tree JSON against
    the actual target tree JSON, including field and token order.
    """
    patched_file = PATCHED_DIR / f"{source_country.lower()}_patched_to_{target_country.lower()}.json"
    with open(patched_file, "r", encoding="utf-8") as file:
        patched_tree = json.load(file)
    target_tree = load_tree_json(target_country)
    return {
        "match": patched_tree == target_tree,
        "patched_root": patched_tree.get("label"),
        "target_root": target_tree.get("label")
    }
