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
    Applies the saved edit script to the source tree to produce the patched tree.

    The edit script uses Chawathe LD-pair indices, so this function re-runs
    chawathe_distance to get the A (source) and B (target) LD-pair sequences,
    then applies each operation at the correct depth:

      delete  depth 1 → remove field and all its tokens
      delete  depth 2 → remove one token from its parent field
      insert  depth 1 → add new field with all its target tokens
      insert  depth 2 → insert one token into a field at the given position
      update  depth 1 → rename a field
      update  depth 2 → replace one token with another

    The result is rebuilt in target field order with token leaf nodes,
    matching the structure produced by tree_model.build_tree_from_dict.
    """
    from pipeline.ted import chawathe_distance, _last_dp

    source_tree = load_tree_json(source_country)
    target_tree = load_tree_json(target_country)
    edit_script = load_edit_script(source_country, target_country)

    # Recompute so _last_dp has the correct A and B sequences for these trees
    chawathe_distance(source_tree, target_tree)
    A = _last_dp["A"]
    B = _last_dp["B"]

    def depth1_parent_label(seq, idx_1based):
        """Label of the nearest depth-1 ancestor of node at 1-based idx."""
        depth = seq[idx_1based - 1]["depth"]
        if depth <= 1:
            return None
        for k in range(idx_1based - 2, -1, -1):
            if seq[k]["depth"] == depth - 1:
                return seq[k]["label"]
        return None

    # ── Build source field map from A ──────────────────────────────────────
    # source_fields: field_name → [token, ...]
    # field_order  : insertion-ordered list of field names
    source_fields = {}
    field_order = []
    current = None
    for node in A:
        if node["depth"] == 1:
            current = node["label"]
            source_fields[current] = []
            field_order.append(current)
        elif node["depth"] == 2 and current is not None:
            source_fields[current].append(node["label"])

    # ── Build target field token map from B (used for full-field inserts) ──
    target_field_tokens = {}
    target_field_order = []
    cur = None
    for node in B:
        if node["depth"] == 1:
            cur = node["label"]
            target_field_tokens[cur] = []
            target_field_order.append(cur)
        elif node["depth"] == 2 and cur is not None:
            target_field_tokens[cur].append(node["label"])

    # ── Apply operations (already in forward order) ────────────────────────
    for op in edit_script:

        if op["op"] == "delete":
            d = op["depth"]
            label = op["label"]
            if d == 1:
                source_fields.pop(label, None)
                field_order = [f for f in field_order if f != label]
            elif d == 2:
                parent = depth1_parent_label(A, op["a_index"])
                if parent and parent in source_fields:
                    tokens = source_fields[parent]
                    if label in tokens:
                        tokens.remove(label)

        elif op["op"] == "insert":
            d = op["depth"]
            label = op["label"]
            pos = op["position"] - 1        # convert to 0-based
            if d == 1:
                tokens = target_field_tokens.get(label, [])
                pos = min(pos, len(field_order))
                source_fields[label] = tokens[:]
                field_order.insert(pos, label)
            elif d == 2:
                parent_b_idx = op.get("parent_b_index")
                if parent_b_idx is not None:
                    parent = B[parent_b_idx - 1]["label"]
                    if parent in source_fields:
                        tokens = source_fields[parent]
                        pos = min(pos, len(tokens))
                        tokens.insert(pos, label)

        elif op["op"] == "update":
            d = A[op["a_index"] - 1]["depth"]
            from_l = op["from"]
            to_l = op["to"]
            if d == 1:
                if from_l in source_fields:
                    tokens = source_fields.pop(from_l)
                    source_fields[to_l] = tokens
                    field_order[field_order.index(from_l)] = to_l
            elif d == 2:
                parent = depth1_parent_label(A, op["a_index"])
                if parent and parent in source_fields:
                    tokens = source_fields[parent]
                    if from_l in tokens:
                        tokens[tokens.index(from_l)] = to_l

    # ── Rebuild tree in target field order ─────────────────────────────────
    final_order = [f for f in target_field_order if f in source_fields]
    for f in field_order:                   # keep any fields not in target order
        if f not in final_order:
            final_order.append(f)

    children = []
    for field_name in final_order:
        tokens = source_fields.get(field_name, [])
        if tokens:
            leaf_nodes = [{"label": "token", "value": t, "children": []} for t in tokens]
        else:
            leaf_nodes = [{"label": "value", "value": None, "children": []}]
        children.append({"label": field_name, "value": None, "children": leaf_nodes})

    root_label = B[0]["label"] if B else target_country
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
