import json
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent.parent
TREES_DIR = BASE_DIR / "data" / "trees"


def load_tree_json(country_name):
    file_path = TREES_DIR / f"{country_name.lower().replace(' ', '_')}_tree.json"
    with open(file_path, "r", encoding="utf-8") as file:
        return json.load(file)


def build_ld_pairs(root):
    """
    Transforms a tree into its LD-pair sequence via pre-order traversal.

    Each node becomes a doublet p = (p.l, p.d) — label and depth

    For leaf content nodes (stored in tree_model.py as label="value",
    value="Beirut"), the actual text is used as the LD-pair label so that
    the content appears as a proper labeled node, e.g.:

      Tree:  Country → Capital → "Beirut"
      A*  =  [("Country",0), ("Capital",1), ("Beirut",2)]
    """
    ld_pairs = []

    def traverse(node, depth):
        label = node.get("label")
        value = node.get("value")
        # Leaf content nodes (both "value" and "token" labels) use their
        # stored text as the LD-pair label so individual tokens appear as
        # proper labeled nodes in the sequence.
        effective_label = value if (label == "token" and value is not None) else label
        ld_pairs.append({
            "label": effective_label,
            "depth": depth
        })
        for child in node.get("children", []):
            traverse(child, depth + 1)

    traverse(root, 0)
    return ld_pairs


def _as_number(s: str) -> float | None:
    """Returns a float if s is a valid number (strips commas for e.g. '1,000'), else None."""
    try:
        return float(s.replace(",", ""))
    except (ValueError, AttributeError):
        return None


def rename_cost(p1: dict, p2: dict) -> int:
    l1 = p1.get("label")
    l2 = p2.get("label")
    if isinstance(l1, str) and isinstance(l2, str):
        n1, n2 = _as_number(l1), _as_number(l2)
        if n1 is not None and n2 is not None:
            return 0 if n1 == n2 else 1
    return 0 if l1 == l2 else 1


# Module-level storage: chawathe_distance saves its Dist matrix here so
# extract_edit_script can backtrack without rerunning the DP.
_last_dp = {"A": None, "B": None, "Dist": None, "n": None, "m": None}


def chawathe_distance(node1, node2):
    """
    Computes Tree Edit Distance using Chawathe's LD-pair approach.
    (S.S. Chawathe, "Comparing Hierarchical Data in External Memory," VLDB 1999)

    Conditions:
      1. A*[i].d == B*[j].d              → Update  (cost: rename_cost)
      2. A*[i].d >= B*[j].d OR j==|B*|  → Delete  (cost: 1)
      3. A*[i].d <= B*[j].d OR i==|A*|  → Insert  (cost: 1)

    After computing Dist, the full matrix and LD-pair sequences are stored
    in _last_dp so extract_edit_script can backtrack through them directly.
    """
    A = build_ld_pairs(node1)
    B = build_ld_pairs(node2)

    n = len(A)
    m = len(B)

    INF = float("inf")

    # Dist[i][j] = min edit cost to transform A*[1..i] into B*[1..j]
    Dist = [[INF] * (m + 1) for _ in range(n + 1)]
    Dist[0][0] = 0

    for i in range(1, n + 1):
        Dist[i][0] = i          # CostDel = 1 per node
    for j in range(1, m + 1):
        Dist[0][j] = j          # CostIns = 1 per node

    for i in range(1, n + 1):
        for j in range(1, m + 1):
            a = A[i - 1]
            b = B[j - 1]

            options = []

            # Condition 1: A*[i].d == B*[j].d  → Update
            # Field-level nodes (depth 1) may only be updated if their labels match,
            # preventing phantom renames between unrelated fields.
            if a["depth"] == b["depth"] and (a["depth"] != 1 or a["label"] == b["label"]):
                options.append(Dist[i - 1][j - 1] + rename_cost(a, b))

            # Condition 2: A*[i].d >= B*[j].d  OR  j == |B*|  → Delete
            if a["depth"] >= b["depth"] or j == m:
                options.append(Dist[i - 1][j] + 1)

            # Condition 3: A*[i].d <= B*[j].d  OR  i == |A*|  → Insert
            if a["depth"] <= b["depth"] or i == n:
                options.append(Dist[i][j - 1] + 1)

            Dist[i][j] = min(options)

    # Store Dist matrix and sequences for extract_edit_script to use
    _last_dp["A"] = A
    _last_dp["B"] = B
    _last_dp["Dist"] = Dist
    _last_dp["n"] = n
    _last_dp["m"] = m

    return Dist[n][m]


def _find_parent_and_position(B, j):
    """
    For B*_j (1-based index), find:
      - parent_b_index : 1-based index of the parent node in B*
                         (the nearest preceding node with depth = B*_j.depth - 1)
      - position       : 1-based sibling position of B*_j among the children
                         of its parent (count of preceding nodes with the same
                         depth between the parent and j)

    Used to produce the formal Ins(B*_j, parent, position) notation from 3.2.7.
    """
    node_depth = B[j - 1]["depth"]

    if node_depth == 0:
        return None, 1      # root has no parent

    parent_depth = node_depth - 1
    parent_b_index = None
    position = 1

    for k in range(j - 2, -1, -1):
        d = B[k]["depth"]
        if d == node_depth:
            position += 1           # another sibling preceding j
        elif d == parent_depth:
            parent_b_index = k + 1  # found parent (convert to 1-based)
            break
        elif d < node_depth:
            break                   # passed the parent level

    return parent_b_index, position


def extract_edit_script(node1, node2):
    """
    Step 1 — Navigate Dist[|A*|][|B*|] → Dist[0][0] (backtracking):
      At each cell, check (in priority order) which condition produced
      the current minimum value and record the operation:

        Condition 1 match → Upd(A*_i, B*_j)   move diagonal (i-1, j-1)
        Condition 2 match → Del(A*_i)           move up       (i-1, j)
        Condition 3 match → Ins(B*_j, p, pos)  move left     (i, j-1)

      Operations are collected in reverse order (bottom-right → top-left).

    Step 2 (i)  — Eliminate costless (useless) edit operations:
      Remove any Upd(x, y) where x == y (rename_cost == 0).

    Step 3 (ii) — Inverse the order of operations:
      Reverse the remaining list to obtain the forward edit script.

    Always recomputes chawathe_distance(node1, node2) so the Dist matrix
    is guaranteed to match the given trees. This removes the hidden
    dependency on _last_dp being pre-populated by a prior call.
    """
    chawathe_distance(node1, node2)
    A    = _last_dp["A"]
    B    = _last_dp["B"]
    Dist = _last_dp["Dist"]
    n    = _last_dp["n"]
    m    = _last_dp["m"]

    # --- Step 1: Navigate Dist[n][m] → Dist[0][0] ---
    raw_ops = []
    i, j = n, m

    while i > 0 or j > 0:
        if i > 0 and j > 0:
            a = A[i - 1]
            b = B[j - 1]
            cost = rename_cost(a, b)

            # Condition 1: same depth → Upd(A*_i, B*_j)
            if a["depth"] == b["depth"] and (a["depth"] != 1 or a["label"] == b["label"]) and Dist[i][j] == Dist[i - 1][j - 1] + cost:
                raw_ops.append({
                    "op": "update",
                    "a_index": i,
                    "b_index": j,
                    "from": a["label"],
                    "to": b["label"],
                    "cost": cost
                })
                i -= 1
                j -= 1

            # Condition 2: Del(A*_i)
            elif (a["depth"] >= b["depth"] or j == m) and Dist[i][j] == Dist[i - 1][j] + 1:
                raw_ops.append({
                    "op": "delete",
                    "a_index": i,
                    "label": a["label"],
                    "depth": a["depth"]
                })
                i -= 1

            # Condition 3: Ins(B*_j, parent, position)
            elif (a["depth"] <= b["depth"] or i == n) and Dist[i][j] == Dist[i][j - 1] + 1:
                parent_b_index, position = _find_parent_and_position(B, j)
                raw_ops.append({
                    "op": "insert",
                    "b_index": j,
                    "label": b["label"],
                    "depth": b["depth"],
                    "parent_b_index": parent_b_index,
                    "position": position
                })
                j -= 1

            else:
                # Fallback: resolve any unmatched cell
                if Dist[i][j] == Dist[i - 1][j] + 1:
                    raw_ops.append({"op": "delete", "a_index": i, "label": a["label"], "depth": a["depth"]})
                    i -= 1
                else:
                    parent_b_index, position = _find_parent_and_position(B, j)
                    raw_ops.append({"op": "insert", "b_index": j, "label": b["label"], "depth": b["depth"],
                                    "parent_b_index": parent_b_index, "position": position})
                    j -= 1

        elif i > 0:
            # j == 0: delete all remaining A* nodes
            a = A[i - 1]
            raw_ops.append({"op": "delete", "a_index": i, "label": a["label"], "depth": a["depth"]})
            i -= 1

        else:
            # i == 0: insert all remaining B* nodes
            b = B[j - 1]
            parent_b_index, position = _find_parent_and_position(B, j)
            raw_ops.append({"op": "insert", "b_index": j, "label": b["label"], "depth": b["depth"],
                            "parent_b_index": parent_b_index, "position": position})
            j -= 1

    # --- Step 2 (i): Eliminate costless updates ---
    raw_ops = [op for op in raw_ops if not (op["op"] == "update" and op["cost"] == 0)]

    # --- Step 3 (ii): Inverse the order ---
    raw_ops.reverse()

    return raw_ops


def subtree_size(node):
    return 1 + sum(subtree_size(child) for child in node.get("children", []))


def compute_similarity(distance, tree1, tree2):
    """
    Formula 2 from the lecture (bounded, returns value in [0, 1]):
      Sim(A, B) = 1 - TED(A*, B*) / (|A*| + |B*|)

    Where |A*| and |B*| are the number of nodes in each tree
    (i.e., the lengths of their LD-pair sequences).
    """
    size_a = subtree_size(tree1)
    size_b = subtree_size(tree2)
    total = size_a + size_b
    if total == 0:
        return 1.0
    return max(0.0, round(1 - (distance / total), 4))


def extract_field_map(tree_dict):
    """
    Builds {field_name: value_string} from a tree dict.
    Handles both legacy "value" leaf nodes and current "token" leaf nodes;
    token nodes are joined back into a single string so values can be compared.
    """
    field_map = {}
    for child in tree_dict.get("children", []):
        field_name = child.get("label")
        value = None
        children = child.get("children", [])
        if children:
            first_label = children[0].get("label")
            if first_label == "value":
                value = children[0].get("value")
            elif first_label == "token":
                value = " ".join(
                    c.get("value", "") for c in children if c.get("label") == "token"
                )
        field_map[field_name] = value
    return field_map


def compare_trees(country1, country2):
    tree1 = load_tree_json(country1)
    tree2 = load_tree_json(country2)

    distance = chawathe_distance(tree1, tree2)
    similarity = compute_similarity(distance, tree1, tree2)

    map1 = extract_field_map(tree1)
    map2 = extract_field_map(tree2)

    keys1 = set(map1.keys())
    keys2 = set(map2.keys())

    common_fields = sorted(keys1 & keys2)
    only_in_country1 = sorted(keys1 - keys2)
    only_in_country2 = sorted(keys2 - keys1)

    different_values = []
    for field in common_fields:
        if map1[field] != map2[field]:
            different_values.append({
                "field": field,
                country1: map1[field],
                country2: map2[field]
            })

    return {
        "ted_distance": distance,
        "similarity": similarity,
        "common_fields": common_fields,
        "only_in_" + country1.lower().replace(" ", "_"): only_in_country1,
        "only_in_" + country2.lower().replace(" ", "_"): only_in_country2,
        "different_values": different_values
    }


def print_comparison(result):
    print(f"\nTED distance: {result['ted_distance']}")
    print(f"Similarity:   {result['similarity']}")

    for key, value in result.items():
        if key in ("ted_distance", "similarity"):
            continue
        print(f"\n{key}:")
        if not value:
            print("  None")
            continue
        for item in value:
            if isinstance(item, dict):
                print(f"  - Field: {item['field']}")
                for subkey, subvalue in item.items():
                    if subkey != "field":
                        print(f"      {subkey}: {subvalue}")
            else:
                print(f"  - {item}")
