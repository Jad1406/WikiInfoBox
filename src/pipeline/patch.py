import json
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent.parent
TREES_DIR = BASE_DIR / "data" / "trees"
CLEANED_JSON_DIR = BASE_DIR / "data" / "cleaned_json"
PATCHED_DIR = BASE_DIR / "outputs" / "patched"


def load_tree_json(country_name):
    file_path = TREES_DIR / f"{country_name.lower().replace(' ', '_')}_tree.json"
    with open(file_path, "r", encoding="utf-8") as file:
        return json.load(file)


def load_cleaned_json(country_name):
    file_path = CLEANED_JSON_DIR / f"{country_name.lower().replace(' ', '_')}_cleaned.json"
    with open(file_path, "r", encoding="utf-8") as file:
        return json.load(file)


def load_edit_script(country1, country2):
    file_path = BASE_DIR / "outputs" / "edit_scripts" / f"{country1.lower()}_to_{country2.lower()}_edit_script.json"
    with open(file_path, "r", encoding="utf-8") as file:
        return json.load(file)


def tree_to_field_map(tree_dict):
    field_map = {}

    for child in tree_dict.get("children", []):
        field_name = child.get("label")
        value = None

        children = child.get("children", [])
        if children and children[0].get("label") == "value":
            value = children[0].get("value")

        field_map[field_name] = value

    return field_map


def field_map_to_tree_with_order(root_label, field_map, target_order):
    """
    Rebuild tree using the exact target field order.
    """
    children = []

    for field in target_order:
        if field in field_map:
            children.append({
                "label": field,
                "value": None,
                "children": [
                    {
                        "label": "value",
                        "value": field_map[field],
                        "children": []
                    }
                ]
            })

    return {
        "label": root_label,
        "value": None,
        "children": children
    }


def apply_patch(source_country, target_country):
    source_tree = load_tree_json(source_country)
    target_cleaned = load_cleaned_json(target_country)
    edit_script = load_edit_script(source_country, target_country)

    field_map = tree_to_field_map(source_tree)

    for op in edit_script:
        if op["op"] == "delete":
            field_map.pop(op["field"], None)

        elif op["op"] == "insert":
            field = op["field"]
            if field in target_cleaned:
                field_map[field] = target_cleaned[field]

        elif op["op"] == "update":
            field_map[op["field"]] = op["new_value"]

    target_order = list(target_cleaned.keys())
    patched_tree = field_map_to_tree_with_order(target_country, field_map, target_order)
    return patched_tree


def save_patched_tree(source_country, target_country, patched_tree):
    PATCHED_DIR.mkdir(parents=True, exist_ok=True)

    file_path = PATCHED_DIR / f"{source_country.lower()}_patched_to_{target_country.lower()}.json"

    with open(file_path, "w", encoding="utf-8") as file:
        json.dump(patched_tree, file, indent=4, ensure_ascii=False)

    print(f"Patched tree saved to: {file_path}")


def verify_patch(source_country, target_country):
    """
    Strict verification: compare the full patched tree JSON
    against the actual target tree JSON, including order.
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