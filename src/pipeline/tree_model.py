import json
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent.parent
CLEANED_JSON_DIR = BASE_DIR / "data" / "cleaned_json"
TREES_DIR = BASE_DIR / "data" / "trees"


class TreeNode:
    def __init__(self, label, value=None):
        self.label = label
        self.value = value
        self.children = []

    def add_child(self, child_node):
        self.children.append(child_node)

    def to_dict(self):
        return {
            "label": self.label,
            "value": self.value,
            "children": [child.to_dict() for child in self.children]
        }


def load_cleaned_json(country_name):
    file_path = CLEANED_JSON_DIR / f"{country_name.lower().replace(' ', '_')}_cleaned.json"

    with open(file_path, "r", encoding="utf-8") as file:
        return json.load(file)


def build_tree_from_dict(country_name, data):
    """
    Builds a simple rooted ordered labeled tree:
    root = country name
    each key = child node
    each value = leaf node under that key
    """
    root = TreeNode(label=country_name)

    for key, value in data.items():
        key_node = TreeNode(label=key)
        value_node = TreeNode(label="value", value=value)

        key_node.add_child(value_node)
        root.add_child(key_node)

    return root


def print_tree(node, level=0):
    indent = "    " * level

    if node.value is not None:
        print(f"{indent}- {node.label}: {node.value}")
    else:
        print(f"{indent}- {node.label}")

    for child in node.children:
        print_tree(child, level + 1)


def save_tree_to_json(country_name, tree):
    """
    Saves the tree structure as JSON.
    """
    TREES_DIR.mkdir(parents=True, exist_ok=True)
    file_path = TREES_DIR / f"{country_name.lower().replace(' ', '_')}_tree.json"

    with open(file_path, "w", encoding="utf-8") as file:
        json.dump(tree.to_dict(), file, indent=4, ensure_ascii=False)

    print(f"Tree JSON saved to: {file_path}")


def build_country_tree(country_name):
    data = load_cleaned_json(country_name)
    tree = build_tree_from_dict(country_name, data)
    return tree