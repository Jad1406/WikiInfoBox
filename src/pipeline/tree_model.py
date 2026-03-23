import json
from pathlib import Path

from pipeline.preprocess import tokenize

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
    Builds a rooted ordered labeled tree with token-level leaf nodes.

    Design choice — separate token nodes:
      Each textual value is tokenized (split on whitespace, punctuation, and
      CamelCase boundaries) and every token becomes its own child node
      under the field node, labelled "token".  This allows the TED algorithm
      to match, insert, delete, or update individual tokens rather than
      comparing entire value strings, producing more fine-grained similarity
      scores and edit scripts (e.g., "New York" vs "New Jersey" shares the
      "New" token and only differs at the second token).

    Tree structure:
      root (country)
        └── <field>              (e.g., "Capital")
              ├── token: "Beirut"     (single-token field)
        └── <field>              (e.g., "Government Type")
              ├── token: "Unitary"
              ├── token: "parliamentary"
              └── token: "republic"

    Non-textual or empty values fall back to a single "value" leaf node.
    """
    root = TreeNode(label=country_name)

    for key, value in data.items():
        key_node = TreeNode(label=key)

        tokens = tokenize(value) if isinstance(value, str) else []

        if tokens:
            for token in tokens:
                key_node.add_child(TreeNode(label="token", value=token))
        else:
            key_node.add_child(TreeNode(label="value", value=value))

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