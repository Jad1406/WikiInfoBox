import json
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent.parent
TREES_DIR = BASE_DIR / "data" / "trees"
RECON_DIR = BASE_DIR / "outputs" / "reconstructed_infobox"


def load_tree_json(country_name):
    file_path = TREES_DIR / f"{country_name.lower().replace(' ', '_')}_tree.json"
    with open(file_path, "r", encoding="utf-8") as file:
        return json.load(file)


def tree_to_infobox_text(tree_dict):
    """
    Reconstructs a tree into an infobox-like textual form.
    """
    lines = ["{{Infobox country"]

    for child in tree_dict.get("children", []):
        field = child.get("label")
        value = ""

        children = child.get("children", [])
        if children:
            first = children[0].get("label")
            if first == "value":
                value = children[0].get("value") or ""
            elif first == "token":
                # Re-join all token values into the original text
                value = " ".join(c.get("value", "") for c in children if c.get("label") == "token")

        lines.append(f"| {field} = {value}")

    lines.append("}}")
    return "\n".join(lines)


def save_reconstructed_infobox(name, tree_dict):
    RECON_DIR.mkdir(parents=True, exist_ok=True)
    file_path = RECON_DIR / f"{name.lower().replace(' ', '_')}_infobox.txt"

    infobox_text = tree_to_infobox_text(tree_dict)

    with open(file_path, "w", encoding="utf-8") as file:
        file.write(infobox_text)

    print(f"Reconstructed infobox saved to: {file_path}")


def reconstruct_country_infobox(country_name):
    tree = load_tree_json(country_name)
    save_reconstructed_infobox(country_name, tree)