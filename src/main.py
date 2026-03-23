import json
from pathlib import Path
import questionary

from pipeline.collect_data import collect_country_infobox
from pipeline.preprocess import preprocess_country_infobox
from pipeline.tree_model import build_country_tree, save_tree_to_json
from pipeline.ted import compare_trees, print_comparison
from pipeline.diff_script import save_diff, generate_edit_script, save_edit_script
from pipeline.patch import apply_patch, save_patched_tree, verify_patch
from pipeline.reconstruct import reconstruct_country_infobox, save_reconstructed_infobox
from pipeline.dataset_builder import get_un_member_states

BASE_DIR = Path(__file__).resolve().parent.parent
OUTPUTS_DIR = BASE_DIR / "outputs"


def process_country(country_name):
    collect_country_infobox(country_name)
    preprocess_country_infobox(country_name)
    tree = build_country_tree(country_name)
    save_tree_to_json(country_name, tree)
    return tree


def build_full_dataset():
    countries = get_un_member_states()

    success = []
    failed = []

    print(f"\n===== Building full UN dataset ({len(countries)} countries) =====")

    for index, country in enumerate(countries, start=1):
        print(f"[{index}/{len(countries)}] Processing {country}...")

        try:
            process_country(country)
            success.append(country)
        except Exception as e:
            failed.append({
                "country": country,
                "error": str(e)
            })
            print(f"Failed: {country} -> {e}")

    summary = {
        "total_requested": len(countries),
        "successful": len(success),
        "failed": len(failed),
        "success_list": success,
        "failed_list": failed
    }

    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
    summary_path = OUTPUTS_DIR / "dataset_build_summary.json"

    with open(summary_path, "w", encoding="utf-8") as file:
        json.dump(summary, file, indent=4, ensure_ascii=False)

    print(f"\nDataset summary saved to: {summary_path}")
    return summary


def run_pair_pipeline(source_country, target_country):
    print(f"\n===== Pair Analysis: {source_country} vs {target_country} =====")

    comparison = compare_trees(source_country, target_country)
    print_comparison(comparison)

    save_diff(source_country, target_country, comparison)

    edit_script = generate_edit_script(source_country, target_country, comparison)
    save_edit_script(source_country, target_country, edit_script)

    patched_tree = apply_patch(source_country, target_country)
    save_patched_tree(source_country, target_country, patched_tree)

    verification = verify_patch(source_country, target_country)
    print("\nPatch verification:")
    print(verification)

    reconstruct_country_infobox(source_country)
    reconstruct_country_infobox(target_country)
    save_reconstructed_infobox(
        f"{source_country}_patched_to_{target_country}",
        patched_tree
    )


def choose_country(prompt_text, countries):
    """
    Searchable country selection.
    User can type part of the country name and choose from matches.
    """
    return questionary.autocomplete(
        prompt_text,
        choices=countries,
        match_middle=True,
        validate=lambda text: True if text in countries else "Please choose a valid country from the list."
    ).ask()


def compare_two_countries():
    countries = get_un_member_states()

    source = choose_country("Select source country:", countries)
    if not source:
        print("Selection cancelled.")
        return

    remaining_countries = [c for c in countries if c != source]

    target = choose_country("Select target country:", remaining_countries)
    if not target:
        print("Selection cancelled.")
        return

    print("\nProcessing...\n")
    run_pair_pipeline(source, target)
    print("\nProcess completed successfully.\n")


def main():
    while True:
        print("\n=== Country Infobox Tree Comparison System ===\n")

        choice = questionary.select(
            "Choose an option:",
            choices=[
                "Compare two countries",
                "Rebuild full dataset",
                "Exit"
            ]
        ).ask()

        if choice == "Compare two countries":
            compare_two_countries()

        elif choice == "Rebuild full dataset":
            confirm = questionary.confirm(
                "This will rerun extraction, preprocessing, and tree building for all 193 countries. Continue?",
                default=False
            ).ask()

            if confirm:
                build_full_dataset()
                print("\nFull dataset rebuild completed.\n")
            else:
                print("\nDataset rebuild cancelled.\n")

        elif choice == "Exit" or choice is None:
            print("\nGoodbye.\n")
            break


if __name__ == "__main__":
    main()