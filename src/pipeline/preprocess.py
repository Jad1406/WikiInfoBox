import json
import re
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent.parent
RAW_JSON_DIR = BASE_DIR / "data" / "json"
CLEANED_JSON_DIR = BASE_DIR / "data" / "cleaned_json"


def clean_text(text):
    """
    Cleans a text string by:
    - removing citation brackets like [1], [a], [ 9 ]
    - removing strange invisible spaces
    - removing repeated spaces
    - trimming spaces
    """
    if not isinstance(text, str):
        return text

    # Replace non-breaking spaces with normal spaces
    text = text.replace("\xa0", " ")

    # Remove citation references like [1], [a], [ 9 ]
    text = re.sub(r"\[\s*[^\]]*?\s*\]", "", text)

    # Remove extra spaces
    text = re.sub(r"\s+", " ", text).strip()

    return text


def clean_key(key):
    """
    Cleans JSON keys.
    """
    key = clean_text(key)

    # Remove bullet symbol at the start if present
    key = re.sub(r"^•\s*", "", key)

    return key


def tokenize(text):
    """
    Tokenizes a text string by splitting on whitespace.

    Design choice — whitespace splitting only:
      Wikipedia infobox values are human-written natural language where word
      boundaries are already marked by spaces.  Splitting further on punctuation
      or CamelCase boundaries would shatter atomic values like coordinates
      ("33°50′N" → ["33", "50", "N"]), currency figures ("$1,234" → ["1", "234"]),
      and place names ("São Paulo" → ["S", "o", "Paulo"]) into meaningless
      fragments, producing false token-level matches during TED comparison.
      Whitespace splitting preserves these values as single tokens while still
      decomposing multi-word values (e.g., "parliamentary republic" → two tokens).

    Example:
      "I like data processing"  → ["I", "like", "data", "processing"]
      "Lebanese Republic"       → ["Lebanese", "Republic"]
      "33°50′N"                 → ["33°50′N"]   (kept intact)

    Stop-word removal and stemming are intentionally omitted per project requirements.
    Returns a list of non-empty token strings; returns [] for non-string or blank input.
    """
    if not isinstance(text, str) or not text.strip():
        return []

    return text.split()


def clean_infobox_data(data):
    """
    Cleans all keys and values in the infobox dictionary.
    """
    cleaned = {}

    for key, value in data.items():
        new_key = clean_key(key)
        new_value = clean_text(value)

        cleaned[new_key] = new_value

    return cleaned


def load_json(country_name):
    """
    Loads the raw JSON file for a country.
    """
    file_path = RAW_JSON_DIR / f"{country_name.lower().replace(' ', '_')}.json"

    with open(file_path, "r", encoding="utf-8") as file:
        return json.load(file)


def save_cleaned_json(country_name, cleaned_data):
    """
    Saves the cleaned JSON.
    """
    CLEANED_JSON_DIR.mkdir(parents=True, exist_ok=True)
    file_path = CLEANED_JSON_DIR / f"{country_name.lower().replace(' ', '_')}_cleaned.json"

    with open(file_path, "w", encoding="utf-8") as file:
        json.dump(cleaned_data, file, indent=4, ensure_ascii=False)

    print(f"Cleaned JSON saved to: {file_path}")


def preprocess_country_infobox(country_name):
    """
    Full preprocessing pipeline:
    1. Load raw JSON
    2. Clean it
    3. Save cleaned JSON
    """
    print(f"Preprocessing infobox for: {country_name}")

    raw_data = load_json(country_name)
    cleaned_data = clean_infobox_data(raw_data)
    save_cleaned_json(country_name, cleaned_data)

    print("Preprocessing done.")
    return cleaned_data