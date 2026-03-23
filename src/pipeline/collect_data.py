import json
from pathlib import Path
import requests
from bs4 import BeautifulSoup

WIKIPEDIA_TITLE_MAP = {
    "Bahamas": "The_Bahamas",
    "Gambia": "The_Gambia",
    "Cabo Verde": "Cape_Verde",
    "Republic of Korea": "South_Korea",
    "Democratic Republic of the Congo": "Democratic_Republic_of_the_Congo",
    "Congo": "Republic_of_the_Congo",
    "Republic of Moldova": "Moldova",
    "Micronesia": "Federated_States_of_Micronesia",
    "Sao Tome and Principe": "São_Tomé_and_Príncipe",
    "United Republic of Tanzania": "Tanzania",
    "North Korea": "North_Korea",
    "Russia": "Russia",
    "Syria": "Syria",
    "Laos": "Laos",
    "Iran": "Iran",
    "Vietnam": "Vietnam",
    "Brunei": "Brunei",
    "Myanmar": "Myanmar",
    "Czech Republic": "Czech_Republic",
    "Georgia": "Georgia_(country)",
    "Vatican City": "Holy_See"
}

BASE_DIR = Path(__file__).resolve().parent.parent.parent
RAW_HTML_DIR = BASE_DIR / "data" / "raw_html"
JSON_DIR = BASE_DIR / "data" / "json"


def fetch_country_page(country_name):
    """
    Downloads the Wikipedia page HTML for a given country.
    Uses a title map for names that differ from article titles.
    """
    page_title = WIKIPEDIA_TITLE_MAP.get(country_name, country_name.replace(" ", "_"))
    url = f"https://en.wikipedia.org/wiki/{page_title}"
    headers = {
        "User-Agent": "Mozilla/5.0"
    }

    response = requests.get(url, headers=headers, timeout=30)

    if response.status_code != 200:
        raise Exception(f"Failed to fetch page: {url} | Status code: {response.status_code}")

    return response.text


def save_raw_html(country_name, html):
    """
    Saves the full raw HTML page locally.
    """
    RAW_HTML_DIR.mkdir(parents=True, exist_ok=True)
    file_path = RAW_HTML_DIR / f"{country_name.lower().replace(' ', '_')}.html"

    with open(file_path, "w", encoding="utf-8") as file:
        file.write(html)

    print(f"Raw HTML saved to: {file_path}")


def extract_infobox(html):
    """
    Extracts the Wikipedia infobox and returns it as a dictionary.
    Skips noisy title-like or malformed rows.
    """
    soup = BeautifulSoup(html, "html.parser")

    infobox = soup.find("table", class_="infobox")
    if not infobox:
        raise Exception("No infobox found on this page.")

    data = {}
    # Table Row
    rows = infobox.find_all("tr")

    for row in rows:
        header = row.find("th")
        value = row.find("td")

        if header and value:
            key = header.get_text(" ", strip=True)
            val = value.get_text(" ", strip=True)

            # Skip empty rows
            if not key or not val:
                continue

            # Skip overly long noisy title-like headers
            if len(key) > 80:
                continue

            # Skip language label rows like "German :", "French :"
            if key.strip().endswith(":"):
                continue

            data[key] = val

    return data


def save_infobox_json(country_name, infobox_data):
    """
    Saves extracted infobox data as JSON.
    """
    JSON_DIR.mkdir(parents=True, exist_ok=True)
    file_path = JSON_DIR / f"{country_name.lower().replace(' ', '_')}.json"

    with open(file_path, "w", encoding="utf-8") as file:
        json.dump(infobox_data, file, indent=4, ensure_ascii=False)

    print(f"Infobox JSON saved to: {file_path}")


def collect_country_infobox(country_name):
    """
    Full pipeline for one country:
    1. Download page
    2. Save raw HTML
    3. Extract infobox
    4. Save JSON
    """
    print(f"Collecting infobox for: {country_name}")

    html = fetch_country_page(country_name)
    save_raw_html(country_name, html)

    infobox_data = extract_infobox(html)
    save_infobox_json(country_name, infobox_data)

    print("Done.")
    return infobox_data