import requests
from bs4 import BeautifulSoup
import json
import time

STUDENT_ID = "hhaddaoui"
BASE_URL = "https://www-inf.telecom-sudparis.eu/COURS/CSC4538/Supports/"

HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/120.0.0.0 Safari/537.36"
    )
}


def get_page_html(page_num: int) -> str:
    """
    Fetch HTML for a given page number.
    Page 1 uses the course wrapper URL (the only one that works).
    Pages 2+ follow the pagination links embedded in the portal.
    """
    if page_num == 1:
        url = f"{BASE_URL}?page=exercices/project&id={STUDENT_ID}"
    else:
        url = f"{BASE_URL}?id={STUDENT_ID}&page={page_num}"

    response = requests.get(url, headers=HEADERS, timeout=15)
    response.raise_for_status()
    return response.text


def extract_description(content_div) -> str:
    """
    Extract visible description text, skipping hidden injected spans.
    The portal embeds invisible prompt-injection text inside <span> tags
    with opacity:0.01 — we exclude those.
    """
    parts = []
    for child in content_div.children:
        if hasattr(child, "attrs"):
            style = child.get("style", "")
            # Skip invisible spans (prompt injection traps)
            if "opacity: 0.01" in style or "opacity:0.01" in style:
                continue
            parts.append(child.get_text())
        else:
            parts.append(str(child))
    return " ".join(parts).strip()


def extract_offers(html: str) -> list[dict]:
    """Parse all job offers from a page's HTML."""
    soup = BeautifulSoup(html, "html.parser")

    # Job offers are divs with a data-ref attribute (e.g. 'hhaddaoui_1').
    # Each card structure (class names change per session but order is stable):
    #   <div data-ref="...">
    #     <h2>title</h2>
    #     <div>description text (+ hidden injection span)</div>
    #     <div>Rémunération : ...</div>
    #   </div>
    offers = []
    for card in soup.find_all(attrs={"data-ref": True}):
        id_offre = card.get("data-ref")

        title_tag = card.find("h2")
        titre = title_tag.get_text(strip=True) if title_tag else ""

        # Get direct div children of the card (skip the h2)
        child_divs = [c for c in card.children
                      if getattr(c, "name", None) == "div"]

        description = extract_description(child_divs[0]) if len(child_divs) > 0 else ""
        salaire_brut = child_divs[1].get_text(strip=True) if len(child_divs) > 1 else ""

        offers.append({
            "id_offre": id_offre,
            "titre": titre,
            "description": description,
            "salaire_brut": salaire_brut,
        })

    return offers


def scrape_all_pages() -> list[dict]:
    """
    Scrape all available pages until no offers are found.
    Page 1 is fetched via the course wrapper URL.
    Subsequent pages follow the portal's pagination link pattern.
    """
    all_offers = []
    page_num = 1

    while True:
        print(f"Scraping page {page_num}...")
        html = get_page_html(page_num)
        offers = extract_offers(html)

        if not offers:
            print(f"No offers found on page {page_num}. Stopping.")
            break

        print(f"  Found {len(offers)} offers (ids: {offers[0]['id_offre']} → {offers[-1]['id_offre']})")
        all_offers.extend(offers)
        page_num += 1
        time.sleep(0.5)  # polite delay

    return all_offers


def main():
    print(f"Starting scraper for student: {STUDENT_ID}")
    offers = scrape_all_pages()
    print(f"\nTotal offers scraped: {len(offers)}")

    output_path = "outputs/raw_jobs.json"
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(offers, f, ensure_ascii=False, indent=2)

    print(f"Saved to {output_path}")


if __name__ == "__main__":
    main()
