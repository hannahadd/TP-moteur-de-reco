import json
import re
import string
import nltk

nltk.download("stopwords", quiet=True)
from nltk.corpus import stopwords

FRENCH_STOPWORDS = set(stopwords.words("french"))

INPUT_PATH = "outputs/raw_jobs.json"
OUTPUT_PATH = "outputs/cleaned_jobs.json"


# ---------------------------------------------------------------------------
# 1. Salary normalisation
# ---------------------------------------------------------------------------

def normalize_salary(salaire_brut: str) -> int:
    """
    Extract the numeric salary value and convert to an annual gross integer.

    Handled formats (case-insensitive):
      - "67700 euros"          → 67700
      - "68 K euros"           → 68000
      - "58k€"                 → 58000
      - "58300€"               → 58300
      - "35500 €/an"           → 35500
      - "Package : 35500 €/an" → 35500
      - "Rémunération : Rémunération : 61700 EUR" → 61700

    Regex: find the first occurrence of a number optionally followed by 'k'/'K'.
      (\d+(?:[.,]\d+)?)   — integer or decimal (comma or dot separator)
      \s*([kK])?          — optional thousands multiplier (k or K)
    """
    match = re.search(r"(\d+(?:[.,]\d+)?)\s*([kK])?", salaire_brut)
    if not match:
        return 0
    num_str = match.group(1).replace(",", ".")
    value = float(num_str)
    if match.group(2):          # 'k' or 'K' → multiply by 1000
        value *= 1000
    return int(value)


# ---------------------------------------------------------------------------
# 2. Text normalisation
# ---------------------------------------------------------------------------

def normalize_text(description: str) -> list[str]:
    """
    NLP pipeline applied to a job description:
      1. Lowercase
      2. Remove punctuation
      3. Tokenise (split on whitespace)
      4. Remove French stop words (NLTK list)
      5. Keep only alphanumeric tokens
    """
    # 1. Lowercase
    text = description.lower()

    # 2. Remove punctuation (replace each char with a space to avoid merging tokens)
    text = text.translate(str.maketrans(string.punctuation, " " * len(string.punctuation)))

    # 3. Tokenise
    tokens = text.split()

    # 4 & 5. Remove stop words and keep only alphanumeric tokens
    tokens = [t for t in tokens if t.isalnum() and t not in FRENCH_STOPWORDS]

    return tokens


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def process():
    with open(INPUT_PATH, encoding="utf-8") as f:
        raw_jobs = json.load(f)

    cleaned = []
    for job in raw_jobs:
        cleaned.append({
            "id_offre": job["id_offre"],
            "titre": job["titre"],
            "salaire_num": normalize_salary(job["salaire_brut"]),
            "tokens_description": normalize_text(job["description"]),
        })

    with open(OUTPUT_PATH, "w", encoding="utf-8") as f:
        json.dump(cleaned, f, ensure_ascii=False, indent=2)

    print(f"Saved {len(cleaned)} cleaned jobs → {OUTPUT_PATH}")
    return cleaned


if __name__ == "__main__":
    results = process()

    # Quick sanity check
    print("\n--- Aperçu (3 premières offres) ---")
    for job in results[:3]:
        print(f"\n{job['id_offre']} | {job['titre']}")
        print(f"  salaire_num      : {job['salaire_num']}")
        print(f"  tokens (10 max)  : {job['tokens_description'][:10]}")
