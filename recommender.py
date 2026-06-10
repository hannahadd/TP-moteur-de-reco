import json
import math
from collections import Counter

INPUT_PATH = "outputs/cleaned_jobs.json"
INDEX_PATH = "outputs/tfidf_index.json"
RECO_PATH = "outputs/recommendations.json"

PROFILES = {
    "Profil_A": ["python", "sql", "spark", "hadoop", "scala"],
    "Profil_B": ["python", "transformers", "nlp", "pytorch", "regex"],
    "Profil_C": ["python", "django", "api", "git", "bash"],
}


# ---------------------------------------------------------------------------
# 1. TF-IDF and inverted index
# ---------------------------------------------------------------------------

def build_tfidf(jobs: list[dict]) -> tuple[dict, dict, dict]:
    """
    Returns:
        tfidf    : {id_offre: {token: tfidf_score}}
        idf      : {token: idf_value}
        inv_index: {token: {id_offre: tfidf_score}}   ← the inverted index
    """
    N = len(jobs)

    # TF: relative term frequency per document
    # TF(t, d) = count(t in d) / total_tokens(d)
    doc_tf: dict[str, dict[str, float]] = {}
    for job in jobs:
        tokens = job["tokens_description"]
        total = len(tokens)
        counts = Counter(tokens)
        doc_tf[job["id_offre"]] = (
            {t: c / total for t, c in counts.items()} if total > 0 else {}
        )

    # DF: how many documents contain each token
    df: Counter = Counter()
    for job in jobs:
        for token in set(job["tokens_description"]):
            df[token] += 1

    # IDF: IDF(t) = log(N / DF(t))   [natural log]
    idf: dict[str, float] = {t: math.log(N / df_val) for t, df_val in df.items()}

    # TF-IDF and inverted index
    tfidf: dict[str, dict[str, float]] = {}
    inv_index: dict[str, dict[str, float]] = {}

    for job in jobs:
        id_offre = job["id_offre"]
        tfidf[id_offre] = {}
        for token, tf in doc_tf[id_offre].items():
            score = tf * idf[token]
            tfidf[id_offre][token] = score
            inv_index.setdefault(token, {})[id_offre] = round(score, 6)

    return tfidf, idf, inv_index


# ---------------------------------------------------------------------------
# 2. Cosine similarity
# ---------------------------------------------------------------------------

def cosine_similarity(vec_a: dict, vec_b: dict) -> float:
    """Cosine similarity between two sparse vectors (dicts token→weight)."""
    # Only iterate over keys in vec_a that also exist in vec_b (dot product)
    dot = sum(vec_a[t] * vec_b[t] for t in vec_a if t in vec_b)
    norm_a = math.sqrt(sum(v * v for v in vec_a.values()))
    norm_b = math.sqrt(sum(v * v for v in vec_b.values()))
    if norm_a == 0 or norm_b == 0:
        return 0.0
    return dot / (norm_a * norm_b)


# ---------------------------------------------------------------------------
# 3. Recommendation engine
# ---------------------------------------------------------------------------

def recommend(
    profiles: dict[str, list[str]],
    tfidf: dict[str, dict[str, float]],
    idf: dict[str, float],
    top_k: int = 3,
) -> dict[str, list[dict]]:
    """
    For each profile, build a profile vector using IDF weights, then rank
    all job offers by cosine similarity (descending) and return top_k.
    """
    recommendations: dict[str, list[dict]] = {}

    for profile_name, keywords in profiles.items():
        # Profile vector: weight of keyword k = IDF(k) if k is known, else 0
        profile_vec = {k: idf[k] for k in keywords if k in idf}

        # Score every job offer
        scores = []
        for id_offre, doc_vec in tfidf.items():
            sim = cosine_similarity(profile_vec, doc_vec)
            scores.append({"id_offre": id_offre, "score": round(sim, 4)})

        scores.sort(key=lambda x: x["score"], reverse=True)
        recommendations[profile_name] = scores[:top_k]

    return recommendations


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    with open(INPUT_PATH, encoding="utf-8") as f:
        jobs = json.load(f)

    print(f"Loaded {len(jobs)} cleaned job offers.")

    # --- Build TF-IDF ---
    tfidf, idf, inv_index = build_tfidf(jobs)
    print(f"Vocabulary size: {len(idf)} unique tokens.")

    # Save inverted index
    with open(INDEX_PATH, "w", encoding="utf-8") as f:
        json.dump(inv_index, f, ensure_ascii=False, indent=2)
    print(f"Inverted index saved → {INDEX_PATH}")

    # --- Recommendations ---
    reco = recommend(PROFILES, tfidf, idf)

    with open(RECO_PATH, "w", encoding="utf-8") as f:
        json.dump(reco, f, ensure_ascii=False, indent=2)
    print(f"Recommendations saved → {RECO_PATH}\n")

    # --- Display ---
    for profile_name, top in reco.items():
        print(f"{profile_name}:")
        for r in top:
            print(f"  {r['id_offre']}  score={r['score']:.4f}")
        print()

    # --- TF-IDF detail for 'python' (for Rapport) ---
    print("=== Détail calcul TF-IDF pour le mot 'python' ===")
    N = len(jobs)
    token = "python"
    docs_with_python = [j for j in jobs if token in j["tokens_description"]]
    df_python = len(docs_with_python)
    idf_python = math.log(N / df_python)
    print(f"N (nb documents)      = {N}")
    print(f"DF(python)            = {df_python}")
    print(f"IDF(python)           = log({N}/{df_python}) = {idf_python:.6f}")
    print()
    for job in docs_with_python[:3]:
        tokens = job["tokens_description"]
        count = tokens.count(token)
        total = len(tokens)
        tf = count / total
        tfidf_val = tf * idf_python
        print(f"  Offre {job['id_offre']}:")
        print(f"    count(python)={count}, total_tokens={total}")
        print(f"    TF  = {count}/{total} = {tf:.6f}")
        print(f"    IDF = {idf_python:.6f}")
        print(f"    TF-IDF = {tf:.6f} × {idf_python:.6f} = {tfidf_val:.6f}")
        print()


if __name__ == "__main__":
    main()
