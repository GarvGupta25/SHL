import os
import json
import faiss
from sentence_transformers import SentenceTransformer

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_NAME = "BAAI/bge-small-en-v1.5"
QUERY_PREFIX = "Represent this sentence for searching relevant passages: "

INDEX_PATH = os.path.join(SCRIPT_DIR, "catalog.index")
META_PATH = os.path.join(SCRIPT_DIR, "catalog_meta.json")

model = SentenceTransformer(MODEL_NAME)
index = faiss.read_index(INDEX_PATH)

with open(META_PATH, "r", encoding="utf-8") as f:
    catalog = json.load(f)

_by_lower_name = {entry["name"].strip().lower(): entry for entry in catalog}


def find_by_name(name: str):
    """Best-effort exact/substring match against catalog names — used so
    'compare OPQ vs GSA' resolves to the real product, not whatever the
    embedding index happens to think is closest."""
    if not name:
        return None
    needle = name.strip().lower()
    if needle in _by_lower_name:
        return _by_lower_name[needle]
    candidates = [e for n, e in _by_lower_name.items() if needle in n or n in needle]
    if len(candidates) == 1:
        return candidates[0]
    return None


def retrieve(query: str, k: int = 15, filters: dict = None):
    query_vec = model.encode(
        [QUERY_PREFIX + query],
        normalize_embeddings=True,
        convert_to_numpy=True,
    ).astype("float32")

    scores, idxs = index.search(query_vec, k)

    results = []
    for score, idx in zip(scores[0], idxs[0]):
        if idx == -1:
            continue
        entry = catalog[idx]
        results.append({"score": float(score), "entry": entry})

    if filters:
        results = _apply_filters(results, filters)

    return results


def _apply_filters(results, filters):
    filtered = []
    for r in results:
        entry = r["entry"]
        if "max_duration" in filters:
            dur_str = entry.get("duration", "")
            digits = "".join(c for c in dur_str if c.isdigit())
            if digits and int(digits) > filters["max_duration"]:
                continue
        filtered.append(r)
    return filtered


if __name__ == "__main__":
    test_query = "test for entry level customer service role, needs to measure communication skills"
    results = retrieve(test_query, k=5)
    print(f"Query: {test_query}\n")
    for r in results:
        print(f"  score={r['score']:.4f}  {r['entry']['name']}")
        print(f"    {r['entry']['link']}")