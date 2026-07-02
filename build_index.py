import json
import numpy as np
import faiss
from sentence_transformers import SentenceTransformer

MODEL_NAME = "BAAI/bge-small-en-v1.5"

def build_passage_text(entry):
    parts = [
        entry["name"],
        entry.get("description", ""),
        "Job levels: " + ", ".join(entry.get("job_levels", [])),
        "Category: " + ", ".join(entry.get("keys", [])),
    ]
    return " | ".join(p for p in parts if p.strip())

# Updated to use explicit utf-8 encoding
with open("catalog_clean.json", "r", encoding="utf-8") as f:
    catalog = json.load(f)

print(f"Loaded {len(catalog)} entries")

model = SentenceTransformer(MODEL_NAME)

passages = [build_passage_text(e) for e in catalog]
print("Example passage text:", passages[0][:150])

embeddings = model.encode(
    passages,
    batch_size=32,
    show_progress_bar=True,
    normalize_embeddings=True,
    convert_to_numpy=True,
).astype("float32")

print("Embeddings shape:", embeddings.shape)

dim = embeddings.shape[1]
index = faiss.IndexFlatIP(dim)
index.add(embeddings)
print("FAISS index size:", index.ntotal)

faiss.write_index(index, "catalog.index")
np.save("catalog_vectors.npy", embeddings)

# Updated to use explicit utf-8 encoding for the dump
with open("catalog_meta.json", "w", encoding="utf-8") as f:
    json.dump(catalog, f, ensure_ascii=False, indent=2)

print("Saved: catalog.index, catalog_vectors.npy, catalog_meta.json")