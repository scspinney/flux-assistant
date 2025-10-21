import os, json
from pathlib import Path
from sentence_transformers import SentenceTransformer
import faiss, numpy as np

DATASET_ROOT = Path(os.environ.get("FLUX_DATASET_ROOT", "/data/superdemo_real")).resolve()
INDEX_DIR = Path(os.environ.get("RAG_INDEX_DIR", "/index")).resolve()
INDEX_DIR.mkdir(exist_ok=True)

encoder = SentenceTransformer("all-MiniLM-L6-v2")
docs = []

def add_doc(text, meta):
    if text.strip():
        docs.append({"text": text[:2000], "meta": meta})

# Basic metadata
for f in ["dataset_description.json", "README", "README.md"]:
    p = DATASET_ROOT / f
    if p.exists():
        add_doc(p.read_text(), {"source": str(p)})

part = DATASET_ROOT / "participants.tsv"
if part.exists():
    add_doc("\n".join(part.read_text().splitlines()[:15]), {"source": str(part)})

# Summary of subjects/sessions
summary = []
for sub in DATASET_ROOT.glob("sub-*"):
    if sub.is_dir():
        sessions = [s.name for s in sub.glob("ses-*")]
        summary.append(f"{sub.name}: {len(sessions)} sessions")
add_doc("\n".join(summary[:200]), {"source": "bids_tree"})

# Save embeddings
texts = [d["text"] for d in docs]
emb = encoder.encode(texts, normalize_embeddings=True)
index = faiss.IndexFlatIP(emb.shape[1])
index.add(np.array(emb, dtype="float32"))
faiss.write_index(index, str(INDEX_DIR / "index.faiss"))
json.dump(docs, open(INDEX_DIR / "docs.json", "w"))
print(f"Indexed {len(docs)} docs to {INDEX_DIR}")
