# src/component_based/topic_drift.py

from sentence_transformers import SentenceTransformer, util

# load sbert model
MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
model = SentenceTransformer(MODEL_NAME)

def compute_topic_drift(source: str, summary: str) -> float:
    # calculate topic drift = 1 - cosine_similarity(source, summary)
    embeddings = model.encode([source, summary], normalize_embeddings=True)
    similarity = util.cos_sim(embeddings[0], embeddings[1]).item()
    drift = 1 - similarity
    return drift
