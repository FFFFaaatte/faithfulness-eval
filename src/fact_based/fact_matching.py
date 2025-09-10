# src/fact_based/fact_matching.py

from sentence_transformers import SentenceTransformer, util
from src.fact_based.fact_extraction import extract_entities, extract_svo_triples


model = SentenceTransformer("sentence-transformers/all-mpnet-base-v2")


def compute_similarity(a, b, threshold=0.8):
    emb1 = model.encode(a, convert_to_tensor=True)
    emb2 = model.encode(b, convert_to_tensor=True)
    sim = util.pytorch_cos_sim(emb1, emb2).item()
    return sim >= threshold

def match_entities(summary_ents, source_ents):
    supported = []
    hallucinated = []
    for ent in summary_ents:
        found = any(compute_similarity(ent, src_ent) for src_ent in source_ents)
        (supported if found else hallucinated).append(ent)
    return supported, hallucinated

def match_triples(summary_triples, source_triples):
    supported = []
    unsupported = []
    for triple in summary_triples:
        found = False
        for src_triple in source_triples:
            subj_sim = compute_similarity(triple[0], src_triple[0])
            verb_sim = compute_similarity(triple[1], src_triple[1])
            obj_sim  = compute_similarity(triple[2], src_triple[2])
            if subj_sim and verb_sim and obj_sim:
                found = True
                break
        if found:
            supported.append(triple)
        else:
            unsupported.append(triple)
    return supported, unsupported

def calculate_fact_scores(summary_text, source_text):
    summary_ents = extract_entities(summary_text)
    source_ents  = extract_entities(source_text)
    
    summary_svos = extract_svo_triples(summary_text)
    source_svos  = extract_svo_triples(source_text)

    supported_ents, hallucinated_ents = match_entities(summary_ents, source_ents)
    supported_triples, unsupported_triples = match_triples(summary_svos, source_svos)

    entity_precision = len(supported_ents) / len(summary_ents) if summary_ents else 1.0
    triple_precision = len(supported_triples) / len(summary_svos) if summary_svos else 1.0

    return {
        "entity_precision": entity_precision,
        "triple_precision": triple_precision,
        "entity_hallucinations": hallucinated_ents,
        "unsupported_triples": [{"triple": t, "status": "Unsupported"} for t in unsupported_triples]
    }
