# src/component_based/nli_score.py

from transformers import AutoTokenizer, AutoModelForSequenceClassification
import torch
import torch.nn.functional as F
import re

# load deberta model for nli
MODEL_NAME = "cross-encoder/nli-deberta-v3-base"
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
model = AutoModelForSequenceClassification.from_pretrained(MODEL_NAME)
# tokenizer = AutoTokenizer.from_pretrained("roberta-large-mnli")
# model = AutoModelForSequenceClassification.from_pretrained("roberta-large-mnli")
model.eval()

# idea: process numbers seperately to detect contradictions better
def extract_numbers(text):
    return re.findall(r'\d+(?:\.\d+)?', text)

def has_numeric_conflict(source, summary):
    src_nums = set(extract_numbers(source))
    summ_nums = set(extract_numbers(summary))
    return not summ_nums.issubset(src_nums)


def compute_nli_score(source: str, summary: str) -> float:
    inputs = tokenizer(source, summary, return_tensors="pt", truncation=True, padding=True)
    with torch.no_grad():
        logits = model(**inputs).logits
        probs = F.softmax(logits, dim=1).squeeze()

    # labels: [entailment, neutral, contradiction]
    p_entail = probs[0].item()
    p_neutral = probs[1].item()
    p_contra = probs[2].item()

    # print("Entailment:", p_entail)
    # print("Neutral:", p_neutral)
    # print("Contradiction:", p_contra)

    nli_score = p_entail - p_contra

    # penalty if there is a numerical conflict
    if has_numeric_conflict(source, summary):
        nli_score -= 0.6

    nli_score = max(min(nli_score, 1.0), -1.0)

    return nli_score