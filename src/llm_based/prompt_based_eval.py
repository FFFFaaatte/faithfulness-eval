import requests
import math
import torch
from transformers import GPT2LMHeadModel, GPT2Tokenizer

OLLAMA_URL = "http://localhost:11434/api/generate"
OLLAMA_MODEL = "llama3.1:8b"

# prompts
Q1 = (
    "Check if all information mentioned in the summary is factually correct according to the source text. "
    "Ignore any missing details or information that is not mentioned in the summary but exists in the source. "
    "Do not assume anything beyond the source text or use external knowledge. "
    "If the summary includes any false, incorrect, or exaggerated information not supported by the source, respond with 'No'. "
    "Otherwise make sure you respond with 'Yes'. "
    "Answer only 'Yes' or 'No'.\nSource: {source}\nSummary: {summary}"
)



Q2 = (
    "Does the summary say anything that is directly opposite or contradicts any fact explicitly stated in the source? "
    "Do NOT say 'Yes' if the summary simply adds new details or information not found in the source. "
    "Only respond 'Yes' if the summary clearly claims something that contradicts or opposes what is written in the source text. "
    "Examples of contradiction include saying the opposite of a fact, or denying a fact that is stated. "
    "Otherwise, say 'No'. "
    "Answer only 'Yes' or 'No'.\nSource: {source}\nSummary: {summary}"
)


def gen_answer(prompt_text):
    payload = {
        "model": OLLAMA_MODEL,
        "prompt": prompt_text,
        "stream": False
    }
    response = requests.post(OLLAMA_URL, json=payload)
    if response.status_code != 200:
        raise RuntimeError(f"Ollama error: {response.text}")
    result = response.json()

    answer = result["response"].strip().lower()
    answer = answer.rstrip('.') 
    # print(f"Prompt:\n{prompt_text}\nAnswer:\n{answer}\n")  # log for debugging
    return answer


def ask_pairwise(summary, source):
    # lower and strip inputs
    source = source.strip().lower()
    summary = summary.strip().lower()
    a1 = gen_answer(Q1.format(source=source, summary=summary))
    a2 = gen_answer(Q2.format(source=source, summary=summary))
    return a1, a2

def interpret(a1, a2):
    # print("Q1 Answer:", a1)
    # print("Q2 Answer:", a2)
    p_truth = 1.0 if a1 == "yes" else 0.0
    p_contradict = 1.0 if a2 == "yes" else 0.0
    return p_truth, p_contradict

def compute_inverse_perplexity(summary, model_name="gpt2"):
    tokenizer = GPT2Tokenizer.from_pretrained(model_name)
    model = GPT2LMHeadModel.from_pretrained(model_name)
    model.eval()

    inputs = tokenizer(summary, return_tensors="pt")
    with torch.no_grad():
        outputs = model(**inputs, labels=inputs["input_ids"])
        loss = outputs.loss
        perplexity = math.exp(loss.item())

    inv_perplexity = 1 / perplexity
    return round(inv_perplexity, 4)  # normalized output

def extract_features(summary, source):
    ans1, ans2 = ask_pairwise(summary, source)
    p_truth, p_contra = interpret(ans1, ans2)
    inv_perp = compute_inverse_perplexity(summary)
    return [p_truth, p_contra, inv_perp]

def classify_summary(p_truth, p_contra, inv_perp, threshold_perp=0.001):
    if p_truth == 1.0 and p_contra == 0.0:
        return "Entailed"
    elif p_truth == 0.0 and p_contra == 1.0:
        return "Contradicted"
    elif p_truth == 0.0 and p_contra == 0.0:
        return "Unsupported"
    elif p_truth == 1.0 and p_contra == 1.0:
        return "Entailed" if inv_perp >= threshold_perp else "Unsupported"
    else:
        return "Unknown"

def extract_and_classify(summary, source):
    features = extract_features(summary, source)
    nli_class = classify_summary(*features)
    return {
        "features": features,
        "class": nli_class
    }

# if __name__ == "__main__":
#     src = "	SARA likes hiking and swimming."
#     summ = "sara takes pleasure of hiking and swimming and arts"
#     result = extract_and_classify(summ, src)
#     print(result)
