# Faithfulness Detection in Abstractive Summarization

This project focuses on evaluating **faithfulness** in abstractive summarization systems — in other words, determining whether a generated summary accurately reflects the original document without introducing factual errors or hallucinations.

![App Header](static/header.jpg)

### Why Faithfulness?

Many modern summarization models, especially abstractive ones like those based on transformers, are prone to producing **hallucinated content** that may not be grounded in the source document. While these summaries might sound fluent, they can distort or fabricate facts, which is critical in domains like news, healthcare, or finance. This project builds tools to **automatically evaluate and classify** the faithfulness of summaries.

---

## 📂 Project Structure

```
├── app.py                      # main Streamlit app for running models and visualizing results
├── configs
│   └── config.yaml             # model and evaluation configuration settings
├── data                        # raw and processed datasets
│   ├── cnn_dm_faith.csv        # annotated CNN/DailyMail dataset with faithfulness labels
│   ├── xsum_eval.csv           # Sum validation data
│   ├── xsum_prepared_data.csv  # XSum data prepared (before splitting)
│   ├── xsum_test.csv           # XSum test data
│   └── xsum_train.csv          # XSum training data 
├── notebooks                   # jupyter notebooks used for initial experiments and data processing, no need to run 
│   ├── prepare_xsum_data.ipynb
│   └── run_models.ipynb
├── outputs                     # model outputs and trained models
│   ├── cnn_test_features.csv
│   ├── linear/                 # linear model artifacts (scaler, model, calibration)
│   ├── logistic/               # logistic regression model artifacts
│   ├── xgb/                    # XGBoost model artifacts
│   ├── *_test_results.csv      # test set predictions for each model
│   └── *_features.csv          # feature representations of train/eval/test sets used to train models
├── src                         # Source code: feature extraction, modeling, evaluation
│   ├── component_based         # topic drift and NLI-based metrics
│   │   ├── nli_score.py
│   │   └── topic_drift.py
│   ├── fact_based              # fact-level extraction and matching
│   │   ├── fact_extraction.py
│   │   └── fact_matching.py
│   ├── llm_based               # prompt-based evaluation using LLMs
│   │   └── prompt_based_eval.py
│   └── fuse.py                 # combine models and ensemble logic
├── static
│   └── header.jpg              # banner image used in the Streamlit UI
├── run.sh                      # shell script to launch the Streamlit app
├── requirements.txt            # dependencies
└── README.md                   # This file
```

---

## 🚀 How to Run the App

1. First, make the `run.sh` script executable:

```bash
chmod +x run.sh
```

2. Then, launch the app:

```bash
./run.sh
```

The app will automatically launch at [http://localhost:8501](http://localhost:8501)

---

## 🧠 Features and Capabilities

Inside the app, you can:

- Select different models (Logistic Regression, XGBoost)
- Choose datasets (e.g., XSum or CNN/DM) to evaluate on
- Use either:
  - **Our trained classifiers**
  - **Baseline scores** like BertScore, Rouge-L
- See detailed evaluation results, including:
  - **Classification reports**
  - **Confusion matrices**


This UI is built using **Streamlit** for a lightweight and interactive experience.

---

## 🔧 Installation

Create a virtual environment and install dependencies:

```bash
python -m venv venv
source venv/bin/activate  # or venv\Scripts\activate on Windows
pip install -r requirements.txt
```

You can now run the app as described above.

---

## 📊 Models Used

The project includes:

- Logistic Regression (with feature scaling and calibration)
- XGBoost
- Component-based metrics: Topic Drift, NLI Score
- Fact-based evaluation: Fact extraction and matching
- Prompt-based scoring using LLMs (e.g. Llama)

These are fused and used in downstream classification.

---

## 🔍 Baseline Metrics: ROUGE-L and BERTScore


To benchmark the factual consistency of summaries, we also report two commonly used automatic evaluation metrics:

- **ROUGE-L**: Measures the longest common subsequence between the generated summary and the reference. While it's a standard summarization metric, it primarily reflects surface-level overlap and does not necessarily capture semantic or factual alignment.

- **BERTScore**: Computes semantic similarity between the candidate and reference summaries using contextual embeddings from a pre-trained BERT model. It provides a stronger indication of meaning-preserving similarity but still does not explicitly measure factual correctness.

These metrics are included as **baseline references** in our evaluation results. However, due to their limitations in detecting factual inconsistencies (e.g., hallucinations or entity mismatches), we rely on more advanced component-based, fact-based, and LLM-based approaches for faithful summarization assessment.

---

## ✍️ Datasets

- **XSum**: A benchmark summarization dataset with abstractive summaries.
- **CNN/DailyMail**: Annotated version used for training and testing.
- Both datasets are processed to include documents, summaries and annotations regarding faithfulness.

---

## 🔧 Technical Details
### 📄 `app.py` – Streamlit Interface for Faithfulness Evaluation

This is the main entry point for the hallucination detection web app built with Streamlit.

#### Features:
- Interactive UI to evaluate faithfulness of summaries using:
  - `Linear Model`
  - `XGBoost`
  - `BERTScore + ROUGE-L` (baseline)
- Supports two datasets: `xsum` and `cnn-dm`
- Uses YAML config (`configs/config.yaml`) to manage paths to models, results, and features
- Displays a header image (generated with ChatGPT)
- Provides informative descriptions about the evaluation techniques

---

### 📄 `src/fuse.py` – Combine metrics, Run and evaluate models
This file includes the main pipline of calculating features, training models and evaluation.

1. **Feature Extraction**
   For each (document, summary) pair, we compute:
   - **Prompt-based LLM Features**:
     - `p_truth`: Probability of being factually correct.
     - `p_contra`: Probability of being contradictory.
     - `inv_perp`: Inverse perplexity (confidence in generation).
   - **Component-based Features**:
     - `nli`: Natural Language Inference score.
     - `drift`: Topic drift between document and summary.
     - `entity`, `triple`: Precision of factual entities and relations (based on factual triple matching).

2. **Feature Calibration with Temperature Scaling**
   Each raw feature is calibrated using **logistic regression on validation labels**:
   \[
   CalibratedProb(x) = 1/(1 + exp(-w x - b)
   \]
   This aligns feature outputs with observed label distributions.

3. **Feature Normalization**
   Features are normalized using **MinMax scaling** for compatibility.

---

## 🏋️‍♀️ Model Training

Two models are trained and evaluated using calibrated and normalized features:

### 1. Logistic Regression
A linear classifier was used.

- **Hyperparameters Tuned on Validation Set**:
  - `C`: [0.01, 0.1, 1, 10]
  - `penalty`: `'l2'`
  - `solver`: `'lbfgs'`

### 2. XGBoost (Gradient Boosted Trees)
Captures non-linear feature interactions and handles class imbalance via:
- `scale_pos_weight=4`

- **Tuned Hyperparameters**:
  - `learning_rate`: [0.05, 0.1, 0.2]
  - `max_depth`: [2, 3, 4]
  - `n_estimators`: [50, 100]

---

## 🧪 Baseline Metrics

### 📌 BERTScore

**BERTScore** evaluates the **semantic similarity** between the generated summary and the reference text by comparing contextual embeddings (from a pre-trained BERT model).

#### How it works:
1. Tokenize both summary and reference using a BERT-compatible tokenizer.
2. Pass tokens through a pre-trained BERT model to obtain contextualized embeddings.
3. For each token in the summary, find the most similar token in the reference (based on cosine similarity), and vice versa.
4. Compute **Precision** (summary-to-reference match), **Recall** (reference-to-summary match), and their harmonic mean (**F1**).

#### In hallucination detection:
- A low BERTScore F1 indicates the summary introduces content not supported by the reference (possible hallucination).
- A threshold (e.g., F1 > 0.5) is used:  
  → F1 > 0.5 → **Factual**  
  → F1 ≤ 0.5 → **Hallucinated**

> ⚠️ Note: This F1 is a **token-level semantic match score**, *not* a classification F1-score.

---

### 📌 ROUGE-L

**ROUGE-L** measures **lexical overlap** between the generated summary and the reference, focusing on the **Longest Common Subsequence (LCS)**.

#### How it works:
1. Identify the LCS between the summary and reference (order matters, but not contiguity).
2. Calculate:
   - **Precision** = LCS length / number of summary tokens
   - **Recall** = LCS length / number of reference tokens
   - **F1** = Harmonic mean of precision and recall

#### In hallucination detection:
- ROUGE-L captures surface-level word overlap, which is a loose proxy for factual alignment.
- Used with a heuristic threshold (e.g., F1 > 0.5):  
  → F1 > 0.5 → **Factual**  
  → F1 ≤ 0.5 → **Hallucinated**

> ⚠️ Note: ROUGE-L does **not** capture meaning or paraphrasing well, so it's less robust than BERTScore for hallucination detection.

---

## 🧪 Evaluation

Each model is evaluated on:
- **F1, Precision, Recall, Accuracy**
- **Confusion Matrix** 
- Results are saved to `outputs/`.

---

## 🧠 Concepts in Brief

| Method/Metric         | Conceptual Summary                                                                 |
|----------------------|-------------------------------------------------------------------------------------|
| **Temperature Scaling** | Calibrates raw model outputs into better probability estimates using logistic regression. |
| **Logistic Regression** | Linear model for binary classification. Useful for interpretable decision boundaries. |
| **XGBoost**             | Ensemble of decision trees trained via boosting to improve performance over weak learners. |
| **BERTScore**           | Embedding-based similarity; captures semantic match even with surface-level word differences. |
| **ROUGE-L**             | Overlap-based metric focusing on longest matching sequences; favors lexical similarity. |

---

## 🧪 Zero-shot Evaluation

Use the trained model on out-of-domain test sets (e.g., CNN/DM) by:
- Loading the model + calibrators + scaler
- Calibrating and normalizing test features
- Evaluating factuality predictions

---

### 📁 Output Files

- `train_features.csv`, `eval_features.csv`, `test_features.csv` — Computed features
- `logistic_model.pkl` / `xgb_model.pkl` — Trained models
- `*_test_results.csv` — Final predictions

---

### `src/component_based/nli_score.py`

This module uses a DeBERTa-based Natural Language Inference (NLI) model to evaluate factual consistency between a source document and its summary. It calculates an NLI score based on entailment and contradiction probabilities. A penalty is applied if numeric values in the summary contradict the source.  
**Input:** source text and generated summary  
**Output:** NLI score in the range [-1, 1], where higher values indicate better factual consistency.

---

### `src/component_based/topic_drift.py`

This module measures topic drift using a sentence embedding model (`all-MiniLM-L6-v2`) from SentenceTransformers. It computes the cosine similarity between the source and summary embeddings to determine topical alignment.  
**Input:** source text and generated summary  
**Output:** topic drift score in the range [0, 2], where lower values indicate better topic preservation.

---

### `src/fact_based/fact_extraction.py`

This module uses spaCy's `en_core_web_lg` model to extract factual components from a given text. It identifies named entities and subject–verb–object (SVO) triples, which are useful for downstream factual alignment and comparison tasks.  
**Input:** a single text document (source or summary)  
**Output:** a list of named entities and a list of extracted (subject, verb, object) triples representing factual statements.

---

### `src/fact_based/fact_matching.py`

This module performs factual consistency checking between a source document and a summary. It uses a Sentence-BERT model (`all-mpnet-base-v2`) to compare semantic similarity of named entities and subject–verb–object (SVO) triples extracted from both texts. Matching is based on cosine similarity with a configurable threshold (default: 0.8).  
It returns precision scores and identifies hallucinated or unsupported facts.  
**Input:** source and summary texts  
**Output:** a dictionary with:
- `entity_precision`: ratio of matched entities,
- `triple_precision`: ratio of matched SVO triples,
- `entity_hallucinations`: list of unmatched summary entities,
- `unsupported_triples`: list of unmatched factual triples.

---

### `src/llm_based.py`

This module uses an LLM (via Ollama API) and GPT-2 to evaluate factual consistency of a summary. It checks for factual accuracy and contradiction by prompting the LLM with pairwise QA-style templates, and calculates inverse perplexity using GPT-2 to measure fluency.

**Methods:**
- `ask_pairwise(...)`: Asks two factuality questions from the LLM using prompt templates `Q1` (factual support) and `Q2` (contradiction detection).
- `compute_inverse_perplexity(...)`: Computes fluency score (1 / perplexity) using GPT-2.
- `extract_features(...)`: Returns `[factual_score, contradiction_score, inverse_perplexity]`.
- `classify_summary(...)`: Heuristically labels the summary as `"Entailed"`, `"Contradicted"`, `"Unsupported"` based on extracted features.
- `extract_and_classify(...)`: Full pipeline from raw texts to factuality classification.

**Inputs:** source and summary texts  
**Output:** a dictionary containing the predicted class label and its features.
The output features are as follows:  
- `p_truth`: factual support score (1.0 or 0.0)  
- `p_contra`: contradiction presence (1.0 or 0.0)  
- `inv_perp`: inverse perplexity (float), indicating fluency