import os
import time
import warnings
import streamlit as st
import joblib
import torch
import streamlit as st
import yaml
import base64
import io
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import GridSearchCV

from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import (
    precision_score,
    recall_score,
    f1_score,
    accuracy_score,
    confusion_matrix,
    ConfusionMatrixDisplay,
    classification_report
)

from xgboost import XGBClassifier
from bert_score import score as bert_score
from rouge_score import rouge_scorer

from src.component_based.nli_score import compute_nli_score
from src.component_based.topic_drift import compute_topic_drift
from src.fact_based.fact_matching import calculate_fact_scores
from src.llm_based.prompt_based_eval import extract_features

def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}")

# prepare data 
def load_and_prepare_data(filepath, sample_size=None, random_state=42):
    log(f"loading data from: {filepath}")
    df = pd.read_csv(filepath)
    df['label'] = df['label'].map({'yes': 1, 'no': 0})
    if sample_size:
        df = df.sample(sample_size, random_state=random_state).reset_index(drop=True)
    return df[['summary', 'document', 'label']]

# calculate features including(prompt-based,feature-based and component-based)
def compute_features(df, verbose=True):
    log("computing features...")
    rows = []
    for i, row in df.iterrows():
        if verbose:
            log(f"row {i + 1}/{len(df)}")
        nli = compute_nli_score(row['document'], row['summary'])
        drift = compute_topic_drift(row['document'], row['summary'])
        fact = calculate_fact_scores(row['summary'], row['document'])
        p_truth, p_contra, inv_perp = extract_features(row['summary'], row['document'])
        rows.append({
            'nli': nli,
            'drift': drift,
            'entity': fact['entity_precision'],
            'triple': fact['triple_precision'],
            'p_truth': p_truth,
            'p_contra': 1 - p_contra,
            'inv_perp': inv_perp
        })
    feats = pd.DataFrame(rows)
    return df.join(feats)

def calculate_features(train_path = None, calib_path= None, test_path= None,
                         sample_train=None, sample_calib=None, sample_test=None,
                         save_path="outputs/xsum_",test= False):
    os.makedirs(save_path, exist_ok=True)
    
    if not test:
        train_df = load_and_prepare_data(train_path, sample_train)
        calib_df = load_and_prepare_data(calib_path, sample_calib)
    test_df = load_and_prepare_data(test_path, sample_test)

    if not test:
        train_df = compute_features(train_df)
        calib_df = compute_features(calib_df)
    test_df = compute_features(test_df)

    # save raw features 
    if not test:
        train_df.to_csv(save_path + "train_features.csv", index=False)
        calib_df.to_csv(save_path + "eval_features.csv", index=False)
    test_df.to_csv(save_path + "test_features.csv", index=False)

# load datasets
def load_data(train_path="outputs/xsum_train_features.csv",
              val_path="outputs/xsum_eval_features.csv",
              test_path="outputs/xsum_test_features.csv"):
    df_train = pd.read_csv(train_path)
    df_val = pd.read_csv(val_path)
    df_test = pd.read_csv(test_path)
    return df_train, df_val, df_test

# calibrate raw feature scores using temperature scaling
def temperature_scaling(prob_scores, labels):
    lr = LogisticRegression(max_iter=1000)
    lr.fit(prob_scores.reshape(-1, 1), labels)
    probs = lr.predict_proba(prob_scores.reshape(-1, 1))[:, 1]
    return probs, lr

# normalize features
def normalize_features(X):
    scaler = MinMaxScaler()
    X_scaled = scaler.fit_transform(X)
    return X_scaled, scaler

# print classification reports and save test predicted labels
def evaluate_and_save(y_true, y_pred_probs, threshold=0.5, save_path="./outputs/fused_results.csv"):
    y_pred = (y_pred_probs >= threshold).astype(int)
    precision = precision_score(y_true, y_pred)
    recall = recall_score(y_true, y_pred)
    f1 = f1_score(y_true, y_pred)
    accuracy = accuracy_score(y_true, y_pred)

    st.write("### Classification Report")
    report = classification_report(y_true, y_pred, digits=4, output_dict=True)
    report_df = pd.DataFrame(report).transpose()
    st.dataframe(report_df.style.format("{:.4f}"))

    results_df = pd.DataFrame({
        'predicted_score': y_pred_probs,
        'predicted_label': y_pred,
        'true_label': y_true
    })

    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    results_df.to_csv(save_path, index=False)
    st.success(f"Saved results to: {save_path}")

    return precision, recall, f1, accuracy

# evaluate using bertscore as a baseline
def compute_bertscore(summaries, documents, threshold=0.5): 
    _, _, F1 = bert_score(summaries, documents, lang='en', rescale_with_baseline=True)
    scores = F1.tolist()
    pred_labels = [1 if f1 >= threshold else 0 for f1 in scores]
    return pred_labels

# evaluate using rouge-l as a baseline
def compute_rouge_l(summaries, documents, threshold=0.5):
    scorer = rouge_scorer.RougeScorer(['rougeL'], use_stemmer=True)
    scores = []
    for summary, doc in zip(summaries, documents):
        result = scorer.score(doc, summary)
        rouge_l_f1 = result['rougeL'].fmeasure
        scores.append(rouge_l_f1)
    pred_labels = [1 if s >= threshold else 0 for s in scores]
    
    return pred_labels

# train logistic model on train, find best params on val, evaluate on test
def train_logistic(model_save_path, result_save_path):
    df_train, df_val, df_test = load_data()
    features = ['p_truth', 'p_contra', 'inv_perp', 'nli', 'drift', 'entity', 'triple']
    y_train = df_train['label']
    y_val = df_val['label']
    y_test = df_test['label']

    calibrated_train = pd.DataFrame()
    calibrated_val = pd.DataFrame()
    calibrated_test = pd.DataFrame()
    calibrators = {}

    for feature in features:
        train_probs, calibrator = temperature_scaling(df_train[feature].values, y_train.values)
        calibrators[feature] = calibrator
        calibrated_train[feature] = train_probs
        calibrated_val[feature] = calibrator.predict_proba(df_val[[feature]].values)[:, 1]
        calibrated_test[feature] = calibrator.predict_proba(df_test[[feature]].values)[:, 1]

    X_train_scaled, scaler = normalize_features(calibrated_train)
    X_val_scaled = scaler.transform(calibrated_val)
    X_test_scaled = scaler.transform(calibrated_test)

    param_grid = {
        'C': [0.01, 0.1, 1, 10],
        'penalty': ['l2'],
        'solver': ['lbfgs']
    }
    grid = GridSearchCV(LogisticRegression(max_iter=1000, class_weight='balanced'),
                        param_grid, scoring='f1', cv=3)
    grid.fit(X_val_scaled, y_val)
    best_params = grid.best_params_

    clf = LogisticRegression(max_iter=1000, class_weight='balanced', **best_params)
    clf.fit(X_train_scaled, y_train)

    os.makedirs(model_save_path, exist_ok=True)
    joblib.dump(clf, os.path.join(model_save_path, 'logistic_model.pkl'))
    joblib.dump(scaler, os.path.join(model_save_path, 'scaler.pkl'))
    joblib.dump(calibrators, os.path.join(model_save_path, 'calibrators.pkl'))

    y_test_probs = clf.predict_proba(X_test_scaled)[:, 1]
    evaluate_and_save(y_test, y_test_probs, threshold=0.5, save_path=result_save_path)

    cm = confusion_matrix(y_test, (y_test_probs >= 0.5).astype(int))
    fig, ax = plt.subplots()
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=["Non-Factual", "Factual"])
    disp.plot(cmap="Blues", ax=ax)
    plt.title("Confusion Matrix - Linear model")
    plt.tight_layout()

    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=150)
    buf.seek(0)
    st.image(buf, width=400)
    plt.close(fig)

# train xgb model on train, find best params on val, evaluate on test
def train_xgb(model_save_path, result_save_path):
    df_train, df_val, df_test = load_data()
    features = ['p_truth', 'p_contra', 'inv_perp', 'nli', 'drift', 'entity', 'triple']
    y_train = df_train['label']
    y_val = df_val['label']
    y_test = df_test['label']

    calibrated_train = pd.DataFrame()
    calibrated_val = pd.DataFrame()
    calibrated_test = pd.DataFrame()
    calibrators = {}

    for feature in features:
        train_probs, calibrator = temperature_scaling(df_train[feature].values, y_train.values)
        calibrators[feature] = calibrator
        calibrated_train[feature] = train_probs
        calibrated_val[feature] = calibrator.predict_proba(df_val[[feature]].values)[:, 1]
        calibrated_test[feature] = calibrator.predict_proba(df_test[[feature]].values)[:, 1]

    X_train_scaled, scaler = normalize_features(calibrated_train)
    X_val_scaled = scaler.transform(calibrated_val)
    X_test_scaled = scaler.transform(calibrated_test)

    param_grid = {
        'learning_rate': [0.05, 0.1, 0.2],
        'max_depth': [2, 3, 4],
        'n_estimators': [50, 100]
    }
    grid = GridSearchCV(XGBClassifier(eval_metric='logloss',
                                      scale_pos_weight=4, random_state=42),
                        param_grid, scoring='f1', cv=3)
    grid.fit(X_val_scaled, y_val)
    best_params = grid.best_params_

    clf = XGBClassifier(eval_metric='logloss',
                        scale_pos_weight=4, random_state=42, **best_params)
    clf.fit(X_train_scaled, y_train)

    os.makedirs(model_save_path, exist_ok=True)
    joblib.dump(clf, os.path.join(model_save_path, 'xgb_model.pkl'))
    joblib.dump(scaler, os.path.join(model_save_path, 'scaler.pkl'))
    joblib.dump(calibrators, os.path.join(model_save_path, 'calibrators.pkl'))

    y_test_probs = clf.predict_proba(X_test_scaled)[:, 1]
    evaluate_and_save(y_test, y_test_probs, threshold=0.5, save_path=result_save_path)


    cm = confusion_matrix(y_test, (y_test_probs >= 0.5).astype(int))
    fig, ax = plt.subplots()
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=["Non-Factual", "Factual"])
    disp.plot(cmap="Blues", ax=ax)
    plt.title("Confusion Matrix - XGBoost")
    plt.tight_layout()

    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=150)
    buf.seek(0)
    st.image(buf, width=400)
    plt.close(fig)

# use the weights of model trained on xsum dataset to evaluate on cnn dataset
def evaluate_pretrained_model(model_path,result_save_path, model_type='logistic'):
    _, _, df_test = load_data(test_path="outputs/cnn_test_features.csv")
    features = ['p_truth', 'p_contra', 'inv_perp', 'nli', 'drift', 'entity', 'triple']
    y_test = df_test['label']

    calibrators = joblib.load(os.path.join(model_path, 'calibrators.pkl'))
    scaler = joblib.load(os.path.join(model_path, 'scaler.pkl'))
    
    model_file = 'logistic_model.pkl' if model_type == 'logistic' else 'xgb_model.pkl'
    clf = joblib.load(os.path.join(model_path, model_file))

    calibrated_test = pd.DataFrame()
    for feature in features:
        calibrator = calibrators[feature]
        calibrated_test[feature] = calibrator.predict_proba(df_test[[feature]].values)[:, 1]

    X_test_scaled = scaler.transform(calibrated_test)
    y_test_probs = clf.predict_proba(X_test_scaled)[:, 1]
    y_test_pred = (y_test_probs >= 0.5).astype(int)
    evaluate_and_save(y_test, y_test_probs, threshold=0.5, save_path=result_save_path)

    cm = confusion_matrix(y_test, y_test_pred)
    fig, ax = plt.subplots()
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=["Non-Factual", "Factual"])
    disp.plot(cmap="Blues", ax=ax)
    plt.title("Confusion Matrix - only tested")
    plt.tight_layout()

    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=150)
    buf.seek(0)
    st.image(buf, width=400)
    plt.close(fig)

# train and evaluate the logistic model on the same set
def evaluate_logistic_on_test(calibrator_path, scaler_path, result_save_path):
    _, _, df_test = load_data(test_path="outputs/cnn_test_features.csv")
    features = ['p_truth', 'p_contra', 'inv_perp', 'nli', 'drift', 'entity', 'triple']
    y_test = df_test['label']

    calibrators = joblib.load(calibrator_path)
    scaler = joblib.load(scaler_path)

    calibrated_test = pd.DataFrame()
    for feature in features:
        calibrator = calibrators[feature]
        calibrated_test[feature] = calibrator.predict_proba(df_test[[feature]].values)[:, 1]

    X_test_scaled = scaler.transform(calibrated_test)

    clf = LogisticRegression(max_iter=10)
    clf.fit(X_test_scaled, y_test)

    y_pred_probs = clf.predict_proba(X_test_scaled)[:, 1]
    y_pred = (y_pred_probs >= 0.5).astype(int)

    evaluate_and_save(y_test, y_pred_probs, threshold=0.5, save_path=result_save_path)

    cm = confusion_matrix(y_test, y_pred)
    fig, ax = plt.subplots()
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=["Non-Factual", "Factual"])
    disp.plot(cmap="Blues", ax=ax)
    plt.title("Confusion Matrix - Linear")
    plt.tight_layout()

    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=150)
    buf.seek(0)
    st.image(buf, width=400)
    plt.close(fig)

# train and evaluate xgb model on the same set
def evaluate_xgboost_on_test(calibrator_path, scaler_path,result_save_path):
    _, _, df_test = load_data(test_path="outputs/cnn_test_features.csv")
    features = ['p_truth', 'p_contra', 'inv_perp', 'nli', 'drift', 'entity', 'triple']
    y_test = df_test['label']

    calibrators = joblib.load(calibrator_path)
    scaler = joblib.load(scaler_path)

    calibrated_test = pd.DataFrame()
    for feature in features:
        calibrator = calibrators[feature]
        calibrated_test[feature] = calibrator.predict_proba(df_test[[feature]].values)[:, 1]

    X_test_scaled = scaler.transform(calibrated_test)

    clf = XGBClassifier(eval_metric='logloss')
    clf.fit(X_test_scaled, y_test)

    y_pred_probs = clf.predict_proba(X_test_scaled)[:, 1]
    y_pred = (y_pred_probs >= 0.5).astype(int)

    evaluate_and_save(y_test, y_pred_probs, threshold=0.5, save_path=result_save_path)

    cm = confusion_matrix(y_test, y_pred)
    fig, ax = plt.subplots()
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=["Non-Factual", "Factual"])
    disp.plot(cmap="Blues", ax=ax)
    plt.title("Confusion Matrix - XGBoost")
    plt.tight_layout()

    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=150)
    buf.seek(0)
    st.image(buf, width=400)
    plt.close(fig)


def evaluate_baselines(path):
    df_test = pd.read_csv(path)

    summaries = df_test['summary'].tolist()
    documents = df_test['document'].tolist()
    label = df_test['label'].tolist()

    # bertscore
    pred_labels = compute_bertscore(summaries, documents)
    report = classification_report(label, pred_labels, digits=4, output_dict=True)
    report_df = pd.DataFrame(report).transpose()
    st.write("### BERTScore Classification Report")
    st.dataframe(report_df.style.format("{:.4f}"))

    cm = confusion_matrix(label, pred_labels)
    fig, ax = plt.subplots()
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=["Non-Factual", "Factual"])
    disp.plot(cmap="Blues", ax=ax)
    plt.title("Confusion Matrix - BERTScore")
    plt.tight_layout()

    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=150)
    buf.seek(0)
    st.image(buf, width=400)
    plt.close(fig)

    # rouge-l
    pred_labels = compute_rouge_l(summaries, documents)
    report = classification_report(label, pred_labels, digits=4, output_dict=True)
    report_df = pd.DataFrame(report).transpose()
    st.write("### ROUGE-L Classification Report")
    st.dataframe(report_df.style.format("{:.4f}"))

    cm = confusion_matrix(label, pred_labels)
    fig, ax = plt.subplots()
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=["Non-Factual", "Factual"])
    disp.plot(cmap="Blues", ax=ax)
    plt.title("Confusion Matrix - ROUGE-L")
    plt.tight_layout()

    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=150)
    buf.seek(0)
    st.image(buf, width=400)
    plt.close(fig)
