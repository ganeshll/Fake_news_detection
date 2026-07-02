"""Streamlit prototype for explainable fake news detection."""

from __future__ import annotations

import sys
from pathlib import Path

import sklearn  # noqa: F401  # must import before torch: avoids a Windows MKL/OpenMP DLL load-order crash with CUDA torch builds
import numpy as np
import streamlit as st

PROJECT_SRC = Path(__file__).resolve().parents[2]
if str(PROJECT_SRC) not in sys.path:
    sys.path.insert(0, str(PROJECT_SRC))

from fake_news_detection.config import load_config
from fake_news_detection.explainability.attention_viz import plot_attention_scores
from fake_news_detection.explainability.shap_explainer import build_shap_explainer, explain_texts_with_shap
from fake_news_detection.models.baseline import load_baseline_bundle
from fake_news_detection.models.transformer import build_tokenizer, load_transformer_bundle, predict_transformer_probabilities


st.set_page_config(page_title="Explainable Fake News Detection", layout="wide")
st.title("Explainable Fake News Detection")
st.caption("Transformer and TF-IDF baselines with SHAP, attention visualization, and research outputs.")

config = load_config(Path(__file__).resolve().parents[3] / "configs" / "default.yaml")


@st.cache_resource
def load_baseline_model(model_path: str):
    return load_baseline_bundle(model_path)


@st.cache_resource
def load_transformer_components(model_name: str):
    tokenizer = build_tokenizer(model_name)
    return tokenizer


model_choice = st.sidebar.selectbox("Model", ["Transformer", "Logistic Regression", "Naive Bayes", "SVM"])
model_path = st.sidebar.text_input("Baseline model path", "outputs/models/baselines/logistic_regression.joblib")
transformer_path = st.sidebar.text_input("Transformer checkpoint", "outputs/models/transformer/best_model")
transformer_name = st.sidebar.text_input("Transformer name", config.transformer.model_name)
device = st.sidebar.selectbox("Device", ["cpu", "cuda", "mps"])
max_length = st.sidebar.slider("Max sequence length", 64, 512, config.transformer.max_length, step=32)

text_input = st.text_area("Enter an article or claim", height=220, placeholder="Paste a news claim or article body here.")

if st.button("Predict"):
    if not text_input.strip():
        st.warning("Enter text before running inference.")
    elif model_choice == "Transformer":
        checkpoint_path = Path(transformer_path)
        if not checkpoint_path.exists():
            st.error("Transformer checkpoint not found. Train the model first or update the path.")
        else:
            model, tokenizer = load_transformer_bundle(checkpoint_path)
            probabilities = predict_transformer_probabilities(model, tokenizer, [text_input], device=device, max_length=max_length)[0]
            prediction = int(np.argmax(probabilities))
            st.success(f"Predicted class: {prediction}")
            st.write({"class_0_probability": float(probabilities[0]), "class_1_probability": float(probabilities[1]) if len(probabilities) > 1 else None})
    else:
        if not Path(model_path).exists():
            st.error("Baseline model not found. Train the baselines first or update the path.")
        else:
            bundle = load_baseline_model(model_path)
            probability = bundle.pipeline.predict_proba([text_input])[0]
            prediction = int(np.argmax(probability))
            st.success(f"Predicted class: {prediction}")
            st.write({"class_0_probability": float(probability[0]), "class_1_probability": float(probability[1]) if len(probability) > 1 else None})

st.subheader("Research diagnostics")
if text_input.strip() and model_choice == "Transformer":
    if Path(transformer_path).exists():
        model, tokenizer = load_transformer_bundle(transformer_path)
        st.write("Attention visualization and SHAP can be enabled for this loaded checkpoint in the next step.")
        st.caption("The loaded checkpoint is ready for explainability, robustness, and compression workflows.")
    else:
        st.write("Attention visualization and SHAP become available after training a transformer checkpoint.")

st.markdown("---")
st.write("Use the training scripts in `src/fake_news_detection/scripts` to generate checkpoints, metrics, and figures.")
