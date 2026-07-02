# Explainable Fake News Detection using Transformer Models

Research-oriented NLP project for fake news detection with classical TF-IDF baselines, BERT fine-tuning, explainability, robustness analysis, bias analysis, and compression benchmarking.

Full write-up (literature survey, methodology, results, discussion) is in [`paper/research_paper_template.md`](paper/research_paper_template.md).

## Architecture

- `src/fake_news_detection/app/streamlit_app.py`: interactive prototype.
- `src/fake_news_detection/scripts/`: one script per pipeline stage (preprocess, train baselines, train transformer, run experiments, evaluate, export).
- `notebooks/research_workflow.ipynb`: step-by-step research walkthrough.

## Research Workflow

1. Load raw news data from `data/raw/news.csv`.
	The preprocessing layer automatically resolves common column aliases such as `text`, `content`, `article`, `body`, `title`, `headline`, and several label variants.
2. Run preprocessing to create `data/processed/train.csv`, `validation.csv`, and `test.csv`.
3. Train TF-IDF baselines and compare metrics.
4. Fine-tune BERT using the transformer training script.
5. Evaluate confusion matrices, ROC-AUC, SHAP explanations, attention maps, robustness, and bias.
6. Export paper-ready summaries and figures into `reports/`.
7. Launch the Streamlit prototype from the saved artifacts.

## Literature Survey Outline

- Classical fake news detection with lexical, stylistic, and TF-IDF features.
- Transformer-based fine-tuning for contextual semantics.
- Explainable AI for text classification via SHAP and attention.
- Robustness testing under perturbations and distribution shift.
- Bias and fairness analysis on subgroup slices.
- Compression via quantization for deployment efficiency.

See `paper/research_paper_template.md` §2 for the full survey with citations.

## Getting Started

Install dependencies into the project virtual environment:

```bash
project_venv/Scripts/python.exe -m pip install -r requirements.txt
project_venv/Scripts/python.exe -m pip install -e . --no-deps   # registers the fake_news_detection package
```

### GPU notes (Windows)

If you have an NVIDIA GPU, install a CUDA-enabled torch build instead of the CPU wheel, e.g.:

```bash
project_venv/Scripts/python.exe -m pip install --upgrade "torch==2.12.0+cu126" --index-url https://download.pytorch.org/whl/cu126
```

**Known issue:** on Windows, importing `torch` (CUDA build) *before* `scikit-learn` in the same process causes a hard access-violation crash (an MKL/OpenMP DLL load-order conflict). Every entrypoint in this project (`pipeline.py`, `scripts/train_transformer.py`, `app/streamlit_app.py`, `utils.py`) already imports `sklearn` before `torch` to avoid this — if you add a new entrypoint that imports `torch` directly, import `sklearn` first.

Prepare data:

```bash
python -m fake_news_detection.scripts.preprocess_data
```

Train baselines:

```bash
python -m fake_news_detection.scripts.train_baselines
```

Fine-tune BERT:

```bash
python -m fake_news_detection.scripts.train_transformer
```

Evaluate the transformer on the test set (confusion matrix + metrics):

```bash
python -m fake_news_detection.scripts.evaluate_transformer
```

Run robustness/bias experiments on the trained baselines:

```bash
python -m fake_news_detection.scripts.run_experiments
```

Run robustness/bias/compression experiments on the trained transformer:

```bash
python -m fake_news_detection.scripts.run_transformer_experiments
```

Generate SHAP and attention-visualization figures for sample articles:

```bash
python -m fake_news_detection.scripts.run_explainability
```

Export a paper-ready Markdown summary of the baseline metrics:

```bash
python -m fake_news_detection.scripts.export_results
```

Launch Streamlit:

```bash
streamlit run src/fake_news_detection/app/streamlit_app.py
```

## Results (test set, n = 8,980)

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---|---|---|---|---|
| Logistic Regression | 0.9955 | 0.9944 | 0.9963 | 0.9953 | 0.9999 |
| Multinomial Naive Bayes | 0.9753 | 0.9752 | 0.9729 | 0.9741 | 0.9973 |
| Linear SVM (calibrated) | 0.9990 | 0.9988 | 0.9991 | 0.9989 | 1.0000 |
| BERT (fine-tuned, 3 epochs) | 0.9999 | 1.0000 | 0.9998 | 0.9999 | 0.99999 |

BERT robustness under random-deletion perturbation: F1 1.000 → 0.990 (0.96-point degradation, n=1,500 subsample). Text-length bias gap: 0.000 (F1=1.000 in every quartile). Dynamic INT8 quantization: 4.58x smaller (417.7 MB → 91.1 MB) but *not* faster on this CPU (329.9 ms → 389.9 ms single-example latency) — quantization benefit is hardware-dependent and was not free here.

Full results, robustness/bias tables, and discussion of why the baselines are already near-ceiling on this corpus are in the paper (`paper/research_paper_template.md`, §5-6).

## Outputs

- Models: `outputs/models/` (`baselines/*.joblib`, `transformer/best_model/` — self-contained checkpoint with model + tokenizer)
- Metrics: `outputs/metrics/`
  - `baseline_metrics.json` — accuracy/precision/recall/F1/ROC-AUC per baseline
  - `research_summary.json` — baseline robustness + bias analysis
  - `transformer_metrics.json` — BERT test-set metrics
  - `transformer_research_summary.json` — BERT robustness/bias/compression analysis
- Figures: `reports/figures/` (confusion matrices, attention visualizations, SHAP HTML explanations)
- Paper-ready summary: `reports/results_summary.md`
- Run metadata: `runs/`

## Notes

- The Streamlit prototype is wired for a trained checkpoint or baseline bundle.
- The transformer path assumes a fine-tuned BERT checkpoint exists in `outputs/models/transformer/best_model`.
- Training hardware: NVIDIA GTX 1650 Ti (4 GB VRAM). See `configs/default.yaml` and the paper §4.2 for the batch-size/precision tuning done to fit this GPU (batch size 8, FP32 — both FP16 autocast and batch size 16 were empirically *slower* on this card).
