# Explainable Fake News Detection using Transformer Models

## Abstract

Fake news detection is commonly framed as a binary text classification problem, yet most published systems are evaluated only on aggregate accuracy, leaving open questions about *why* a model decided a story is fake, how brittle that decision is to superficial perturbation, and whether performance is uniform across article lengths and styles. This project builds an end-to-end, research-grade pipeline for fake news detection that combines (1) classical TF-IDF baselines (Logistic Regression, Multinomial Naive Bayes, and a calibrated linear SVM), (2) a fine-tuned BERT (`bert-base-uncased`) transformer classifier, and (3) a research-analysis layer covering explainability (SHAP and attention visualization), adversarial robustness (random deletion, swap, and character-noise perturbations), subgroup bias (performance across text-length quartiles), and model compression (dynamic INT8 quantization). All models are trained and evaluated on a 44,898-article corpus of labeled real/fake news. The TF-IDF baselines already reach near-ceiling performance (SVM F1 = 0.999, Logistic Regression F1 = 0.995), which we argue reflects strong lexical/stylistic separability in this corpus (e.g., wire-service formatting conventions) rather than evidence that the task is semantically trivial — a point we return to in the Discussion. The fine-tuned BERT classifier edges out even the SVM (test accuracy = 0.9999, F1 = 0.9999, ROC-AUC = 0.99999), and on a 1,500-example stress-test subsample shows a small but non-zero robustness gap under random-deletion perturbation (F1 1.000 → 0.990, a 0.96-point degradation) and a zero measured bias gap across text-length quartiles. Post-training dynamic INT8 quantization shrinks the model 4.6x (417.7 MB → 91.1 MB) but does not reduce CPU latency on our test hardware (329.9 ms → 389.9 ms), a reminder that quantization's benefits are hardware- and batch-size-dependent rather than guaranteed. We report robustness degradation under perturbation, subgroup F1 gaps across text-length buckets, and the latency/size trade-off obtained via dynamic quantization, and discuss the implications of the near-ceiling scores for dataset design in future fake-news benchmarks.

## 1. Introduction

### 1.1 Motivation and societal impact

The rapid, low-cost distribution of news through social platforms has made automated fake-news detection a practically important problem: manual fact-checking cannot scale to the volume of content produced daily, and mis/disinformation has documented effects on public health behavior, financial markets, and electoral processes. At the same time, a classifier that is accurate but opaque is of limited use in a moderation or fact-checking workflow, where a human reviewer needs to know *which* words or phrases drove a "fake" prediction, and where a system that is trivially fooled by paraphrasing or noise injection is a liability rather than a safeguard. This motivates treating fake news detection not just as a classification benchmark but as a system that must also be explainable, robust, and auditable for bias.

### 1.2 Problem formulation

We treat fake news detection as binary supervised text classification: given the title and body text of a news article, predict a label `y ∈ {real, fake}`. Formally, given a corpus of articles `{(t_i, x_i, y_i)}`, we learn `f: (t, x) → y` where `t` is the title and `x` is the article body. All models in this project consume the concatenation `title [SEP] body` (see [preprocessing.py](../src/fake_news_detection/data/preprocessing.py)) so that both classical bag-of-words baselines and the transformer see the same input representation.

### 1.3 Contributions

1. A reproducible pipeline that trains and fairly compares classical and transformer-based fake-news classifiers on identical data splits.
2. An explainability layer (SHAP token attributions and BERT self-attention visualization) attached directly to the trained transformer, rather than a post-hoc, disconnected analysis.
3. Quantitative robustness and subgroup-bias evaluation, using the same perturbation and grouping machinery across every model, enabling apples-to-apples comparison between the classical baselines and the transformer.
4. A compression study (dynamic quantization) quantifying the accuracy/latency/size trade-off relevant to deploying the transformer classifier.
5. An empirical observation, supported by the baseline results in Section 5, that this dataset (and by extension similar wire-service-sourced fake/real corpora) is largely separable by shallow lexical features, which has implications for how such benchmarks should be constructed and interpreted.

## 2. Literature Survey

**Classical machine learning approaches.** Early fake-news and deception-detection work relied on hand-crafted linguistic, stylistic, and lexical features (n-grams, part-of-speech ratios, readability scores) combined with classical classifiers such as Naive Bayes, Logistic Regression, and SVMs (Pérez-Rosas et al., 2018, "Automatic Detection of Fake News", COLING; Shu et al., 2017, "Fake News Detection on Social Media: A Data Mining Perspective", SIGKDD Explorations). These approaches remain strong baselines because fake and real news frequently differ in surface style (headline sensationalism, source-attribution conventions, punctuation use) in addition to semantic content, which is exactly the kind of signal TF-IDF + linear classifiers are well suited to capture. Shu et al.'s survey in particular frames fake news detection along social-context and content-based feature axes, motivating why source/style leakage is a persistent concern in this literature.

**Transformer-based text classification.** The introduction of contextual language models — ELMo (Peters et al., 2018), and subsequently BERT (Devlin et al., 2019, "BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding", NAACL) — shifted the field from static bag-of-words or word2vec/GloVe representations toward deep contextual encoders fine-tuned per task. BERT-family models (and later RoBERTa, DistilBERT, ALBERT) have since become the default strong baseline for fake-news and misinformation classification, typically fine-tuned with a linear classification head on top of the pooled `[CLS]` representation, as implemented in this project (`BertForSequenceClassification`, [transformer.py](../src/fake_news_detection/models/transformer.py)).

**Explainable AI for NLP.** Two dominant families of post-hoc explanation methods are used in this project. SHAP (Lundberg and Lee, 2017, "A Unified Approach to Interpreting Model Predictions", NeurIPS) assigns Shapley-value-based additive feature attributions to input tokens with respect to a model's output, and has a dedicated text-masking explainer (`shap.maskers.Text`) compatible with Hugging Face tokenizers, used here via [shap_explainer.py](../src/fake_news_detection/explainability/shap_explainer.py). Attention visualization instead inspects the transformer's own internal attention weights (Vaswani et al., 2017, "Attention Is All You Need", NeurIPS) — while attention weights are not a formal causal explanation of model behavior (a point raised critically by Jain and Wallace, 2019, "Attention is not Explanation", NAACL), they remain a widely used, cheap-to-compute qualitative diagnostic, which is how we use them here (aggregated `[CLS]`-token attention across heads/layers, [attention_viz.py](../src/fake_news_detection/explainability/attention_viz.py)).

**Robustness, bias, and compression in deployed NLP systems.** Neural text classifiers are known to be sensitive to small, semantically-irrelevant input perturbations; adversarial text-attack literature (e.g., Jin et al., 2020, "Is BERT Really Robust? A Strong Baseline for Natural Language Attack on Text Classification and Entailment", AAAI) demonstrates that word-substitution attacks can substantially degrade transformer classifiers despite high clean accuracy. This project uses lighter-weight, non-adversarially-optimized perturbations (random token deletion, token swap, character-level noise; [robustness.py](../src/fake_news_detection/evaluation/robustness.py)) as a proxy stress test rather than a worst-case adversarial attack, trading attack strength for speed and reproducibility. On the fairness side, subgroup evaluation (Blodgett et al., 2020, "Language (Technology) is Power: A Critical Survey of 'Bias' in NLP", ACL) motivates reporting performance broken out by subpopulation rather than a single aggregate number; here we use text length as a cheap, label-independent proxy grouping variable ([bias.py](../src/fake_news_detection/evaluation/bias.py)), since demographic or source metadata is not available in this corpus. Finally, model compression via post-training dynamic quantization (Jacob et al., 2018, "Quantization and Training of Neural Networks for Efficient Integer-Arithmetic-Only Inference", CVPR) is a standard, training-free technique for reducing transformer inference latency and memory footprint, implemented here with `torch.quantization.quantize_dynamic` over the model's linear layers ([compression.py](../src/fake_news_detection/evaluation/compression.py)).

## 3. Methodology

### 3.1 Data preprocessing

Raw articles are loaded from `data/raw/news.csv` (title, text, subject, date, label columns; see [preprocessing.py](../src/fake_news_detection/data/preprocessing.py)). The pipeline auto-resolves common column-name aliases (`text`/`content`/`article`/`body`, `title`/`headline`, `label`/`class`/`target`/…) so the same code can be pointed at differently-formatted fake-news CSVs. Preprocessing consists of: lowercasing, URL removal, whitespace normalization, and truncation to `max_text_length` (512) characters, applied to the concatenation `title [SEP] body`. Labels are mapped to a deterministic, sorted integer id (`label_id`) via `infer_label_map`. The cleaned corpus is split 70% train / 10% validation / 20% test using a stratified split on `label_id` with a fixed random seed (42), producing 31,428 / 4,490 / 8,980 examples respectively, with the original class balance (roughly 52% real / 48% fake) preserved in every split.

### 3.2 Baseline models

Three classical baselines are trained on TF-IDF features (unigrams + bigrams, 25,000 max features, `min_df=2`, `max_df=0.95`, sublinear TF scaling, English stop-word removal):

- **Logistic Regression** with balanced class weights, `max_iter=2000`.
- **Multinomial Naive Bayes** with additive smoothing `alpha=0.3`.
- **Linear SVM** (`LinearSVC`, balanced class weights) wrapped in `CalibratedClassifierCV` (3-fold, sigmoid calibration) to obtain probability estimates for ROC-AUC alongside the hard decision boundary.

Each baseline is a self-contained `sklearn.Pipeline` (vectorizer + classifier), persisted with `joblib` so that inference does not require retraining or reprocessing text externally.

### 3.3 Transformer model

The transformer classifier fine-tunes `bert-base-uncased` (Devlin et al., 2019) with a randomly-initialized linear classification head (`AutoModelForSequenceClassification`, `num_labels=2`), hidden/attention dropout `0.1`, sequence length 256 tokens (WordPiece), for up to 3 epochs with early stopping (patience 2, monitored on validation F1) and checkpointing of the best-F1 model. Optimization uses AdamW (`lr=2e-5`, weight decay `0.01`) with a linear learning-rate schedule and 10% warmup. Training was run on a local NVIDIA GeForce GTX 1650 Ti (4 GB VRAM); an empirical batch-size/precision sweep (Section 4.2) found that batch size 8 in FP32 was both the fastest *and* the only memory-safe configuration on this GPU, so that configuration was used for the reported run.

### 3.4 Explainability

For the fine-tuned transformer we generate two complementary explanations per example: (1) SHAP token attributions using `shap.maskers.Text` over the model's softmax output, giving a signed contribution per token toward the predicted class; and (2) an attention visualization that averages the `[CLS]` token's attention weight to every other token across all heads and layers, giving a cheap qualitative view of which tokens the model attended to most.

### 3.5 Robustness and bias

Robustness is measured by comparing clean-text F1 against F1 on the same test set after a perturbation is applied (random word deletion at p=0.1 is the default; swap and character-noise variants are also implemented). Bias is measured by bucketing the test set into four text-length quartiles and reporting per-bucket F1, summarized by the max-min F1 gap across buckets (`metric_gap`). Both analyses are run identically for every baseline and for the transformer, using the same `evaluate_robustness` / `BiasAnalyzer` utilities, so results are directly comparable across model families.

### 3.6 Compression

The fine-tuned transformer is compressed with post-training dynamic quantization (`torch.quantization.quantize_dynamic`, INT8 on `nn.Linear` layers), which requires no retraining. We report the resulting change in on-disk/in-memory parameter footprint and single-example CPU inference latency relative to the uncompressed model.

## 4. Experiments

### 4.1 Dataset description

The corpus (`data/raw/news.csv`) contains 44,898 labeled English-language news articles: 23,481 labeled fake (`label=0`) and 21,417 labeled real (`label=1`), with `title`, `text`, `subject`, and `date` fields (the `subject`/`date` fields are not used as model input, to avoid trivial source leakage). This is consistent in structure with the widely used ISOT Fake News dataset. After preprocessing and the stratified 70/10/20 split: train = 31,428, validation = 4,490, test = 8,980 examples.

### 4.2 Experimental setup and hyperparameters

All experiments use `random_state=42` throughout (split, model init, perturbation sampling) for reproducibility. Baseline hyperparameters are listed in Section 3.2. Transformer hyperparameters are listed in Section 3.3 and in [configs/default.yaml](../configs/default.yaml).

We benchmarked training throughput on the target GPU (NVIDIA GTX 1650 Ti, 4 GB VRAM) before committing to a full training run:

| Configuration | sec/step | Peak VRAM |
|---|---|---|
| bert-base-uncased, batch=16, FP32 | 3.50 | 4027 MB (VRAM-limited, spills to shared memory) |
| bert-base-uncased, batch=8, FP32 | 0.92 | 2669 MB |
| bert-base-uncased, batch=16, FP16 (autocast) | 11.65 | 3249 MB |
| distilbert-base-uncased, batch=16, FP32 | 1.00 | 2197 MB |

Batch size 16 at FP32 exceeds a safe working margin on a 4 GB card and is *slower* than batch size 8 in wall-clock terms, because the CUDA allocator falls back to slower shared/managed memory near the VRAM ceiling. FP16 mixed precision (via `torch.amp.autocast`) was also *slower* than FP32 on this Turing-generation GPU, likely because autocast/GradScaler overhead is not offset by full tensor-core utilization at this batch size and sequence length. We therefore trained with batch size 8, FP32, which was both the fastest and the only comfortably memory-safe configuration measured. We also found that tokenizing text lazily inside the PyTorch `Dataset.__getitem__` (the initial implementation) serialized single-threaded CPU tokenization with GPU compute and inflated step time roughly 3x; batching the tokenizer call once up front (`models/transformer.py`, `TextClassificationDataset`) recovered the benchmarked throughput.

### 4.3 Metrics

All models are evaluated on the held-out test set using accuracy, precision, recall, F1 (binary average), and ROC-AUC (from predicted probability / decision-function scores where available).

## 5. Results

### 5.1 Baseline results (test set, n = 8,980)

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---|---|---|---|---|
| Logistic Regression | 0.9955 | 0.9944 | 0.9963 | 0.9953 | 0.9999 |
| Multinomial Naive Bayes | 0.9753 | 0.9752 | 0.9729 | 0.9741 | 0.9973 |
| Linear SVM (calibrated) | 0.9990 | 0.9988 | 0.9991 | 0.9989 | 1.0000 |

Confusion matrices: `reports/figures/logistic_regression_confusion_matrix.png`, `reports/figures/naive_bayes_confusion_matrix.png`, `reports/figures/svm_confusion_matrix.png`.

### 5.2 Transformer results (test set, n = 8,980)

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---|---|---|---|---|
| BERT (fine-tuned, 3 epochs) | 0.9999 | 1.0000 | 0.9998 | 0.9999 | 0.99999 |

Per-epoch validation trajectory: epoch 1 `val_f1=0.9995`, epoch 2 `val_f1=0.9998`, epoch 3 `val_f1=0.9998` (best checkpoint retained; early stopping did not trigger since validation F1 never regressed). Confusion matrix: `reports/figures/transformer_confusion_matrix.png`. BERT modestly outperforms even the strongest baseline (calibrated SVM, F1 = 0.9989), consistent with a model that can additionally exploit contextual/semantic signal on top of the lexical shortcuts already available to the TF-IDF baselines.

### 5.3 Robustness (random deletion, p = 0.1)

Baseline robustness is measured on the full 8,980-example test set; the transformer's robustness/bias/compression analyses use a fixed random 1,500-example stratified subsample of the same test set (identical seed) to keep the SHAP/attention/perturbation sweep tractable — this does not change the conclusions materially given the near-ceiling, low-variance clean accuracy observed on both the full set and the subsample.

| Model | Clean F1 | Adversarial F1 | Degradation |
|---|---|---|---|
| Logistic Regression | 0.9953 | 0.9901 | 0.0053 |
| Multinomial Naive Bayes | 0.9741 | 0.9714 | 0.0027 |
| Linear SVM (calibrated) | 0.9989 | 0.9896 | 0.0093 |
| BERT (fine-tuned, n=1,500 subsample) | 1.0000 | 0.9904 | 0.0096 |

### 5.4 Bias (text-length quartile F1 gap)

| Model | Max–min F1 gap across length quartiles |
|---|---|
| Logistic Regression | 0.0060 |
| Multinomial Naive Bayes | 0.0190 |
| Linear SVM (calibrated) | 0.0020 |
| BERT (fine-tuned, n=1,500 subsample) | 0.0000 (F1 = 1.000 in every quartile) |

### 5.5 Compression (BERT, dynamic INT8 quantization)

| Metric | Original (FP32) | Quantized (INT8, CPU) |
|---|---|---|
| Model size | 417.7 MB | 91.1 MB (4.58x smaller) |
| Single-example CPU latency | 329.9 ms | 389.9 ms |

Dynamic quantization reduced the model's on-disk/in-memory footprint by 4.58x, but did **not** reduce single-example CPU inference latency on the test machine — quantized inference was ~18% *slower*. Both latencies were measured with the model on CPU (a like-for-like comparison, since PyTorch's `quantize_dynamic` only targets CPU inference) at batch size 1.

## 6. Discussion

**Near-ceiling baseline performance and what it implies.** All three classical baselines exceed 97% F1, with the calibrated linear SVM reaching 0.999, and the fine-tuned BERT model reaches 0.9999 — effectively a tie with the SVM at the precision this test set can resolve (8,980 examples; a single misclassification moves F1 by ~0.0001). Such near-perfect scores from bag-of-words linear models are a known pattern in wire-service-sourced fake/real news corpora of this type (see the Shu et al. 2017 survey's discussion of source-level confounds), and typically indicate that the classifier is partly exploiting *stylistic and formatting* differences between the fake and real sources (e.g., Reuters-style datelines and attribution phrasing in the real-news portion of this corpus) rather than solely reasoning about the truthfulness of claims. This does not make the baselines' or the transformer's numbers wrong, but it does mean they should be read as an upper bound on *this dataset's* separability rather than as a generalizable estimate of real-world fake-news detection accuracy. We view the transformer's role here less as "beating" already near-perfect baselines and more as providing (a) a model architecture that supports token-level explanation via attention and SHAP, and (b) a basis for the robustness/bias/compression analysis that mirrors how such a model would actually be scrutinized before deployment.

**Robustness.** Degradation under lightweight random-deletion perturbation is small but consistently non-zero across all models (0.3–1.0 F1 points), showing that even near-ceiling classifiers are not perfectly invariant to superficial noise. BERT's degradation (0.96 points, from a clean F1 of 1.000 on its subsample) is comparable in magnitude to the linear SVM's (0.93 points) and larger than Logistic Regression's or Naive Bayes's — i.e., the transformer is not obviously more robust than the linear baselines under this lightweight, non-adversarial perturbation, despite its richer contextual representation. This is consistent with the broader finding in the adversarial-NLP literature (Jin et al., 2020) that transformer classifiers are not inherently robust merely by virtue of using contextual embeddings.

**Bias.** The text-length-quartile F1 gap is small for Logistic Regression and the SVM (≤0.006) but larger for Naive Bayes (0.019), consistent with Naive Bayes's independence assumption being more sensitive to document length via feature-count effects. BERT shows zero measured gap on its 1,500-example subsample (F1 = 1.000 in all four length quartiles) — the model's near-perfect accuracy leaves no room for a length-correlated gap to manifest on this corpus, so this result should be read as "no bias detected at this operating point" rather than "provably bias-free"; a harder dataset with a lower ceiling would be a more sensitive test.

**Deployment trade-offs.** INT8 dynamic quantization is often assumed to be a "free" latency win alongside its memory-footprint reduction, but our measurement shows that is not guaranteed: on this test machine's CPU, the quantized model was slower, not faster, at batch size 1. This is plausible when the CPU lacks INT8-accelerated instructions (e.g., AVX-512 VNNI) or when the per-layer quantize/dequantize overhead is not amortized at very small batch sizes — a caution against assuming quantization benefits transfer across hardware without measuring them, and a concrete illustration of why "Model compression" as an evaluation axis needs to be measured, not assumed.

**Limitations.** (1) The corpus is a single, English-language, wire-service-style dataset; results should not be assumed to transfer to social-media-style short-form fake news, other languages, or other topic domains. (2) The robustness perturbations used here (random deletion/swap/character noise) are not adversarially optimized against the specific model, and likely understate worst-case fragility relative to a targeted attack (e.g., TextFooler-style word substitution). (3) The bias analysis uses text length as a proxy grouping variable in the absence of demographic or source metadata; it is a useful, cheap diagnostic but not a substitute for a fairness audit against protected attributes, and its near-zero gap for BERT is partly a ceiling effect rather than proof of fairness. (4) The transformer's robustness/bias/compression numbers are computed on a 1,500-example subsample rather than the full test set, for tractability.

## 7. Conclusion and Future Work

This project delivers a complete, reproducible pipeline for fake-news detection that goes beyond a single accuracy number: it trains and fairly compares classical and transformer models on identical splits, and subjects every model to the same explainability, robustness, and bias evaluation. The headline finding is that this dataset is highly separable by shallow lexical/stylistic features alone (SVM F1 = 0.999, essentially matched by fine-tuned BERT at F1 = 0.9999), which reframes the transformer's contribution toward explainability and deployment characteristics rather than raw accuracy gains — a contribution reinforced by two secondary findings: BERT is not meaningfully more robust to lightweight perturbation than the linear SVM baseline, and INT8 dynamic quantization traded a 4.6x size reduction for a measured latency *regression* on this hardware rather than the commonly assumed speedup. Future work: (1) evaluate on a harder, more topically-balanced or adversarially-curated fake-news benchmark (e.g., LIAR, Pérez-Rosas et al.'s fake-news dataset) where source-level stylistic shortcuts are less available, to get a robustness/bias comparison that isn't ceiling-limited; (2) replace the lightweight perturbations with an optimized adversarial text attack (e.g., TextFooler) for a tighter robustness lower bound; (3) extend the bias analysis to topic/subject-based subgroups now that `subject` is present in the raw data but unused as a fairness axis; (4) explore parameter-efficient fine-tuning (LoRA) as a lighter-weight alternative to full fine-tuning on constrained hardware such as the 4 GB GPU used here; (5) benchmark quantization on a CPU with AVX-512 VNNI support, or static (rather than dynamic) quantization, to check whether the latency regression observed here is specific to this hardware/technique combination.

## References

- Devlin, J., Chang, M.-W., Lee, K., & Toutanova, K. (2019). BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding. *NAACL-HLT*.
- Shu, K., Sliva, A., Wang, S., Tang, J., & Liu, H. (2017). Fake News Detection on Social Media: A Data Mining Perspective. *ACM SIGKDD Explorations Newsletter*, 19(1).
- Pérez-Rosas, V., Kleinberg, B., Lefevre, A., & Mihalcea, R. (2018). Automatic Detection of Fake News. *COLING*.
- Peters, M. E., Neumann, M., Iyyer, M., Gardner, M., Clark, C., Lee, K., & Zettlemoyer, L. (2018). Deep Contextualized Word Representations (ELMo). *NAACL-HLT*.
- Vaswani, A., Shazeer, N., Parmar, N., Uszkoreit, J., Jones, L., Gomez, A. N., Kaiser, Ł., & Polosukhin, I. (2017). Attention Is All You Need. *NeurIPS*.
- Lundberg, S. M., & Lee, S.-I. (2017). A Unified Approach to Interpreting Model Predictions (SHAP). *NeurIPS*.
- Jain, S., & Wallace, B. C. (2019). Attention is not Explanation. *NAACL-HLT*.
- Jin, D., Jin, Z., Zhou, J. T., & Szolovits, P. (2020). Is BERT Really Robust? A Strong Baseline for Natural Language Attack on Text Classification and Entailment. *AAAI*.
- Blodgett, S. L., Barocas, S., Daumé III, H., & Wallach, H. (2020). Language (Technology) is Power: A Critical Survey of "Bias" in NLP. *ACL*.
- Jacob, B., Kligys, S., Chen, B., Zhu, M., Tang, M., Howard, A., Adam, H., & Kalenichenko, D. (2018). Quantization and Training of Neural Networks for Efficient Integer-Arithmetic-Only Inference. *CVPR*.
