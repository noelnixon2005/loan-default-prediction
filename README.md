# Loan Default Prediction | Independent ML Demonstration

An educational credit-risk classification experiment using entirely synthetic data. This independent portfolio demo was prepared with AI assistance to explore model comparison, class imbalance and decision-threshold selection. It is not the original university assessment or competition submission.

![Python](https://img.shields.io/badge/Python-3.11+-3776AB?style=flat-square) ![scikit-learn](https://img.shields.io/badge/scikit--learn-ML-F7931E?style=flat-square) ![Data](https://img.shields.io/badge/Data-Synthetic-475569?style=flat-square)

## At a glance

![Threshold comparison on held-out synthetic observations](docs/threshold-comparison.svg)

The chart visualises the committed [metrics](results/metrics.json), not a fresh training run. Threshold selection improves recall while reducing precision; it does not improve probability ranking.

## Workflow

```mermaid
flowchart LR
    A["Synthetic data"] --> B["Stratified split"]
    B --> C["Train classifiers"]
    C --> D["Validation: select model and threshold"]
    B --> E["Untouched test set"]
    D --> F["Final evaluation"]
    E --> F
```


1. Generate 12,000 fictional observations with a reproducible random seed.
2. Stratify into training (60%), validation (20%) and held-out test (20%) sets.
3. Compare logistic regression and histogram gradient boosting on validation ROC-AUC.
4. Select an F1-maximising threshold on the validation set only.
5. Evaluate the selected model on the untouched test set, comparing tuned and default thresholds.

## Reproduced results

Default seed: 42. The selected model was logistic regression. The synthetic default rate was 22.78%.

| Held-out test metric | Threshold 0.21 | Threshold 0.50 |
| --- | ---: | ---: |
| ROC-AUC | 0.6895 | 0.6895 |
| Average precision | 0.4081 | 0.4081 |
| Balanced accuracy | 0.6339 | 0.5304 |
| Precision | 0.3306 | 0.5169 |
| Recall | 0.6654 | 0.0841 |
| F1 | 0.4417 | 0.1447 |

A lower threshold improves recall at the expense of precision in this simulation; changing a classification threshold does not alter probability-based ROC-AUC.

## Repository guide

| File | Purpose |
| --- | --- |
| `train.py` | Data generation, training, selection and evaluation |
| `results/metrics.json` | Recorded experiment results |
| `docs/threshold-comparison.svg` | Visual summary of recorded results |
| `tests/test_train.py` | Reproducibility and metric tests |
| `requirements.txt` | Dependency versions |

## Run locally

Use Python 3.11 or newer with compatible dependencies. From the repository directory:

```bash
python -m venv .venv
# Windows PowerShell: .venv\Scripts\Activate.ps1
# macOS/Linux: source .venv/bin/activate
python -m pip install -r requirements.txt
python train.py
python -m unittest discover -s tests -v
```

`results/metrics.json` records the validation and holdout metrics. The training script generates ROC and precision-recall PNG plots and regenerates metrics; no input data download is required.

## Data and limitations

The data-generating process is intentionally artificial. Performance is not comparable with any real credit dataset or Kaggle competition. This project is an educational demonstration only, not a validated lending or creditworthiness decision system. Real-world deployment would require lawful data access, independent validation, calibration, fairness assessment, appropriate governance and human oversight.

The original university submission, reports, datasets, student identifiers and competition predictions are excluded. No claim is made that this independent demo achieved a Kaggle ranking.
