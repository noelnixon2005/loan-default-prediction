"""Independent, synthetic-data credit-risk classification demonstration.
Not a reproduction of the original university assessment.
"""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (average_precision_score, balanced_accuracy_score,
                             f1_score, precision_score, recall_score, roc_auc_score,
                             RocCurveDisplay, PrecisionRecallDisplay)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def synthetic_data(n=12000, seed=42):
    """Generate fictional observations; no source borrower records are used."""
    rng = np.random.default_rng(seed)
    utilization = rng.beta(2, 3, n)
    debt_burden = rng.beta(2, 5, n)
    payment_gaps = rng.poisson(0.5, n)
    cash_reserve = rng.lognormal(0.8, 0.9, n)
    income_volatility = rng.beta(2, 4, n)
    logit = (-3.1 + 2.5 * utilization + 2.0 * debt_burden + 0.5 * payment_gaps
             - 0.4 * np.log1p(cash_reserve) + 1.3 * income_volatility
             + 1.4 * (utilization > 0.75) * (debt_burden > 0.5))
    probability = 1 / (1 + np.exp(-logit))
    x = pd.DataFrame(dict(utilization=utilization, debt_burden=debt_burden,
                          payment_gaps=payment_gaps, cash_reserve=cash_reserve,
                          income_volatility=income_volatility))
    return x, rng.binomial(1, probability)


def choose_threshold(y, scores):
    candidates = np.linspace(0.05, 0.95, 91)
    return float(max(candidates, key=lambda t: f1_score(y, scores >= t, zero_division=0)))


def evaluate(y, scores, threshold):
    predicted = scores >= threshold
    return dict(roc_auc=float(roc_auc_score(y, scores)),
                average_precision=float(average_precision_score(y, scores)),
                balanced_accuracy=float(balanced_accuracy_score(y, predicted)),
                precision=float(precision_score(y, predicted, zero_division=0)),
                recall=float(recall_score(y, predicted, zero_division=0)),
                f1=float(f1_score(y, predicted, zero_division=0)), threshold=threshold)


def run(output, seed=42, n=12000):
    x, y = synthetic_data(n, seed)
    x_dev, x_test, y_dev, y_test = train_test_split(x, y, test_size=.2, stratify=y, random_state=seed)
    x_train, x_val, y_train, y_val = train_test_split(x_dev, y_dev, test_size=.25, stratify=y_dev, random_state=seed)
    models = {'Logistic regression': make_pipeline(StandardScaler(), LogisticRegression(max_iter=500)),
              'Histogram gradient boosting': HistGradientBoostingClassifier(max_iter=120, max_leaf_nodes=15, random_state=seed)}
    validation = {}
    for name, model in models.items():
        model.fit(x_train, y_train)
        scores = model.predict_proba(x_val)[:, 1]
        validation[name] = evaluate(y_val, scores, choose_threshold(y_val, scores))
    selected = max(validation, key=lambda name: validation[name]['roc_auc'])
    model = models[selected]
    threshold = validation[selected]['threshold']
    test_scores = model.predict_proba(x_test)[:, 1]
    results = dict(dataset='synthetic', seed=seed, total_rows=n, default_fraction=float(y.mean()),
                   split_sizes=dict(train=len(y_train), validation=len(y_val), test=len(y_test)),
                   validation=validation, selected_model=selected,
                   test=evaluate(y_test, test_scores, threshold),
                   test_at_default_threshold=evaluate(y_test, test_scores, .5))
    output.mkdir(parents=True, exist_ok=True)
    (output / 'metrics.json').write_text(json.dumps(results, indent=2)+'\n')
    for kind, display in [('roc', RocCurveDisplay), ('precision_recall', PrecisionRecallDisplay)]:
        fig, ax = plt.subplots(figsize=(6.4, 4.4))
        display.from_predictions(y_test, test_scores, name=selected, ax=ax)
        ax.set_title('Synthetic-data holdout: ' + kind.replace('_', ' ').upper())
        fig.tight_layout(); fig.savefig(output / (kind+'.png'), dpi=160); plt.close(fig)
    print(json.dumps(results, indent=2))
    return results


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=Path('results'))
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--rows', type=int, default=12000)
    args = parser.parse_args()
    if args.rows < 1000:
        parser.error('--rows must be at least 1000')
    run(args.output, args.seed, args.rows)
