<div align="center">

# 💳 Credit Card Fraud Detection
### Feature Selection via Metaheuristic Optimization — PSO vs GWO vs GSA

*Three swarm/nature-inspired optimizers, implemented entirely from scratch (no optimization libraries), competing to find the smallest, most informative feature subset for fraud detection.*

[![Python](https://img.shields.io/badge/Python-3.10+-3776AB?logo=python&logoColor=white)](#)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-RandomForest-F7931E?logo=scikitlearn&logoColor=white)](#)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

[Overview](#-overview) • [Method](#-method) • [Results](#-results) • [Quick Start](#-quick-start) • [Project Structure](#-project-structure) • [Report](docs/Project_Report.pdf)

</div>

---

## 🔭 Overview

Fraud detection datasets are extremely imbalanced (here, fraud is **0.17%** of transactions) and high-dimensional. This project asks a simple question: **do we really need all 30 features to detect fraud well — or can a smarter subset do better?**

Three metaheuristic optimization algorithms were implemented **from scratch** (no `pyswarms`, no `mealpy`, no optimization libraries) and benchmarked against each other and against a full-feature baseline:

- **PSO** — Particle Swarm Optimization (Kennedy & Eberhart, 1995)
- **GWO** — Grey Wolf Optimizer (Mirjalili et al., 2014)
- **GSA** — Gravitational Search Algorithm (Rashedi et al., 2009)

> 📄 Full methodology, equations, and analysis: **[Project Report (PDF)](docs/Project_Report.pdf)**

---

## 🧪 Method

**Dataset:** [Kaggle Credit Card Fraud Detection](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud) (ULB Machine Learning Group) — 284,807 transactions, 30 features (`V1`–`V28` PCA components + `Amount` + `Time`), 492 fraud cases (0.17%).

**Pipeline:**
1. Standardize `Amount` and `Time` (the `V1`–`V28` columns are already PCA-transformed).
2. Stratified 80/20 train/test split to preserve the fraud ratio.
3. Oversample the minority (fraud) class in the training set only, to prevent the classifier from trivially predicting "legitimate" every time.
4. Each optimizer searches a continuous 30-dimensional space (one weight per feature, thresholded at 0.5) to minimize a fitness function:

   ```
   Fitness = 0.99 × (1 − F1-Score) + 0.01 × (selected_features / total_features)
   ```
   i.e. classification quality dominates, with a small penalty for using more features.
5. Fitness is evaluated by training a `RandomForestClassifier` on the candidate feature subset and scoring F1 on the held-out test set.
6. The winning optimizer's feature subset is used to train a final, larger `RandomForestClassifier` (`n_estimators=200`) and compared against the full-feature baseline.

All three optimizers use the same population size (10), 20 iterations, and random seed (42) for a fair comparison.

---

## 📊 Results

| Algorithm | Fitness | F1-Score | Features Selected | Reduction |
|---|---|---|---|---|
| Baseline (all features) | — | 85.39% | 30 / 30 | 0% |
| PSO | 0.11100 | 88.91% | — | — |
| GSA | 0.10900 | 89.12% | — | — |
| **GWO (winner)** | **0.09340** | **90.70%** | **9 / 30** | **70%** |

**Final model (GWO's 9 selected features, `n_estimators=200`) vs. baseline (30 features):**

| Metric | Baseline | GWO-optimized | Change |
|---|---|---|---|
| Accuracy | 99.95% | 99.97% | +0.02% |
| F1-Score | 85.39% | 89.73% | **+4.34%** |
| Precision | 95.00% | 95.40% | +0.40% |
| Recall | 77.55% | 84.69% | **+7.14%** |
| AUC-ROC | 95.76% | 94.69% | −1.07% |

GWO's 9 selected features: `V4, V7, V15, V17, V18, V21, V23, V25, V29`

<p align="center">
  <img src="assets/convergence_and_f1.jpg" width="90%" alt="Convergence curves and F1-score comparison">
</p>

<p align="center">
  <img src="assets/confusion_matrices.jpg" width="90%" alt="Confusion matrices — baseline vs GWO">
</p>

GWO caught **7 more fraud cases** (83 vs. 76) than the baseline, using **70% fewer features**, with the same number of false positives (4).

**Why GWO won here:** it balances exploration and exploitation using three leaders (alpha, beta, delta) instead of one, giving it enough diversity to escape local optima without GSA's slower convergence. See the [report](docs/Project_Report.pdf) for the full algorithm-by-algorithm breakdown (equations, parameters, and trade-offs for all three).

---

## 🚀 Quick Start

```bash
git clone https://github.com/<your-username>/credit-card-fraud-detection.git
cd credit-card-fraud-detection

python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate

pip install -r requirements.txt

# Requires a Kaggle account — kagglehub will prompt for auth on first run
jupyter notebook notebooks/CreditCard_Fraud_GSA_GWO_PSO.ipynb
```

The notebook downloads the dataset automatically via `kagglehub` on first run (no manual download needed), then runs the full pipeline end-to-end: preprocessing → baseline → PSO/GWO/GSA → final model → plots.

> ⚠️ Optimization runs ~30 RandomForest fits per optimizer per iteration (10 agents × 20 iterations × 3 optimizers), so a full run takes a few minutes on a typical machine.

---

## 📁 Project Structure

```
credit-card-fraud-detection/
├── notebooks/
│   └── CreditCard_Fraud_GSA_GWO_PSO.ipynb   # Full pipeline: data → PSO/GWO/GSA → results
├── docs/
│   └── Project_Report.pdf                    # Full write-up: theory, equations, results, analysis
├── assets/                                    # Result charts used in this README
├── requirements.txt
└── LICENSE
```

---

## 🛠️ Tech Stack

`Python` · `NumPy` · `pandas` · `scikit-learn` (RandomForest) · `Matplotlib` · `kagglehub`

All three optimization algorithms (PSO, GWO, GSA) are implemented from scratch in the notebook — no external optimization library was used.

---

## 👤 Author

**Antwan Gamil Fouad**
Under the supervision of A.Prof. Ahmed Magdy and Eng. Mariam Abdelrahman.

## 📄 License

Released under the [MIT License](LICENSE).
