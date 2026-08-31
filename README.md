<h1 align="center">Credit Card Fraud Detection</h1>

<p align="center">
  <b>Machine learning on severely imbalanced financial transaction data,
  plus an LLM layer that explains each decision in plain language.</b>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Python-3776AB?style=flat-square&logo=python&logoColor=white">
  <img src="https://img.shields.io/badge/scikit--learn-F7931E?style=flat-square&logo=scikitlearn&logoColor=white">
  <img src="https://img.shields.io/badge/XGBoost-337AB7?style=flat-square">
  <img src="https://img.shields.io/badge/Jupyter-F37626?style=flat-square&logo=jupyter&logoColor=white">
  <img src="https://img.shields.io/badge/Groq-F55036?style=flat-square">
</p>

---

## The problem

Credit card fraud is rare — and that is exactly what makes it hard. In the dataset used here,
fraudulent transactions make up roughly **0.17%** of all records. A model that predicts
"legitimate" for every single transaction scores over 99% accuracy while catching zero fraud,
which is why accuracy is the wrong metric for this problem entirely.

The work in this repository is built around that constraint: handling class imbalance properly,
choosing evaluation metrics that reflect real cost, and treating a missed fraud as far more
expensive than a false alarm.

---

## Approach

### Phase 1 — Data Exploration
`01_data_exploration.ipynb`

- Distribution analysis across all 30 features
- Quantifying the class imbalance and its implications for model selection
- Correlation analysis between PCA-transformed features and the fraud label
- Examining `Time` and `Amount`, the only two non-anonymised features, for exploitable signal
- Outlier detection and its overlap with the fraud class

### Phase 2 — Supervised Learning
`02_supervised_learning.ipynb`

Three classifiers compared under identical conditions:

| Model | Why it was included |
|---|---|
| **Logistic Regression** | Interpretable baseline — establishes the floor any complex model must beat |
| **Random Forest** | Ensemble method robust to the outliers common in transaction data |
| **XGBoost** | Gradient boosting, typically the strongest performer on tabular imbalanced problems |

**Handling the imbalance**
- **SMOTE** (Synthetic Minority Over-sampling) applied to the training split only — never to the
  test split, which would leak synthetic samples into evaluation and inflate every score
- `StandardScaler` normalisation on `Time` and `Amount`
- Stratified train/test splitting so both sets preserve the original fraud ratio

**Evaluation**

Accuracy is deliberately not the headline metric. The notebook reports:
- **Precision, Recall, and F1** on the fraud class specifically
- **ROC-AUC** and ROC curve comparison across all three models
- **Confusion matrices** — because the difference between a false positive (an inconvenienced
  customer) and a false negative (undetected fraud) matters, and a single score hides it

Full evaluation output is in `Supervised_Learning/evaluation_results/` and the plots in
`Supervised_Learning/plots/`.

### Phase 3 — Generative AI
`03_generative_ai.ipynb`

A classifier that outputs `0` or `1` is not enough for a fraud analyst who has to act on the
result. This phase adds an LLM layer that turns a flagged transaction into a readable explanation.

- **Groq API** used for fast LLM inference
- Four prompt templates (`Generative_AI/prompts/`) tested against each other for explanation
  quality, with the reasoning behind each design documented in
  `Generative_AI/docs/prompt_design_rationale.md`
- **`textstat`** readability scoring used to evaluate outputs quantitatively rather than by
  impression alone
- Side-by-side comparison of template outputs in
  `Generative_AI/example_outputs/generative_ai_output_comparison.csv`

---

## Dataset

The **Credit Card Fraud Detection** dataset from Kaggle — real transactions made by European
cardholders in September 2013.

| | |
|---|---|
| Records | 284,807 transactions |
| Fraud cases | 492 (**0.172%**) |
| Features | 30 — `Time`, `Amount`, and `V1`–`V28` (PCA-transformed for confidentiality) |
| Target | `Class` — 1 for fraud, 0 for legitimate |

📥 **Download:** [kaggle.com/datasets/mlg-ulb/creditcardfraud](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud)

The CSV is 144 MB and is not committed here. Download it and place `creditcard.csv` in the
repository root before running the notebooks. Details of the preprocessing applied to it are in
`Dataset/`.

---

## Repository Structure

```
├── 01_data_exploration.ipynb        Distribution, correlation, and imbalance analysis
├── 02_supervised_learning.ipynb     Model training, SMOTE, and evaluation
├── 03_generative_ai.ipynb           LLM explanation layer
│
├── Dataset/
│   ├── dataset_info.txt             Source and schema description
│   ├── raw_kaggle_data.txt          Notes on the raw dataset
│   └── preprocessed_data.txt        Preprocessing steps applied
│
├── Supervised_Learning/
│   ├── evaluation_results/          Metrics and confusion matrices
│   └── plots/                       ROC curves and comparison charts
│
└── Generative_AI/
    ├── api_config_template.py       API configuration template
    ├── prompts/                     The four prompt templates compared
    ├── docs/                        Architecture diagram and design rationale
    └── example_outputs/             Generated explanations and comparison
```

---

## Running the notebooks

```bash
# Install dependencies
pip install pandas numpy scikit-learn xgboost imbalanced-learn \
            matplotlib seaborn groq textstat jupyter

# Download creditcard.csv from Kaggle into the repository root, then:
jupyter notebook
```

For the generative AI notebook, copy `Generative_AI/api_config_template.py`, add your own Groq
API key, and keep the resulting file out of version control.
