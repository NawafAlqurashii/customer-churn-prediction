<h1 align="center">📉 Customer Churn Prediction — Retention Analytics</h1>
<p align="center"><b>End-to-end churn analysis of 7,043 customers: who leaves, why, and where a retention budget should go first — framed for Banking & Payments.</b></p>

<p align="center">
  <img alt="Python" src="https://img.shields.io/badge/Python-3.9%2B-1A5632">
  <img alt="scikit-learn" src="https://img.shields.io/badge/scikit--learn-modeling-C9A227">
  <img alt="pandas" src="https://img.shields.io/badge/pandas-analysis-1A5632">
  <img alt="Notebook" src="https://img.shields.io/badge/Jupyter-notebook-B5651D">
</p>

<p align="center"><img src="figures/01_eda_dashboard.png" alt="Churn EDA dashboard" width="85%"></p>

---

## 📑 Table of Contents

1. [Overview](#-1-overview)
2. [Key Insights](#-2-key-insights)
3. [Business framing](#-3-business-framing)
4. [The story in five findings (EDA)](#-4-the-story-in-five-findings-eda)
5. [Dataset](#-5-dataset)
6. [Modeling approach](#-6-modeling-approach)
7. [Segmentation → Action](#-7-segmentation--action)
8. [Project Structure](#-8-project-structure)
9. [How to Run](#-9-how-to-run)
10. [Tech Stack](#-10-tech-stack)
11. [Author](#-11-author)

---

## 🔎 1. Overview

This project takes a real, messy customer dataset and turns it into a clean analysis with charts and insights — then answers the question every retention team actually has: *who is about to leave, why, and where should we spend first?*

```
Raw .csv  ──►  clean (fix billing blanks)  ──►  explore + visualize  ──►  feature engineering  ──►  predictive models  ──►  risk × value segmentation
```

Everything lives in one notebook: [`Customer_Churn_Prediction.ipynb`](Customer_Churn_Prediction.ipynb).

## 💡 2. Key Insights

1. **Contract type is the #1 driver.** Month-to-month customers churn at **43%** vs just **3%** on a two-year term.
2. **Autopay is a retention lever, not just a label** — manual electronic-check payers churn at **45%** vs **~15%** on automatic payment.
3. **The onboarding cliff is real** — **53%** of customers churn in their first 6 months.
4. **Pricier ≠ stickier** — churners pay **more** per month ($74 vs $61) but leave earlier.
5. **Add-ons make customers sticky** — missing support/security pushes churn to **42%**.
6. **Best model = ROC-AUC 0.85**, catching **~72% of churners**, surfacing **~$212K/month** of revenue at risk concentrated in a 1,992-customer **Critical** segment.

## 🏦 3. Business framing

Retaining a customer is far cheaper than acquiring one, so every bank, card issuer and payments provider runs a churn / attrition program. This project answers the three questions a retention team actually has:

1. **Who** is likely to leave soon? → a model scoring every customer.
2. **Why** do they leave? → interpretable drivers from the model + EDA.
3. **Where** should a limited budget go first? → a risk × value segmentation.

**Why a telecom dataset for a banking portfolio?** The public IBM Telco dataset maps almost 1:1 onto a payments/cards relationship, so the whole analysis is written in banking language:

| Telco field | Banking / payments analogue |
|-------------|------------------------------|
| `Contract` (month-to-month / 1yr / 2yr) | commitment term (revolving vs fixed) |
| `PaymentMethod` (automatic vs manual) | **autopay / direct debit** vs manual payment |
| `MonthlyCharges` | monthly card / account spend |
| `TotalCharges` | captured lifetime value to date |
| `tenure` | account age |
| add-on services | cross-sold products (relationship stickiness) |

> A popular *synthetic* churn dataset (~440k rows) exists, but its signal is artificially clean — models hit ~99% accuracy, a red flag to any reviewer. The Telco set has a realistic **26.5% churn rate** and genuine class imbalance, making it a far stronger demonstration of real skill.

## 📈 4. The story in five findings (EDA)

| Driver | Signal | Banking read |
|--------|--------|--------------|
| **Contract type** | month-to-month **43%** vs 2-year **3%** | no commitment ⇒ customer re-decides every month |
| **Payment method** | electronic check **45%** vs autopay **~15%** | enrolling customers in **autopay** is itself a retention action |
| **Account age** | first 6 months **53%** | the onboarding cliff — intervene early |
| **Spend vs value** | churners pay **more** ($74 vs $61) but leave early | premium price without service breeds churn |
| **Product stickiness** | no support/security add-ons **42%** | cross-sold products make customers harder to lose |

**Bottom line:** the three highest-leverage retention levers are **autopay enrolment**, **longer contract commitment**, and a strong **first-90-days onboarding**.

## 📊 5. Dataset

| Property | Value |
|----------|-------|
| Customers | 7,043 |
| Columns | 21 (+5 engineered) |
| Churn rate | 26.5% (realistic, imbalanced) |
| Avg monthly charge | $64.76 |
| Avg tenure | 32 months |
| Format | CSV (IBM Telco Customer Churn) |

The numeric fields arrive messy — `TotalCharges` is stored as text with 11 blank values for never-billed new customers. These are cleaned in the notebook: **kept and filled with 0, not dropped**, because the newest customers are exactly the highest-risk group we most want to keep.

## 🤖 6. Modeling approach

- **Feature engineering** — 5 banking-framed features: `AutoPay`, `NumAddOns` (stickiness), `IsNewCustomer` (onboarding cliff), `AvgLifetimeValue`, `SpendPerTenure`.
- **Leakage-safe pipeline** — split first, then scale/encode inside a `ColumnTransformer` + `Pipeline` so transformers learn only from training data.
- **Metrics** — evaluated on **ROC-AUC + recall**, never accuracy (with 26.5% churn, a "predict nobody leaves" model already scores 73.5%). Classes balanced via `class_weight`.
- **Threshold tuning** — the naive 0.5 cut-off misses many churners; the threshold is tuned to a business objective (recall-leaning, because a missed churner costs more than a false alarm).

### Results

| Model | ROC-AUC | Recall @0.5 | Precision @0.5 |
|-------|---------|-------------|----------------|
| **Logistic Regression** *(chosen)* | **0.847** | 0.79 | 0.51 |
| Random Forest | 0.844 | 0.76 | 0.54 |
| Gradient Boosting | 0.835 | 0.49 | 0.64 |

**Logistic Regression is the recommended model** — its AUC matches the ensembles, but every coefficient is an explainable odds-ratio, which matters in a regulated banking environment. At the tuned threshold it catches **~72% of churners**.

<p align="center"><img src="figures/02_model_evaluation.png" alt="ROC, threshold tuning, confusion matrix" width="90%"></p>

## 🎯 7. Segmentation → Action

Every customer is scored on **churn risk × monthly value** and placed in one of four segments. Total **≈ $212K/month of revenue at risk**, concentrated in the small **Critical** cohort.

| Segment | Customers | Monthly rev. at risk | Play |
|---------|-----------|----------------------|------|
| **Critical** (high risk × high value) | 1,992 | ~$133K | proactive human save + autopay/contract upgrade |
| **Act** (high risk × low value) | 855 | ~$29K | cheap automated nudges |
| **Nurture** (low risk × high value) | 1,532 | ~$31K | protect & cross-sell |
| **Stable** (low risk × low value) | 2,664 | ~$17K | leave alone |

<p align="center"><img src="figures/04_segmentation.png" alt="Risk x value segmentation" width="90%"></p>

## 📁 8. Project Structure

```
customer-churn-prediction/
├── data/
│   ├── telco_clean.csv                  # cleaned dataset
│   ├── scored_customers.csv             # every customer + churn risk + segment
│   ├── logreg_model.pkl                 # saved model (full pipeline)
│   └── model_scores.json                # metrics for all three models
├── figures/                             # generated by the notebook
│   ├── 01_eda_dashboard.png
│   ├── 02_model_evaluation.png
│   ├── 03_feature_importance.png
│   └── 04_segmentation.png
├── Customer_Churn_Prediction.ipynb      # main analysis + modeling
├── eda.py                               # standalone EDA script
├── model.py                             # standalone modeling + segmentation script
├── requirements.txt
└── README.md
```

## ▶️ 9. How to Run

**Option A — Google Colab (easiest):** open the notebook in Colab, run the cells, and upload `WA_Fn-UseC_-Telco-Customer-Churn.csv` plus the `data/` folder when prompted.

**Option B — locally:**

```bash
pip install -r requirements.txt
jupyter notebook Customer_Churn_Prediction.ipynb
# or run the standalone scripts:
python eda.py        # builds the EDA dashboard
python model.py      # trains models, scores customers, prints metrics
```

## 🛠️ 10. Tech Stack

pandas · NumPy · scikit-learn (Pipeline, ColumnTransformer, LogisticRegression, RandomForest, GradientBoosting) · matplotlib · Jupyter

## 👤 11. Author

**Nawaf Alqurashi**

- [LinkedIn](https://www.linkedin.com/in/nawafqurashi)
- [GitHub](https://github.com/iNx998)
