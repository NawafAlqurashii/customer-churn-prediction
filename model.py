"""
Customer Churn — Feature Engineering, Modeling & Segmentation
Dataset: IBM Telco Customer Churn (proxy for a Banking / Payments / Cards book)
Models: Logistic Regression (interpretable baseline), Random Forest, Gradient Boosting
Focus: recall & ROC-AUC (catching churners), threshold tuning, risk×value segmentation
"""
import pandas as pd, numpy as np, json, joblib
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.metrics import roc_auc_score, recall_score, precision_score, f1_score


def engineer(df):
    """Banking-framed feature engineering."""
    df = df.copy()
    df['AutoPay'] = df['PaymentMethod'].str.contains('automatic').map({True: 'Yes', False: 'No'})
    svc = ['OnlineSecurity', 'OnlineBackup', 'DeviceProtection',
           'TechSupport', 'StreamingTV', 'StreamingMovies']
    df['NumAddOns'] = (df[svc] == 'Yes').sum(axis=1)        # product stickiness
    df['IsNewCustomer'] = (df['tenure'] <= 6).astype(int)   # onboarding cliff
    df['AvgLifetimeValue'] = df['TotalCharges'] / df['tenure'].replace(0, 1)
    df['SpendPerTenure'] = df['MonthlyCharges'] / (df['tenure'] + 1)
    return df


def main():
    df = engineer(pd.read_csv("data/telco_clean.csv"))
    y = df['Churn_flag']
    X = df.drop(columns=['customerID', 'Churn', 'Churn_flag'])
    cat = X.select_dtypes(include='object').columns.tolist()
    num = X.select_dtypes(include=np.number).columns.tolist()

    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=42)

    pre = ColumnTransformer([
        ('num', StandardScaler(), num),
        ('cat', OneHotEncoder(handle_unknown='ignore', drop='if_binary'), cat),
    ])

    models = {
        'Logistic Regression': LogisticRegression(max_iter=2000, class_weight='balanced'),
        'Random Forest': RandomForestClassifier(
            n_estimators=300, max_depth=8, class_weight='balanced', random_state=42),
        'Gradient Boosting': GradientBoostingClassifier(
            n_estimators=200, max_depth=3, random_state=42),
    }

    scores = {}
    for name, clf in models.items():
        pipe = Pipeline([('pre', pre), ('clf', clf)]).fit(X_tr, y_tr)
        proba = pipe.predict_proba(X_te)[:, 1]
        pred = (proba >= 0.5).astype(int)
        scores[name] = dict(
            roc_auc=roc_auc_score(y_te, proba),
            recall=recall_score(y_te, pred),
            precision=precision_score(y_te, pred),
            f1=f1_score(y_te, pred),
        )
        print(f"{name:22} AUC={scores[name]['roc_auc']:.3f} "
              f"Recall={scores[name]['recall']:.3f} "
              f"Precision={scores[name]['precision']:.3f}")

    # Recommended model: Logistic Regression — comparable AUC + full interpretability,
    # which matters in a regulated banking environment.
    best = Pipeline([('pre', pre), ('clf', models['Logistic Regression'])]).fit(X_tr, y_tr)
    joblib.dump(best, 'data/logreg_model.pkl')

    # Score the full book & build risk × value segments
    full = df.copy()
    full['churn_risk'] = best.predict_proba(X)[:, 1]
    risk_hi = full['churn_risk'] >= 0.5
    val_hi = full['MonthlyCharges'] >= full['MonthlyCharges'].median()
    full['segment'] = np.select(
        [risk_hi & val_hi, risk_hi & ~val_hi, ~risk_hi & val_hi],
        ['Critical', 'Act', 'Nurture'], default='Stable')
    full[['customerID', 'churn_risk', 'MonthlyCharges', 'tenure',
          'Contract', 'segment']].to_csv('data/scored_customers.csv', index=False)

    json.dump(scores, open('data/model_scores.json', 'w'), indent=2)
    print("\nMonthly revenue at risk: ${:,.0f}".format(
        (full['MonthlyCharges'] * full['churn_risk']).sum()))


if __name__ == '__main__':
    main()
