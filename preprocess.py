
import numpy as np, pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin

TARGETS = ["target_default", "default", "loan_default", "target"]
# new column: (numerator, denominator); built only when both source columns exist
RATIOS = {"savings_ratio": ("savings", "monthly_income"),
          "expense_to_income_ratio": ("monthly_expense", "monthly_income"),
          "balance_to_income_ratio": ("account_balance", "monthly_income"),
          "income_per_loan": ("monthly_income", "loan_amount"),
          "expense_per_loan": ("monthly_expense", "loan_amount")}

def load(path):
    df = pd.read_csv(path).drop_duplicates()
    target = next((c for c in TARGETS if c in df.columns), None)
    if target is None:
        raise ValueError(f"No target column. Columns found: {list(df.columns)}")
    df = df.dropna(subset=[target])
    if set(df[target].unique()) != {0, 1}:
        raise ValueError("Target must contain only 0 and 1 (1 = default).")
    X = df.drop(columns=[target] + [c for c in df.columns if c.lower().endswith("_id")])
    return X, df[target].astype(int)

def add_features(X):
    X = X.copy()
    num = X.select_dtypes("number").columns
    X[num] = X[num].mask(X[num] < 0)
    for new, (a, b) in RATIOS.items():
        if a in X and b in X:
            X[new] = X[a] / X[b].replace(0, np.nan)
    if "on_time_payment_ratio" in X:
        r = X["on_time_payment_ratio"].where(X["on_time_payment_ratio"] <= 1)
        X["on_time_payment_ratio"] = r
        X["payment_risk_score"] = 1 - r
        X["payment_reliability"] = r * 100
    if "age" in X:
        X["age_group"] = pd.cut(X["age"], [17, 25, 35, 45, 55, 65],
            labels=["18-25", "26-35", "36-45", "46-55", "56-65"]).astype(object).fillna("other")
    for c in ["has_smartphone", "has_wallet"]:
        if c in X:
            X[c] = X[c].astype(str)
    return X

class IQRCapper(BaseEstimator, TransformerMixin):
    """Learns limits from training data only."""
    def fit(self, X, y=None):
        q1, q3 = np.nanpercentile(X, [25, 75], axis=0)
        self.low_, self.high_ = q1 - 1.5 * (q3 - q1), q3 + 1.5 * (q3 - q1)
        return self
    def transform(self, X):
        return np.clip(X, self.low_, self.high_)
