"""Melatih model regresi kuat tekan beton dan menyimpannya sebagai satu pipeline (joblib).

Jalankan:  python train_model.py
Output  :  model/concrete_pipeline.joblib  dan  model/model_info.json
"""
import json
import platform
from datetime import date

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

RANDOM_STATE = 42
FEATURES = ["cement", "slag", "fly_ash", "water",
            "superplasticizer", "coarse_agg", "fine_agg", "age"]
TARGET = "strength"

df = pd.read_csv("data/concrete.csv")
X, y = df[FEATURES], df[TARGET]
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=RANDOM_STATE)

candidates = {
    "Linear Regression": LinearRegression(),
    "Random Forest": RandomForestRegressor(n_estimators=300, random_state=RANDOM_STATE),
    "Gradient Boosting": GradientBoostingRegressor(
        n_estimators=500, learning_rate=0.05, max_depth=4,
        subsample=0.8, random_state=RANDOM_STATE),
}

results = {}
best_name, best_pipe, best_cv = None, None, -np.inf
for name, est in candidates.items():
    pipe = Pipeline([("scaler", StandardScaler()), ("model", est)])
    cv = cross_val_score(pipe, X_train, y_train, cv=5, scoring="r2").mean()
    pipe.fit(X_train, y_train)
    pred = pipe.predict(X_test)
    results[name] = {
        "cv_r2": round(float(cv), 4),
        "test_r2": round(float(r2_score(y_test, pred)), 4),
        "test_mae": round(float(mean_absolute_error(y_test, pred)), 4),
        "test_rmse": round(float(np.sqrt(mean_squared_error(y_test, pred))), 4),
    }
    print(name, results[name])
    if cv > best_cv:
        best_name, best_pipe, best_cv = name, pipe, cv

print("Model terbaik:", best_name)
joblib.dump(best_pipe, "model/concrete_pipeline.joblib")

info = {
    "best_model": best_name,
    "metrics_best": results[best_name],
    "metrics_all": results,
    "features": FEATURES,
    "target": TARGET,
    "feature_ranges": {c: [float(df[c].min()), float(df[c].max()),
                           float(df[c].median())] for c in FEATURES},
    "n_samples": int(len(df)),
    "train_size": int(len(X_train)),
    "test_size": int(len(X_test)),
    "trained_on": str(date.today()),
    "versions": {
        "python": platform.python_version(),
        "scikit-learn": sklearn.__version__,
        "pandas": pd.__version__,
        "numpy": np.__version__,
        "joblib": joblib.__version__,
    },
}
with open("model/model_info.json", "w") as f:
    json.dump(info, f, indent=2)
print(json.dumps(info["versions"], indent=2))
