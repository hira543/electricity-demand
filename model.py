import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.metrics import r2_score, mean_absolute_error

DATA = "data/Bangladesh_Electricity_Dataset_2019_2026.csv"
DATE_COL = None
TARGET_COL = None
FEATURES = ["year", "month", "day", "dayofweek", "hour", "lag_1", "lag_7"]

def find(cols, words):
    for w in words:
        for c in cols:
            if w in c.lower():
                return c
    raise ValueError(f"Column not found. Available: {list(cols)}")

def load_data():
    df = pd.read_csv(DATA)
    d = DATE_COL or find(df.columns, ["datetime", "date", "time"])
    t = TARGET_COL or find(df.columns, ["demand", "load", "consumption"])
    out = pd.DataFrame({
        "date": pd.to_datetime(df[d], errors="coerce"),
        "y": pd.to_numeric(df[t].astype(str).str.replace(",", ""), errors="coerce"),
    }).dropna()
    out = out.groupby("date", as_index=False)["y"].mean()
    for p in ["year", "month", "day", "dayofweek", "hour"]:
        out[p] = getattr(out["date"].dt, p)
    out["lag_1"] = out["y"].shift(1)
    out["lag_7"] = out["y"].shift(7)
    return out.dropna().reset_index(drop=True), t

def train():
    df, target = load_data()
    cut = int(len(df) * 0.8)
    tr, te = df[:cut], df[cut:]
    models = {
        "Linear Regression": LinearRegression(),
        "Random Forest": RandomForestRegressor(n_estimators=100, min_samples_leaf=2, random_state=42),
        "Gradient Boosting": GradientBoostingRegressor(random_state=42),
    }
    rows = []
    for name, m in models.items():
        m.fit(tr[FEATURES], tr["y"])
        p = m.predict(te[FEATURES])
        rows.append({"Model": name, "R2": round(r2_score(te["y"], p), 4),
                     "MAE": round(mean_absolute_error(te["y"], p), 2)})
    scores = pd.DataFrame(rows).sort_values("R2", ascending=False)
    best = scores.iloc[0]["Model"]
    return models[best], best, scores, df, target

def predict(model, date, lag_1, lag_7):
    d = pd.Timestamp(date)
    x = pd.DataFrame([[d.year, d.month, d.day, d.dayofweek, d.hour, lag_1, lag_7]], columns=FEATURES)
    return float(model.predict(x)[0])

if __name__ == "__main__":
    _, best, scores, _, target = train()
    print("Target:", target)
    print(scores.to_string(index=False))
    print("Best:", best)
