import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, r2_score

URL = ("https://archive.ics.uci.edu/ml/machine-learning-databases/"
       "00437/Residential-Building-Data-Set.xlsx")


def load_data():
    df = pd.read_excel(URL, sheet_name="Data", header=[0, 1])
    df.columns = [str(b) if "Unnamed" not in str(b) else str(a)
                  for a, b in df.columns]

    feature_cols = ["V-1", "V-2", "V-3", "V-4", "V-5", "V-6", "V-8"]
    target_col = "V-7"

    X = df[feature_cols].apply(pd.to_numeric, errors="coerce")
    y = pd.to_numeric(df[target_col], errors="coerce")

    data = pd.concat([X, y], axis=1).dropna()
    return data[feature_cols], data[target_col]


def main():
    X, y = load_data()
    print(f"Loaded dataset: {X.shape[0]} projects, {X.shape[1]} features")

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    models = {
        "Linear Regression": LinearRegression(),
        "Random Forest":     RandomForestRegressor(n_estimators=150, random_state=42),
    }

    print("\nModel performance on test set:")
    print("-" * 55)
    for name, model in models.items():
        model.fit(X_train, y_train)
        preds = model.predict(X_test)
        mae = mean_absolute_error(y_test, preds)
        r2 = r2_score(y_test, preds)
        print(f"{name:20s}  MAE: {mae:5.2f} quarters   R²: {r2:.3f}")

    best = models["Random Forest"]
    sample = X_test.iloc[[0]]
    pred = best.predict(sample)[0]
    actual = y_test.iloc[0]
    print("\nExample prediction (Random Forest):")
    print(f"  Predicted duration: {pred:.1f} quarters (~{pred*3:.0f} months)")
    print(f"  Actual duration:    {actual:.1f} quarters (~{actual*3:.0f} months)")


if __name__ == "__main__":
    main()
