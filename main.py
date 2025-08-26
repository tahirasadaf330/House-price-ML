# main.py
# House Price Prediction - robust script for local & Colab

import os
import sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")  # ensure plots save to files when running as a script
import matplotlib.pyplot as plt

# seaborn is optional
try:
    import seaborn as sns
    HAVE_SNS = True
except Exception:
    HAVE_SNS = False

from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import r2_score, mean_squared_error
import joblib

# Try XGBoost, skip if not present
try:
    from xgboost import XGBRegressor
    HAVE_XGB = True
except Exception:
    HAVE_XGB = False


def main():
    # === 1) Load data ===
    csv_path = r"C:\Users\Tahira Sadaf\Desktop\house_price_regression_dataset.csv"
    print(f"Loading dataset from: {csv_path}")
    df = pd.read_csv(csv_path)

    print("\nHead:\n", df.head())
    print("\nInfo:")
    print(df.info())
    print("\nDataset shape:", df.shape)
    print("\nMissing values:\n", df.isnull().sum())

    # === 2) Split ===
    X = df.drop("House_Price", axis=1)
    y = df["House_Price"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    # === 3) Train ===
    linreg = LinearRegression().fit(X_train, y_train)
    rf = RandomForestRegressor(random_state=42).fit(X_train, y_train)

    if HAVE_XGB:
        xgb = XGBRegressor(random_state=42).fit(X_train, y_train)
    else:
        xgb = None

    # === 4) Evaluate ===
    y_pred = linreg.predict(X_test)
    print("\n=== Evaluation ===")
    print("Linear Regression R²:", r2_score(y_test, y_pred))
    print("Random Forest R²:", rf.score(X_test, y_test))
    if HAVE_XGB:
        print("XGBoost R²:", xgb.score(X_test, y_test))
    else:
        print("XGBoost not installed; skipping.")

    # Coefficients
    coeffs = pd.DataFrame(
        {"Feature": X.columns, "Coefficient": linreg.coef_}
    ).sort_values("Coefficient", ascending=False)
    print("\nLinear Regression Coefficients:\n", coeffs)

    # === 5) Plots ===
    os.makedirs("plots", exist_ok=True)

    # Pred vs Actual
    plt.figure(figsize=(8, 6))
    plt.scatter(y_test, y_pred, alpha=0.7)
    m = min(y_test.min(), y_pred.min())
    M = max(y_test.max(), y_pred.max())
    plt.plot([m, M], [m, M], "r--")
    plt.xlabel("Actual Prices")
    plt.ylabel("Predicted Prices")
    plt.title("Predicted vs Actual House Prices (Linear Regression)")
    plt.tight_layout()
    plt.savefig("plots/pred_vs_actual.png", dpi=150)
    plt.close()
    print("Saved: plots/pred_vs_actual.png")

    # First 20
    plt.figure(figsize=(12, 6))
    plt.plot(y_test.values[:20], label="Actual", marker="o")
    plt.plot(y_pred[:20], label="Predicted", marker="x")
    plt.xlabel("Sample Index")
    plt.ylabel("House Price")
    plt.title("Actual vs Predicted House Prices (first 20 samples)")
    plt.legend()
    plt.tight_layout()
    plt.savefig("plots/first_20.png", dpi=150)
    plt.close()
    print("Saved: plots/first_20.png")

    # Residuals
    residuals = y_test - y_pred
    plt.figure(figsize=(8, 6))
    plt.scatter(y_pred, residuals, alpha=0.6)
    plt.axhline(0, color="red", linestyle="--")
    plt.xlabel("Predicted Price")
    plt.ylabel("Residual (Actual - Predicted)")
    plt.title("Residual Plot (Linear Regression)")
    plt.tight_layout()
    plt.savefig("plots/residuals.png", dpi=150)
    plt.close()
    print("Saved: plots/residuals.png")

    # Correlation matrix
    corr = df.corr(numeric_only=True)
    print("\nCorrelation matrix (numeric):\n", corr)
    if HAVE_SNS:
        plt.figure(figsize=(10, 6))
        sns.heatmap(corr, annot=True, cmap="coolwarm", fmt=".2f")
        plt.title("Correlation Matrix of House Price Dataset")
        plt.tight_layout()
        plt.savefig("plots/corr_matrix.png", dpi=150)
        plt.close()
        print("Saved: plots/corr_matrix.png")
    else:
        print("Seaborn not installed; skipping heatmap.")

    # === 6) Cross-validation ===
    cv_scores = cross_val_score(linreg, X, y, cv=5, scoring="r2")
    print("\nCV R² scores:", cv_scores)
    print("Cross-validated R² (mean):", np.mean(cv_scores))

    # === 7) Save & test-load model ===
    model_path = "linear_regression_house_price.pkl"
    joblib.dump(linreg, model_path)
    print(f"\n✅ Saved model to {model_path}")

    loaded_model = joblib.load(model_path)
    feature_order = list(X.columns)
    print("Feature order:", feature_order)

    example = np.array([[2500, 3, 2, 2010, 0.25, 2, 8]])
    pred = loaded_model.predict(example)
    print("Example prediction:", pred[0])


if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        print("ERROR:", e)
        sys.exit(1)
