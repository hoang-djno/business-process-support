# ==============================
# Rossmann Store Sales - End-to-end Pipeline
# Data Cleaning, Feature Engineering, Modeling, Evaluation, and Outputs
# ==============================

import os
import pandas as pd
import numpy as np
from pathlib import Path
from datetime import datetime

from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
import joblib
import matplotlib.pyplot as plt

# ------------------------------
# 0) Paths & I/O
# ------------------------------
# Cập nhật đường dẫn tới thư mục dữ liệu của bạn
BASE_PATH = r"C:\Users\Computer\OneDrive\Desktop\business process support\bps-asm\input_data\rossmann_store_sales"

# Thư mục xuất ảnh & file kết quả
OUT_DIR = os.path.join(os.path.dirname(BASE_PATH), "outputs")
Path(OUT_DIR).mkdir(parents=True, exist_ok=True)

FIG_DIR = os.path.join(OUT_DIR, "figures")
Path(FIG_DIR).mkdir(parents=True, exist_ok=True)

print(f"Output directory: {OUT_DIR}")
print(f"Figures will be saved to: {FIG_DIR}")

# ------------------------------
# 1) Load Data
# ------------------------------
train = pd.read_csv(fr"{BASE_PATH}\train.csv",
                    low_memory=False,
                    dtype={"StateHoliday": "string"})  # tránh mixed-type warning
store = pd.read_csv(fr"{BASE_PATH}\store.csv", low_memory=False)

print("Train shape:", train.shape)
print("Store shape:", store.shape)
print("Train head:")
print(train.head(5))
print("Store head:")
print(store.head(5))

# Lưu ảnh kết quả: sample head (as CSV preview)
train.head(20).to_csv(os.path.join(OUT_DIR, "preview_train_head.csv"), index=False)
store.head(20).to_csv(os.path.join(OUT_DIR, "preview_store_head.csv"), index=False)

# ------------------------------
# 2) Data Cleaning & Preprocessing
# ------------------------------
# Date -> datetime
train["Date"] = pd.to_datetime(train["Date"], errors="coerce")

# Binary columns -> int
for col in ["Open", "Promo", "SchoolHoliday"]:
    if col in train.columns:
        train[col] = train[col].fillna(0).astype("int64")

# StateHoliday cleanup
train["StateHoliday"] = train["StateHoliday"].astype("string").fillna("0").str.strip()
train.loc[train["StateHoliday"].isin(["0", "0.0", "nan", "None"]), "StateHoliday"] = "0"

# Merge với store
df = train.merge(store, on="Store", how="left", validate="many_to_one")
print("Merged shape:", df.shape)
print(df.head(5))
df.head(20).to_csv(os.path.join(OUT_DIR, "preview_merged_head.csv"), index=False)

# Handle missing values phổ biến
if "CompetitionDistance" in df.columns:
    comp_median = df["CompetitionDistance"].median(skipna=True)
    df["CompetitionDistance"] = df["CompetitionDistance"].fillna(comp_median)

for col in ["CompetitionOpenSinceMonth", "CompetitionOpenSinceYear",
            "Promo2", "Promo2SinceWeek", "Promo2SinceYear"]:
    if col in df.columns:
        df[col] = df[col].fillna(0).astype("int64")

if "PromoInterval" in df.columns:
    df["PromoInterval"] = df["PromoInterval"].fillna("None")

# Check NA sau xử lý
na_summary = df.isnull().sum().sort_values(ascending=False)
print("Top 20 columns with NA after imputation:")
print(na_summary.head(20))
na_summary.to_csv(os.path.join(OUT_DIR, "na_summary_after_imputation.csv"))

# ------------------------------
# 3) Feature Engineering
# ------------------------------
# 3.1 Time features
df["Year"] = df["Date"].dt.year
df["Month"] = df["Date"].dt.month
df["Day"] = df["Date"].dt.day
df["WeekOfYear"] = df["Date"].dt.isocalendar().week.astype("int64")
df["IsMonthStart"] = df["Date"].dt.is_month_start.astype("int64")
df["IsMonthEnd"] = df["Date"].dt.is_month_end.astype("int64")

# 3.2 Advanced Promotion Features
# IsPromo2Active: đơn giản dựa vào Promo2 & PromoInterval
df["IsPromo2Active"] = 0
mask = (df.get("Promo2", 0) == 1) & (df.get("PromoInterval", "None").astype(str) != "None")
df.loc[mask, "IsPromo2Active"] = 1

# Promo2Since -> datetime từ week/year (nếu thiếu, sẽ thành NaT)
if {"Promo2SinceYear", "Promo2SinceWeek"}.issubset(set(df.columns)):
    promo2_since = pd.to_datetime(
        (df["Promo2SinceYear"].astype("Int64").astype("string") + "-W" +
         df["Promo2SinceWeek"].astype("Int64").astype("string")) + "-1",
        errors="coerce"
    )
    df["Promo2Since"] = promo2_since
    df["Promo2DurationDays"] = (df["Date"] - df["Promo2Since"]).dt.days
    df["Promo2DurationDays"] = df["Promo2DurationDays"].fillna(0).clip(lower=0).astype(int)
else:
    df["Promo2Since"] = pd.NaT
    df["Promo2DurationDays"] = 0

# 3.3 Store-level Aggregates
# Lưu ý: dùng transform để giữ nguyên số hàng
df["StoreAvgSales"] = df.groupby("Store")["Sales"].transform("mean")
df["StoreMedianSales"] = df.groupby("Store")["Sales"].transform("median")
df["StoreCustomersAvg"] = df.groupby("Store")["Customers"].transform("mean")
df["StorePromoRatio"] = df.groupby("Store")["Promo"].transform("mean")

# 3.4 Categorical Encoding (One-Hot)
cat_cols = [c for c in ["StoreType", "Assortment", "StateHoliday", "PromoInterval"] if c in df.columns]
df_encoded = pd.get_dummies(df, columns=cat_cols, drop_first=True)

print("Encoded columns (sample):",
      [c for c in df_encoded.columns if any(x in c for x in ["StoreType_", "Assortment_", "StateHoliday_", "PromoInterval_"])][:15])

# Lưu dataset sau Feature Engineering
processed_csv = os.path.join(OUT_DIR, "processed_train.csv")
df_encoded.to_csv(processed_csv, index=False)
print("Saved processed dataset to:", processed_csv)

# Info & describe để chụp ảnh
info_path = os.path.join(OUT_DIR, "processed_info.txt")
with open(info_path, "w", encoding="utf-8") as f:
    df_encoded.info(buf=f)
desc_path = os.path.join(OUT_DIR, "processed_describe.csv")
df_encoded.describe().T.to_csv(desc_path)

print(f"Saved info to: {info_path}")
print(f"Saved describe to: {desc_path}")

# ------------------------------
# 4) Modeling (Model Development, Training & Evaluation)
# ------------------------------
# Target: Sales
# Loại bỏ 'Customers' khỏi features để tránh rò rỉ (thường không có sẵn khi dự báo)
target_col = "Sales"
drop_cols = ["Sales", "Customers", "Date", "Promo2Since"]  # bỏ Date (datetime) và Promo2Since (datetime)
drop_cols = [c for c in drop_cols if c in df_encoded.columns]

X = df_encoded.drop(columns=drop_cols)
y = df_encoded[target_col]

# Chia theo thời gian: dùng 80% đầu làm train, 20% cuối làm test
# (giữ tính thời gian để đánh giá sát thực tế)
df_encoded_sorted = df_encoded.sort_values("Date")
X_sorted = df_encoded_sorted.drop(columns=drop_cols)
y_sorted = df_encoded_sorted[target_col]

split_idx = int(0.8 * len(df_encoded_sorted))
X_train, X_test = X_sorted.iloc[:split_idx, :], X_sorted.iloc[split_idx:, :]
y_train, y_test = y_sorted.iloc[:split_idx], y_sorted.iloc[split_idx:]

print("Train size:", X_train.shape, "Test size:", X_test.shape)

# Models
lin_model = LinearRegression()
rf_model = RandomForestRegressor(n_estimators=300, random_state=42, n_jobs=-1)
gb_model = GradientBoostingRegressor(n_estimators=300, learning_rate=0.08, max_depth=3, random_state=42)

# Train
lin_model.fit(X_train, y_train)
rf_model.fit(X_train, y_train)
gb_model.fit(X_train, y_train)

# Predict
pred_lin = lin_model.predict(X_test)
pred_rf = rf_model.predict(X_test)
pred_gb = gb_model.predict(X_test)

# Metrics
def metrics(y_true, y_pred):
    return {
        "RMSE": mean_squared_error(y_true, y_pred, squared=False),
        "MAE": mean_absolute_error(y_true, y_pred),
        "R2": r2_score(y_true, y_pred)
    }

m_lin = metrics(y_test, pred_lin)
m_rf = metrics(y_test, pred_rf)
m_gb = metrics(y_test, pred_gb)

metrics_df = pd.DataFrame([m_lin, m_rf, m_gb], index=["Linear", "RandomForest", "GradientBoosting"])
print("Evaluation metrics:")
print(metrics_df)
metrics_df.to_csv(os.path.join(OUT_DIR, "model_metrics.csv"))

# ------------------------------
# 5) Plots & Saved Figures (for Report)
# ------------------------------
# 5.1 Actual vs Predicted (scatter)
def plot_actual_vs_pred(y_true, y_pred, title, fname):
    plt.figure(figsize=(6,6))
    plt.scatter(y_true, y_pred, s=5, alpha=0.5)
    plt.xlabel("Actual Sales")
    plt.ylabel("Predicted Sales")
    plt.title(title)
    # Đường y=x
    xymin = min(y_true.min(), y_pred.min())
    xymax = max(y_true.max(), y_pred.max())
    plt.plot([xymin, xymax], [xymin, xymax], linestyle="--", linewidth=1)
    outpath = os.path.join(FIG_DIR, fname)
    plt.tight_layout()
    plt.savefig(outpath, dpi=150)
    plt.close()
    print(f"Saved figure: {outpath}")

plot_actual_vs_pred(y_test, pred_lin, "Actual vs Predicted - Linear", "actual_vs_pred_linear.png")
plot_actual_vs_pred(y_test, pred_rf, "Actual vs Predicted - RandomForest", "actual_vs_pred_rf.png")
plot_actual_vs_pred(y_test, pred_gb, "Actual vs Predicted - GradientBoosting", "actual_vs_pred_gb.png")

# 5.2 Residual histogram
def plot_residual_hist(y_true, y_pred, title, fname):
    residuals = y_true - y_pred
    plt.figure(figsize=(7,4))
    plt.hist(residuals, bins=60, alpha=0.8)
    plt.xlabel("Residuals (Actual - Predicted)")
    plt.ylabel("Frequency")
    plt.title(title)
    outpath = os.path.join(FIG_DIR, fname)
    plt.tight_layout()
    plt.savefig(outpath, dpi=150)
    plt.close()
    print(f"Saved figure: {outpath}")

plot_residual_hist(y_test, pred_rf, "Residuals - RandomForest", "residuals_rf.png")
plot_residual_hist(y_test, pred_gb, "Residuals - GradientBoosting", "residuals_gb.png")

# 5.3 Feature Importances (for tree-based models)
def plot_feature_importance(model, feature_names, title, fname, topk=20):
    if hasattr(model, "feature_importances_"):
        importances = model.feature_importances_
        idx = np.argsort(importances)[::-1][:topk]
        plt.figure(figsize=(8, max(4, int(topk*0.35))))
        plt.barh(range(len(idx)), importances[idx][::-1])
        plt.yticks(range(len(idx)), [feature_names[i] for i in idx][::-1])
        plt.xlabel("Importance")
        plt.title(title)
        outpath = os.path.join(FIG_DIR, fname)
        plt.tight_layout()
        plt.savefig(outpath, dpi=150)
        plt.close()
        print(f"Saved figure: {outpath}")

plot_feature_importance(rf_model, X_train.columns, "Top Feature Importances - RandomForest", "fi_rf.png", topk=25)
plot_feature_importance(gb_model, X_train.columns, "Top Feature Importances - GradientBoosting", "fi_gb.png", topk=25)

# 5.4 Coefficients (Linear Regression)
def save_linear_coefficients(model, feature_names, out_csv):
    if hasattr(model, "coef_"):
        coef_df = pd.DataFrame({
            "feature": feature_names,
            "coefficient": model.coef_
        }).sort_values("coefficient", ascending=False)
        coef_df.to_csv(out_csv, index=False)
        print(f"Saved linear coefficients to: {out_csv}")

save_linear_coefficients(lin_model, X_train.columns, os.path.join(OUT_DIR, "linear_coefficients.csv"))

# ------------------------------
# 6) Save Best Model
# ------------------------------
# Chọn model tốt nhất theo RMSE (nhỏ nhất)
best_name = metrics_df["RMSE"].idxmin()
best_model = {"Linear": lin_model, "RandomForest": rf_model, "GradientBoosting": gb_model}[best_name]
model_path = os.path.join(OUT_DIR, f"best_model_{best_name}.pkl")
joblib.dump(best_model, model_path)
print(f"Best model: {best_name} | Saved to: {model_path}")

# Ví dụ dự đoán 1 dòng mới (giả sử lấy 1 hàng từ X_test)
sample_pred_path = os.path.join(OUT_DIR, "sample_predictions.csv")
sample_out = pd.DataFrame({
    "Actual": y_test.values[:50],
    "Predicted_RF": pred_rf[:50],
    "Predicted_GB": pred_gb[:50],
    "Predicted_LR": pred_lin[:50],
})
sample_out.to_csv(sample_pred_path, index=False)
print(f"Saved sample predictions to: {sample_pred_path}")

print("\n=== DONE ===")
