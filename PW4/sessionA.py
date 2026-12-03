import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import PolynomialFeatures, StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier, export_text
from sklearn.metrics import (
    mean_squared_error, mean_absolute_error, r2_score,
    confusion_matrix, accuracy_score, precision_score, recall_score, f1_score
)
from sklearn.inspection import permutation_importance

os.makedirs("results", exist_ok=True)

# ==========================================
# A2. Clean and look
# ==========================================
print("=== A2. CLEAN AND LOOK ===")
df = pd.read_csv("data/concrete.csv")
print("Duplicates count:", df.duplicated().sum())
print("Missing values:\n", df.isna().sum())

df = df.drop_duplicates().reset_index(drop=True)
print("Cleaned shape:", df.shape)
print("\nDescribe:\n", df.describe().round(2))

X = df.drop(columns=["strength"])
y = df["strength"]

fig, axes = plt.subplots(1, 2, figsize=(12, 5))
axes[0].scatter(df["cement"], df["strength"], alpha=0.5, color="steelblue")
axes[0].set_xlabel("Cement (kg/m^3)")
axes[0].set_ylabel("Strength (MPa)")
axes[0].set_title("Strength vs Cement")
axes[0].grid(True, linestyle="--", alpha=0.5)

axes[1].scatter(df["age"], df["strength"], alpha=0.5, color="darkorange")
axes[1].set_xlabel("Age (days)")
axes[1].set_ylabel("Strength (MPa)")
axes[1].set_title("Strength vs Age")
axes[1].grid(True, linestyle="--", alpha=0.5)

plt.tight_layout()
plt.savefig("results/A2_scatter.png")
plt.close()

# ==========================================
# A3. Split
# ==========================================
print("\n=== A3. SPLIT ===")
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)
print(f"Train size: {X_train.shape[0]}, Test size: {X_test.shape[0]}")

# ==========================================
# A4. Linear regression
# ==========================================
print("\n=== A4. LINEAR REGRESSION ===")
lr = LinearRegression(fit_intercept=True)
lr.fit(X_train, y_train)

print(f"Intercept (beta_0): {lr.intercept_:.4f} MPa")
for col, coef in zip(X.columns, lr.coef_):
    unit = "MPa/day" if col == "age" else "MPa/(kg/m^3)"
    print(f"  {col:14s}: {coef:+.6f} {unit}")

y_train_pred = lr.predict(X_train)
y_test_pred = lr.predict(X_test)

n_tr, p_tr = X_train.shape
r2_tr = r2_score(y_train, y_train_pred)
adj_r2_tr = 1 - (1 - r2_tr) * (n_tr - 1) / (n_tr - p_tr - 1)
r2_te = r2_score(y_test, y_test_pred)
rmse_tr = np.sqrt(mean_squared_error(y_train, y_train_pred))
rmse_te = np.sqrt(mean_squared_error(y_test, y_test_pred))
mae_te = mean_absolute_error(y_test, y_test_pred)

print(f"\nTrain RMSE: {rmse_tr:.3f} | Test RMSE: {rmse_te:.3f} | Test MAE: {mae_te:.3f}")
print(f"Train R2:   {r2_tr:.4f} | Train Adj R2: {adj_r2_tr:.4f} | Test R2: {r2_te:.4f}")

residuals = y_test - y_test_pred
fig, ax = plt.subplots(figsize=(7, 5))
ax.scatter(X_test["age"], residuals, alpha=0.6, color="teal")
ax.axhline(0, color="red", linestyle="--")
ax.set_xscale("log")
ax.set_xlabel("Age (days, log scale)")
ax.set_ylabel("Residuals (True - Predicted, MPa)")
ax.set_title("Linear Regression Test Residuals vs Age")
ax.grid(True, linestyle="--", alpha=0.5)
plt.tight_layout()
plt.savefig("results/A4_residuals.png")
plt.close()

# ==========================================
# A5. Polynomial regression
# ==========================================
print("\n=== A5. POLYNOMIAL REGRESSION ===")
poly_rows = []
for d in [1, 2, 3, 4]:
    poly = make_pipeline(
        PolynomialFeatures(degree=d, include_bias=False),
        StandardScaler(),
        LinearRegression()
    )
    poly.fit(X_train, y_train)
    p_feat = poly[0].n_output_features_
    tr_p = poly.predict(X_train)
    te_p = poly.predict(X_test)
    r2_tr_d = r2_score(y_train, tr_p)
    adj_r2_d = 1 - (1 - r2_tr_d) * (n_tr - 1) / (n_tr - p_feat - 1)
    poly_rows.append({
        "Degree": d,
        "Features_p": p_feat,
        "Train_RMSE": round(np.sqrt(mean_squared_error(y_train, tr_p)), 3),
        "Test_RMSE": round(np.sqrt(mean_squared_error(y_test, te_p)), 3),
        "Train_R2": round(r2_tr_d, 4),
        "Train_Adj_R2": round(adj_r2_d, 4),
        "Test_R2": round(r2_score(y_test, te_p), 4)
    })
df_poly = pd.DataFrame(poly_rows)
print(df_poly.to_string(index=False))

# ==========================================
# A6. Classification: KNN & Decision Tree
# ==========================================
print("\n=== A6. CLASSIFICATION ===")
y_class = (df["strength"] >= 40).astype(int)
print("Class proportions:\n", y_class.value_counts(normalize=True).round(4))

Xc_train, Xc_test, c_train, c_test = train_test_split(
    X, y_class, test_size=0.2, random_state=42, stratify=y_class
)

# KNN sweep
ks = [1, 3, 5, 7, 15, 25, 51, 101]
knn_tr_acc, knn_te_acc = [], []
for k in ks:
    knn = make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=k))
    knn.fit(Xc_train, c_train)
    knn_tr_acc.append(knn.score(Xc_train, c_train))
    knn_te_acc.append(knn.score(Xc_test, c_test))

print("\nKNN Sweep:")
for k, tr_a, te_a in zip(ks, knn_tr_acc, knn_te_acc):
    print(f"  K={k:3d} | Train Acc: {tr_a:.4f} | Test Acc: {te_a:.4f}")

best_k = 7
knn_unscaled = KNeighborsClassifier(n_neighbors=best_k).fit(Xc_train, c_train)
print(f"\nAt K={best_k}: Scaled Test Acc = {knn_te_acc[ks.index(best_k)]:.4f} vs Unscaled Test Acc = {knn_unscaled.score(Xc_test, c_test):.4f}")

split_accs = []
for rs in range(5):
    Xtr_s, Xte_s, ytr_s, yte_s = train_test_split(X, y_class, test_size=0.2, random_state=rs, stratify=y_class)
    m_s = make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=best_k)).fit(Xtr_s, ytr_s)
    split_accs.append(m_s.score(Xte_s, yte_s))
print(f"5 splits test accuracies (K={best_k}): {[round(a, 4) for a in split_accs]} | Spread (max-min): {max(split_accs)-min(split_accs):.4f}")

# Decision Tree sweep
depths = [1, 2, 3, 4, 5, 6, 8, None]
dt_tr_acc, dt_te_acc, dt_leaves = [], [], []
for d in depths:
    dt = DecisionTreeClassifier(criterion="entropy", max_depth=d, min_samples_leaf=1, random_state=0)
    dt.fit(Xc_train, c_train)
    dt_tr_acc.append(dt.score(Xc_train, c_train))
    dt_te_acc.append(dt.score(Xc_test, c_test))
    dt_leaves.append(dt.get_n_leaves())

print("\nDecision Tree Sweep:")
for d, lv, tr_a, te_a in zip(depths, dt_leaves, dt_tr_acc, dt_te_acc):
    print(f"  Depth={str(d):4s} | Leaves={lv:3d} | Train Acc: {tr_a:.4f} | Test Acc: {te_a:.4f}")

# Plot A6 sweeps
fig, axes = plt.subplots(1, 2, figsize=(12, 5))
axes[0].plot(ks, knn_tr_acc, marker="o", label="Train Acc")
axes[0].plot(ks, knn_te_acc, marker="s", label="Test Acc")
axes[0].set_xscale("log")
axes[0].set_xlabel("K (log scale)")
axes[0].set_ylabel("Accuracy")
axes[0].set_title("KNN Accuracy vs K")
axes[0].legend()
axes[0].grid(True, linestyle="--", alpha=0.5)

depth_labels = [str(d) for d in depths]
axes[1].plot(depth_labels, dt_tr_acc, marker="o", label="Train Acc")
axes[1].plot(depth_labels, dt_te_acc, marker="s", label="Test Acc")
axes[1].set_xlabel("Max Depth")
axes[1].set_ylabel("Accuracy")
axes[1].set_title("Decision Tree Accuracy vs Max Depth")
axes[1].legend()
axes[1].grid(True, linestyle="--", alpha=0.5)

plt.tight_layout()
plt.savefig("results/A6_sweeps.png")
plt.close()

chosen_tree = DecisionTreeClassifier(criterion="entropy", max_depth=5, random_state=0).fit(Xc_train, c_train)
print("\nTop 2 levels of chosen tree (max_depth=5):")
print(export_text(chosen_tree, feature_names=list(X.columns), max_depth=2))

# ==========================================
# A7. The metrics that matter
# ==========================================
print("\n=== A7. METRICS & THRESHOLDS ===")
chosen_knn = make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=best_k)).fit(Xc_train, c_train)

metrics_list = []
for name, model in [(f"KNN (K={best_k})", chosen_knn), ("DecisionTree (depth=5)", chosen_tree)]:
    preds = model.predict(Xc_test)
    tn, fp, fn, tp = confusion_matrix(c_test, preds).ravel()
    metrics_list.append({
        "Model": name,
        "TP": tp, "FP": fp, "FN": fn, "TN": tn,
        "Accuracy": round(accuracy_score(c_test, preds), 4),
        "Precision": round(precision_score(c_test, preds), 4),
        "Recall": round(recall_score(c_test, preds), 4),
        "F1": round(f1_score(c_test, preds), 4)
    })

df_metrics = pd.DataFrame(metrics_list)
print(df_metrics.to_string(index=False))
df_metrics.to_csv("results/A_metrics.csv", index=False)

print("\nThreshold sweep on KNN (K=7):")
probas = chosen_knn.predict_proba(Xc_test)[:, 1]
for t in [0.3, 0.5, 0.7, 0.9]:
    p_t = (probas >= t).astype(int)
    tn, fp, fn, tp = confusion_matrix(c_test, p_t).ravel()
    prec = precision_score(c_test, p_t, zero_division=0)
    rec = recall_score(c_test, p_t, zero_division=0)
    print(f"  Thresh={t:.1f} | TP={tp:2d}, FP={fp:2d}, FN={fn:2d}, TN={tn:3d} | Precision={prec:.4f} | Recall={rec:.4f}")

# ==========================================
# A8. Feature importance & Bonus
# ==========================================
print("\n=== A8. FEATURE IMPORTANCE ===")
std_lr = make_pipeline(StandardScaler(), LinearRegression()).fit(X_train, y_train)
perm_knn = permutation_importance(chosen_knn, Xc_test, c_test, scoring="f1", n_repeats=20, random_state=0)
perm_dt = permutation_importance(chosen_tree, Xc_test, c_test, scoring="f1", n_repeats=20, random_state=0)

df_imp = pd.DataFrame({
    "Feature": X.columns,
    "Raw_LR_Coef": lr.coef_.round(4),
    "Std_LR_Coef": std_lr[-1].coef_.round(4),
    "Tree_Imp": chosen_tree.feature_importances_.round(4),
    "Perm_KNN_F1": perm_knn.importances_mean.round(4),
    "Perm_Tree_F1": perm_dt.importances_mean.round(4)
})
print(df_imp.to_string(index=False))

fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
axes[0].barh(df_imp["Feature"], np.abs(df_imp["Std_LR_Coef"]), color="cornflowerblue")
axes[0].set_title("|Standardised LR Coef|")
axes[1].barh(df_imp["Feature"], df_imp["Tree_Imp"], color="mediumseagreen")
axes[1].set_title("Decision Tree Importance")
axes[2].barh(df_imp["Feature"], df_imp["Perm_KNN_F1"], color="coral")
axes[2].set_title("Permutation Importance (KNN F1)")
for ax in axes:
    ax.grid(axis="x", linestyle="--", alpha=0.5)
plt.tight_layout()
plt.savefig("results/A8_importance.png")
plt.close()

print("\n=== BONUS: PHYSICS FEATURES ===")
X_phys1 = X.copy()
X_phys1["log_age"] = np.log(X_phys1["age"])
X_phys1 = X_phys1.drop(columns=["age"])
Xtr1, Xte1, ytr1, yte1 = train_test_split(X_phys1, y, test_size=0.2, random_state=42)
lr_p1 = LinearRegression().fit(Xtr1, ytr1)
print(f"1) With log(age) [p={X_phys1.shape[1]}]: Test R2 = {r2_score(yte1, lr_p1.predict(Xte1)):.4f}")

X_phys2 = X_phys1.copy()
X_phys2["w_b_ratio"] = X_phys2["water"] / (X_phys2["cement"] + X_phys2["slag"] + X_phys2["ash"])
X_phys2 = X_phys2.drop(columns=["water"])
Xtr2, Xte2, ytr2, yte2 = train_test_split(X_phys2, y, test_size=0.2, random_state=42)
lr_p2 = LinearRegression().fit(Xtr2, ytr2)
print(f"2) With log(age) & w/b ratio [p={X_phys2.shape[1]}]: Test R2 = {r2_score(yte2, lr_p2.predict(Xte2)):.4f}")
