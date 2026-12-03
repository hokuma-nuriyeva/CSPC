import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.datasets import load_wine
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline

os.makedirs("results", exist_ok=True)

# ==========================================
# B1. Load and hide the labels
# ==========================================
print("=== B1. LOAD WINE DATASET ===")
wine = load_wine(as_frame=True)
X = wine.data
cultivar = wine.target

print("Shape:", X.shape)
print("\nSummary statistics (ranges & std):")
desc = X.describe().T[["min", "max", "mean", "std"]]
desc["range"] = desc["max"] - desc["min"]
print(desc.sort_values("std", ascending=False).round(3))

# ==========================================
# B2. PCA on the raw data
# ==========================================
print("\n=== B2. PCA ON RAW DATA ===")
pca_raw = PCA()
pca_raw.fit(X)
print(f"Raw PC1 explained variance ratio: {pca_raw.explained_variance_ratio_[0]:.4f}")
loadings_raw_pc1 = pd.Series(pca_raw.components_[0], index=X.columns).sort_values(key=abs, ascending=False)
print("Raw PC1 Loadings (sorted by abs):\n", loadings_raw_pc1.round(4))

# ==========================================
# B3. Scale, then PCA again
# ==========================================
print("\n=== B3. SCALED PCA ===")
scaler = StandardScaler()
Z = scaler.fit_transform(X)

pca = PCA()
Z_pca = pca.fit_transform(Z)
evr = pca.explained_variance_ratio_
cum_evr = np.cumsum(evr)

for i, (r, c) in enumerate(zip(evr, cum_evr), 1):
    print(f"  PC{i:2d}: Variance = {r:.4f} | Cumulative = {c:.4f}")

n_90 = np.argmax(cum_evr >= 0.90) + 1
print(f"\nComponents needed for >=90% variance: {n_90}")
print(f"Variance kept by PC1-PC2 plane: {cum_evr[1]:.4f}")

loadings_df = pd.DataFrame({
    "PC1": pca.components_[0],
    "PC2": pca.components_[1]
}, index=X.columns)
print("\nScaled Loadings (sorted by PC1):")
print(loadings_df.reindex(loadings_df["PC1"].abs().sort_values(ascending=False).index).round(4))

# Scree plot & Uncoloured PC1-PC2 scatter
fig, axes = plt.subplots(1, 2, figsize=(13, 5))
comps = np.arange(1, len(evr) + 1)
axes[0].bar(comps, evr, alpha=0.7, color="steelblue", label="Individual")
axes[0].plot(comps, cum_evr, marker="o", color="darkorange", label="Cumulative")
axes[0].axhline(0.90, color="red", linestyle="--", label="90% threshold")
axes[0].set_xticks(comps)
axes[0].set_xlabel("Principal Component")
axes[0].set_ylabel("Explained Variance Ratio")
axes[0].set_title("Scree Plot (Scaled Wine Data)")
axes[0].legend()
axes[0].grid(True, linestyle="--", alpha=0.5)

axes[1].scatter(Z_pca[:, 0], Z_pca[:, 1], color="slategray", alpha=0.8, edgecolors="k")
axes[1].set_xlabel(f"PC1 ({evr[0]*100:.1f}%)")
axes[1].set_ylabel(f"PC2 ({evr[1]*100:.1f}%)")
axes[1].set_title("Wines on PC1-PC2 Plane (Unlabelled)")
axes[1].grid(True, linestyle="--", alpha=0.5)

plt.tight_layout()
plt.savefig("results/B3_pca_scree.png")
plt.close()

# ==========================================
# B4. K-Means
# ==========================================
print("\n=== B4. K-MEANS CLUSTERING ===")
inertias_init1 = []
for rs in range(8):
    km_test = KMeans(n_clusters=3, init="k-means++", n_init=1, random_state=rs).fit(Z)
    inertias_init1.append(round(km_test.inertia_, 2))
print("Inertia with k=3, n_init=1 across random_state 0..7:", inertias_init1)

ks = range(1, 11)
inertias_k = []
for k in ks:
    km_k = KMeans(n_clusters=k, init="k-means++", n_init=10, random_state=0).fit(Z)
    inertias_k.append(km_k.inertia_)

plt.figure(figsize=(7, 5))
plt.plot(ks, inertias_k, marker="o", color="teal")
plt.xticks(ks)
plt.xlabel("Number of clusters k")
plt.ylabel("Inertia (Within-cluster sum of squares)")
plt.title("K-Means Elbow Curve")
plt.grid(True, linestyle="--", alpha=0.5)
plt.tight_layout()
plt.savefig("results/B4_elbow.png")
plt.close()

# ==========================================
# B5. What are the clusters?
# ==========================================
print("\n=== B5. CLUSTER INTERPRETATION (k=3) ===")
km3 = KMeans(n_clusters=3, init="k-means++", n_init=10, random_state=0).fit(Z)
print("Cluster sizes:", np.bincount(km3.labels_))

centers_real = pd.DataFrame(scaler.inverse_transform(km3.cluster_centers_), columns=X.columns)
print("\nCluster centers in real units:")
print(centers_real.T.round(2))

plt.figure(figsize=(7, 5))
scatter = plt.scatter(Z_pca[:, 0], Z_pca[:, 1], c=km3.labels_, cmap="viridis", edgecolors="k", alpha=0.85)
plt.xlabel(f"PC1 ({evr[0]*100:.1f}%)")
plt.ylabel(f"PC2 ({evr[1]*100:.1f}%)")
plt.title("K-Means Clusters (k=3) on PC1-PC2 Plane")
plt.colorbar(scatter, label="Cluster ID")
plt.grid(True, linestyle="--", alpha=0.5)
plt.tight_layout()
plt.savefig("results/B5_clusters.png")
plt.close()

# ==========================================
# B6. The reveal
# ==========================================
print("\n=== B6. THE REVEAL (AGREEMENT WITH CULTIVARS) ===")
def get_agreement(labels):
    ct = pd.crosstab(cultivar, labels)
    return ct.max(axis=0).sum() / len(cultivar), ct

# (i) Scaled data
agr_scaled, ct_scaled = get_agreement(km3.labels_)
print("Crosstab (Scaled K-Means vs True Cultivar):\n", ct_scaled)

# (ii) Raw unscaled data
km_raw = KMeans(n_clusters=3, init="k-means++", n_init=10, random_state=0).fit(X)
agr_raw, _ = get_agreement(km_raw.labels_)

# (iii) First 2 PCs of scaled data
km_pc2 = KMeans(n_clusters=3, init="k-means++", n_init=10, random_state=0).fit(Z_pca[:, :2])
agr_pc2, _ = get_agreement(km_pc2.labels_)

df_agr = pd.DataFrame({
    "Method": ["Scaled (13 features)", "Raw Unscaled (13 features)", "Scaled PCA (PC1-PC2 only)"],
    "Agreement_Score": [round(agr_scaled, 4), round(agr_raw, 4), round(agr_pc2, 4)],
    "Correctly_Grouped": [int(round(agr_scaled*178)), int(round(agr_raw*178)), int(round(agr_pc2*178))]
})
print("\nAgreement Summary:")
print(df_agr.to_string(index=False))
df_agr.to_csv("results/B_agreement.csv", index=False)

# ==========================================
# BONUS: What do labels buy you?
# ==========================================
print("\n=== BONUS: SUPERVISED VS UNSUPERVISED ===")
Xw_tr, Xw_te, yw_tr, yw_te = train_test_split(X, cultivar, test_size=0.25, random_state=42, stratify=cultivar)

pipe_full = make_pipeline(StandardScaler(), KNeighborsClassifier(5)).fit(Xw_tr, yw_tr)
pipe_pca2 = make_pipeline(StandardScaler(), PCA(n_components=2), KNeighborsClassifier(5)).fit(Xw_tr, yw_tr)

print(f"Supervised KNN (13 scaled features) Test Accuracy: {pipe_full.score(Xw_te, yw_te):.4f}")
print(f"Supervised KNN (PC1-PC2 only)       Test Accuracy: {pipe_pca2.score(Xw_te, yw_te):.4f}")
