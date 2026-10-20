import pandas as pd
import matplotlib.pyplot as plt
from scipy import stats

# 1. Load data
df = pd.read_csv('heart.csv')
print("Dataset shape:", df.shape)
print("\nFirst 5 rows:")
print(df.head())

# Select continuous variables
cols = ['age', 'chol', 'trestbps', 'thalach']
print("\nSummary statistics:")
print(df[cols].describe())

# 2. Visualise distributions
fig, axes = plt.subplots(2, 2, figsize=(12, 8))
axes = axes.flatten()

for i, col in enumerate(cols):
    axes[i].hist(df[col].dropna(), bins=15, color='skyblue', edgecolor='black', alpha=0.7)
    axes[i].set_title(f'Distribution of {col}')
    axes[i].set_xlabel(col)
    axes[i].set_ylabel('Frequency')
    axes[i].grid(True, linestyle='--', alpha=0.5)

plt.tight_layout()
plt.savefig('distributions.png')
print("\nHistograms saved to distributions.png")

# 3. Normality test (Shapiro-Wilk)
print("\n--- Normality Test (Shapiro-Wilk) ---")
for col in cols:
    stat, p_value = stats.shapiro(df[col].dropna())
    is_normal = "Yes" if p_value > 0.05 else "No"
    print(f"{col:10s} | W-stat = {stat:.4f} | p-value = {p_value:.4e} | Normal (alpha=0.05)? {is_normal}")
