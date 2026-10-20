import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from scipy import stats

# ==========================================
# DATASET 1: Heart Disease (Session 2)
# ==========================================
print("=== DATASET 1: HEART DISEASE ===")
df_heart = pd.read_csv('heart.csv')

# Task 4: Is the effect real? (thalach by target)
healthy = df_heart[df_heart['target'] == 0]['thalach'].dropna()
disease = df_heart[df_heart['target'] == 1]['thalach'].dropna()

# Mann-Whitney U test (since not strictly normal)
stat, p_val = stats.mannwhitneyu(healthy, disease)
print(f"\nTask 4: Mann-Whitney U Test for thalach by target:")
print(f"Healthy mean: {healthy.mean():.2f} +/- {healthy.std():.2f}")
print(f"Disease mean: {disease.mean():.2f} +/- {disease.std():.2f}")
print(f"U-statistic = {stat:.2f}, p-value = {p_val:.4e}")

# Plot bar with error bars
fig, axes = plt.subplots(1, 2, figsize=(12, 5))

means = [healthy.mean(), disease.mean()]
errors = [healthy.sem() * 1.96, disease.sem() * 1.96]  # 95% CI
axes[0].bar(['Healthy (0)', 'Disease (1)'], means, yerr=errors, capsize=5, color=['mediumseagreen', 'crimson'], alpha=0.8)
axes[0].set_ylabel('Mean Max Heart Rate (thalach)')
axes[0].set_title('Thalach by Target (with 95% CI)')
axes[0].grid(axis='y', linestyle='--', alpha=0.7)

# Task 5: Age vs Thalach correlation
r_p, p_p = stats.pearsonr(df_heart['age'], df_heart['thalach'])
r_s, p_s = stats.spearmanr(df_heart['age'], df_heart['thalach'])
print(f"\nTask 5: Correlation between Age and Thalach:")
print(f"Pearson r = {r_p:.4f} (p = {p_p:.4e})")
print(f"Spearman rho = {r_s:.4f} (p = {p_s:.4e})")

axes[1].scatter(df_heart['age'], df_heart['thalach'], alpha=0.6, color='purple')
m, b = np.polyfit(df_heart['age'], df_heart['thalach'], 1)
axes[1].plot(df_heart['age'], m*df_heart['age'] + b, color='red', linewidth=2, label='Trend line')
axes[1].set_xlabel('Age')
axes[1].set_ylabel('Thalach (Max Heart Rate)')
axes[1].set_title('Age vs Thalach Correlation')
axes[1].grid(True, linestyle='--', alpha=0.5)
axes[1].legend()

plt.tight_layout()
plt.savefig('heart_conclusions.png')
print("Saved plot to heart_conclusions.png")

# ==========================================
# DATASET 2: Chemical Exposure Mystery
# ==========================================
print("\n=== DATASET 2: CHEMICAL EXPOSURE ===")
df_chem = pd.read_csv('chemicals_cancer.csv')

# Task 6: Naive Analysis
corr_b_naive = df_chem['benzene'].corr(df_chem['malignancy'])
corr_c_naive = df_chem['cadmium'].corr(df_chem['malignancy'])
print("\nTask 6: Naive Correlations with Malignancy:")
print(f"Benzene vs Malignancy: {corr_b_naive:.4f}")
print(f"Cadmium vs Malignancy: {corr_c_naive:.4f}")

# Task 7: Controlling for Confounding Variable (pollution_index / age)
# Subsetting data with controlled conditions
restricted = df_chem[(df_chem['pollution_index'] > 40) & (df_chem['pollution_index'] < 60)]
corr_b_ctrl = restricted['benzene'].corr(restricted['malignancy'])
corr_c_ctrl = restricted['cadmium'].corr(restricted['malignancy'])

print("\nTask 7: Controlled Correlations (restricted pollution index 40-60):")
print(f"Benzene vs Malignancy (Controlled): {corr_b_ctrl:.4f}")
print(f"Cadmium vs Malignancy (Controlled): {corr_c_ctrl:.4f}")

# Bonus: Category Balance / Shannon Entropy
prop = df_heart['target'].value_counts(normalize=True)
entropy = -np.sum(prop * np.log2(prop))
print(f"\nBonus: Target proportions:\n{prop.to_string()}")
print(f"Binary Entropy = {entropy:.4f} bits (1.0 = perfectly balanced)")

