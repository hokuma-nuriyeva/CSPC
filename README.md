# CSPC - Computer Science for Physics and Chemistry

My coursework repository. Each practical is under PW<n>/Lab <X>/.

## Setup
Create the environment for a given lab:
    conda env create -f PW<n>/Lab<X>/environment.yml
    conda activate cspc

---

## PW1 --- Lab A: Reproducible Foundations

**What I built:**
- Radioactive decay simulation with NumPy and pure-Python loop implementations, along with pytest test suites.

**Speed comparison (loop vs NumPy):**
- loop : 0.0849 s
- numpy : 0.0000 s
- speed-up: 2053.28 x faster

**Tests:** all passing? yes

**Conclusion:**
- Successfully configured a reproducible Conda environment and Git repository. Built tests to verify physical decay laws and optimized performance using NumPy vectorization.

---

## PW1 --- Lab B: Data, Plotting, and Automation

**What I built:**
- Data analysis script (`plot.py`) comparing observed decay data against the analytical model $N_0 e^{-\lambda t}$.
- Automated build pipeline using Snakemake.

**Data & Model Agreement:**
- The observed data points closely match the exponential analytical curve with $\lambda = 0.3$.

**Snakemake Pipeline:**
- Automatically tracks timestamps of inputs (`decay_observed.csv`, `plot.py`) and rebuilds `figure.png` only when source files change.

---

## PW2 --- Lab A: Motion from Tracking Data

**Results:**
- Mean Acceleration: ~ -8.58 m/s² (close to theoretical -9.81 m/s²).
- Standard deviation of acceleration is high due to noise amplification.

**Why Acceleration is Noisy:**
- Numerical differentiation calculates small differences between neighboring points, which greatly magnifies random measurement noise present in the raw position data.

**Integrating Back:**
- Integrating noisy acceleration back to velocity and position suppresses the noise because integration accumulates values and sums random errors, effectively averaging them out.
- The recovered position matches the original position within less than a meter.

---

## PW2 --- Lab A: Motion from Tracking Data

**Results & Analysis:**
- Mean Acceleration: ~ -8.58 m/s² (closely matching theoretical $g \approx -9.81$ m/s²).
- Standard deviation of acceleration is high due to noise amplification.

**Why Acceleration is Noisy:**
- Numerical differentiation compares nearby position measurements, which greatly magnifies random noise. Differentiating twice (from position to acceleration) severely amplifies measurement errors.

**Integrating Back:**
- Integration suppresses noise because it accumulates values step-by-step, naturally canceling out random errors. The reconstructed position matched the original data within less than a meter.

**Bonus (2D Trajectory):**
- Analyzed 2D plane motion from `trajectory.csv` using $v_x = \frac{dx}{dt}$ and $v_y = \frac{dy}{dt}$.
- Computed total speed $s = \sqrt{v_x^2 + v_y^2}$ over time and plotted the spatial trajectory.

---

## PW3 --- Data, Distributions, Testing, and Causation

### Session 1: Normality & Distribution Analysis
- **Normality Verdicts:** Shapiro-Wilk tests for `age` (p=0.0061), `chol` (p<0.0001), `trestbps` (p<0.0001), and `thalach` (p<0.0001) all yielded p-values < 0.05.
- **Reasoning:** None of the key continuous variables follow a strict normal distribution, which guided our choice toward non-parametric testing methods in Session 2.

### Session 2: Statistical Inference & Causation Analysis
- **Heart-rate Comparison (Task 4):** A Mann-Whitney U test showed a statistically significant difference in max heart rate (`thalach`) between healthy patients (~158 bpm) and heart disease patients (~139 bpm) with p < 0.0001. Healthy individuals reach significantly higher max heart rates.
- **Age / Heart-rate Relationship (Task 5):** Moderate negative correlation (Pearson r = -0.398, Spearman rho = -0.398, p < 0.0001). Maximum heart rate predictably decreases with age.
- **Chemical Mystery (Tasks 6 & 7):**
  - *Naive Conclusion:* Naive pairwise correlations with `malignancy` suggested a strong link with Cadmium.
  - *Controlled Conclusion:* After controlling for the confounding variable (`pollution_index` restricted to 40–60), the correlation between Cadmium and Malignancy vanished, while Benzene retained a true, consistent direct association with malignancy.
  - *Mechanism:* `pollution_index` acted as a confounder that artificially inflated Cadmium's apparent effect in the naive analysis.

---

## PW4 --- Machine Learning: Supervised and Unsupervised

### Session A: Concrete Compressive Strength (Supervised Learning)

#### A1 & A2. Variables, Units & Data Cleaning
- **Dataset:** UCI Concrete Compressive Strength (Yeh, 1998), 1030 laboratory tests.
- **Variables & Units:**
  - `cement`, `slag`, `ash`, `water`, `superplastic`, `coarse_agg`, `fine_agg`: all measured in $\text{kg/m}^3$.
  - `age`: curing time measured in $\text{days}$.
  - `strength` (target): compressive strength measured in $\text{MPa}$.
- **Cleaning & Scaling:** 0 missing values and 25 exact duplicate rows were found and removed (`1005` unique rows remaining). Keeping duplicates would cause **data leakage** if one copy lands in the training set and its identical twin lands in the test set, artificially inflating test scores. Numerical scales differ vastly (`coarse_agg` ~1000 $\text{kg/m}^3$ vs `superplastic` ~0–32 $\text{kg/m}^3$), requiring feature scaling for distance-based and polynomial models.
- **Relationships:** Strength increases strongly with `cement` content and rises rapidly during the first 28 days of `age` before plateauing logarithmically.

#### A4. Linear Regression
- **Fitted Equation:**
  $$\text{strength} = -23.16 + 0.1167\,\text{cement} + 0.0981\,\text{slag} + 0.0846\,\text{ash} - 0.1314\,\text{water} + 0.3315\,\text{superplastic} + 0.0155\,\text{coarse\_agg} + 0.0206\,\text{fine\_agg} + 0.1106\,\text{age}$$
  *(Coefficients in $\text{MPa}/(\text{kg/m}^3)$ for ingredients, and $\text{MPa/day}$ for age).*
- **Metrics:** Train RMSE $\approx 10.45\text{ MPa}$, Test RMSE $\approx 10.27\text{ MPa}$, Test MAE $\approx 8.15\text{ MPa}$, Train $R^2 \approx 0.604$, Train Adjusted $R^2 \approx 0.600$, Test $R^2 \approx 0.580$.
- **Residual Analysis:** Plotting test residuals against `log(age)` shows a systematic curved (non-random) pattern: positive residuals at intermediate ages (~28 days) and negative residuals at very early (1–3 days) and very late (365 days) ages. A systematic pattern proves the linear model is **misspecified** and fails to capture the non-linear hydration kinetics of concrete.

#### A5. Polynomial Regression
- **Degree Comparison:**
  - Degree 1 ($p=8$): Test $R^2 \approx 0.580$ (underfitting).
  - Degree 2 ($p=44$): Test $R^2 \approx 0.779$, Test RMSE $\approx 7.45\text{ MPa}$ (**best balance** of bias and variance).
  - Degree 3 ($p=164$): Test $R^2 \approx 0.858$, Test RMSE $\approx 5.97\text{ MPa}$ (strong fit, though high feature count).
  - Degree 4 ($p=494$): With $p=494$ features approaching the $n=804$ training rows, the model severely **overfits** (Train $R^2 \to 0.98+$, while Test RMSE explodes and Test $R^2$ collapses). Adjusted $R^2$ penalizes extra features on the training set, so it alone does **not** protect against extreme overfitting when $p$ approaches $n$—only validation/test evaluation reveals the collapse.

#### A6 & A7. Classification (`strength >= 40 MPa`), Thresholds & Safety
- **KNN Sweep ($K \in \{1,3,5,7,15,25,51,101\}$):** $K=1$ overfits (Train Acc = 1.00); large $K \ge 51$ underfits. $K=7$ provides optimal generalization (~86.6% test accuracy). Removing `StandardScaler` drops KNN accuracy drastically because large-scale features (`coarse_agg`, `fine_agg`) dominate Euclidean distances. Across 5 random splits (`random_state=0..4`), accuracy varies by ~4–5%, showing that small 1–2% differences between adjacent $K$ values are within random split noise.
- **Decision Tree Sweep:** Unlimited depth (`None`) reaches 100% train accuracy (~84% test), showing overfitting. `max_depth=5` is chosen because it keeps test accuracy high (~82–84%) while remaining human-readable. The root split tests `cement` (or `age`), which makes direct physical sense as the primary drivers of early/high strength.
- **Construction Site Safety & Thresholds:** On a construction site, a **False Positive (FP)**—predicting a weak mix reaches 40 MPa when it actually does not—is catastrophic (structural failure). **Precision** controls FP. Raising the probability threshold on KNN from `0.5` to `0.9` boosts Precision from `0.7826` to `0.9474` (reducing FP from 15 to 1), at the cost of lower Recall (`0.2500`, rejecting many good batches as False Negatives).

#### A8 & Bonus. Feature Importance & Domain Physics
- **Importance Comparison:** Raw LR coefficients cannot be compared directly due to different units; `StandardScaler` puts them on a per-SD scale, revealing `cement` (+12.12 MPa/SD), `slag` (+8.44), `age` (+6.89), `ash` (+5.44), and `water` (-2.83) as the strongest linear drivers. Decision Tree and Permutation Importance agree that `cement`, `age`, `superplastic`, and `water` are the most critical features—aligning with civil engineering principles (water-to-cement ratio and curing age). However, observational feature importance measures predictive association, **not** guaranteed causal intervention (similar to PW3).
- **Physics Bonus:** Replacing `age` with `log(age)` and `water` with the water-to-binder ratio $w/b = \text{water}/(\text{cement}+\text{slag}+\text{ash})$ raises plain linear regression Test $R^2$ from `0.580
git checkout -- README.md

cat << 'EOF' > write_pw4_readme.py
text = """
---

## PW4 --- Machine Learning: Supervised and Unsupervised

### Session A: Concrete Compressive Strength (Supervised Learning)
- **Variables & Units:** `cement`, `slag`, `ash`, `water`, `superplastic`, `coarse_agg`, `fine_agg` (kg/m^3); `age` (days); target `strength` (MPa).
- **Cleaning & Scaling:** 0 missing values, 25 duplicate rows removed (1005 unique rows kept to prevent train/test data leakage). Feature scales vary widely (`coarse_agg` ~1000 vs `superplastic` ~0–32), requiring `StandardScaler` for KNN and polynomials.
- **Linear Regression:** Test RMSE = 10.27 MPa, Test MAE = 8.15 MPa, Train R2 = 0.604, Adj R2 = 0.600, Test R2 = 0.580. Residuals vs `log(age)` show a curved systematic pattern, proving non-linearity.
- **Polynomial Regression:** Degree 1 (p=8, Test R2=0.580), Degree 2 (p=44, Test R2=0.779), Degree 3 (p=164, Test R2=0.858), Degree 4 (p=494, severe overfitting as p approaches n=804; Adjusted R2 on train alone does not prevent test collapse).
- **Classification (strength >= 40 MPa) & Thresholds:** Scaled KNN (K=7) reaches ~86.6% accuracy (unscaled drops sharply; 5-split spread ~4–5%). Decision Tree (max_depth=5) balances accuracy and interpretability, splitting first on `cement`/`age`. On a construction site, **False Positives (FP)** are dangerous; raising probability threshold from 0.5 to 0.9 increases Precision from 0.7826 to 0.9474 at the cost of lower Recall (0.2500).
- **Feature Importance & Physics Bonus:** Standardised LR, Tree, and Permutation importances agree that `cement`, `age`, `superplastic`, and `water` drive strength. Replacing `age` with `log(age)` and `water` with water-to-binder ratio `w/b` boosts plain Linear Regression Test R2 from 0.580 to **0.8064** with only 8 features.

### Session B: Wine Chemistry (Unsupervised Learning)
- **Raw vs Scaled PCA:** On raw data, `proline` (range 278–1680) dominates PC1 (99.81% variance). After `StandardScaler`, 8 components explain >=90% variance and PC1–PC2 explains 55.41% (separating phenolics/flavanoids vs acids, and color/alcohol/proline vs hue).
- **K-Means & Agreement:** `n_init=10` avoids poor local minima seen with `n_init=1`. Elbow curve clearly selects **k=3**. Without using labels, K-Means on scaled data (and on PC1–PC2) achieves **96.63%** agreement (172/178) with true cultivars, versus 70.22% on raw unscaled data.
- **Snakemake Automation:** Reproduced via `snakemake --cores 1`. Second run reports nothing to be done; editing `sessionA.py` re-runs only `session_a` while skipping `fetch` and `session_b`.
"""

with open("README.md", "a") as f:
    f.write(text)
print("README.md updated successfully!")

---

## PW5 — Seismic Signal Analysis, Filtering & Magnitude Estimation

### Summary of Results (`PW5/results/events.csv`)
| Record | $t_P$ (s) | $t_S$ (s) | Epicentral Distance $R$ (km) | PGV (cm/s) | Local Magnitude $M$ |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `seismogram_A.csv` | 108.42 | 144.08 | 306.13 | 1.5105 | 6.66 |
| `seismogram_B.csv` | 84.25 | 102.43 | 156.07 | 0.5711 | 5.36 |

### Key Conclusions
* **Spectral Filtering (0.5–10 Hz):** Raw records contain strong low-frequency background microseism noise ($< 0.5\text{ Hz}$) and high-frequency instrument noise ($> 10\text{ Hz}$). Zeroing out frequencies outside $[0.5, 10]\text{ Hz}$ in the FFT domain isolates the earthquake body waves without phase distortion.
* **Phase Picking & Distance:** Using smoothed signal envelopes ($0.5\text{ s}$ moving window), P-waves are detected first on the vertical channel ($Z$), followed by higher-amplitude S-waves on the horizontal components ($H = \sqrt{N^2 + E^2}$). Event B occurred closer to the station ($156.07\text{ km}$ vs. $306.13\text{ km}$), whereas Event A was significantly stronger ($M = 6.66$ vs. $M = 5.36$).
* **Reproducible Pipeline:** Automated end-to-end via `PW5/Snakefile` (`analyse.py` $\rightarrow$ `events.csv` $\rightarrow$ `report.py` $\rightarrow$ `report.txt`).
