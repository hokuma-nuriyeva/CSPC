import pandas as pd

df = pd.read_csv("results/events.csv")
lines = ["=== Earthquake Summary ==="]
for _, r in df.iterrows():
    lines.append(f"{r['record']}: t_P={r['t_P']}s, t_S={r['t_S']}s, R={r['R_km']} km, PGV={r['PGV_cm_s']} cm/s, M={r['M']}")

closest = df.loc[df["R_km"].idxmin()]
strongest = df.loc[df["M"].idxmax()]
lines.append(f"Closer: {closest['record']} ({closest['R_km']} km) | Stronger: {strongest['record']} (M={strongest['M']})")

text = "\n".join(lines) + "\n"
with open("results/report.txt", "w") as f:
    f.write(text)
print(text)