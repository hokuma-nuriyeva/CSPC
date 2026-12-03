import os
from ucimlrepo import fetch_ucirepo

# Загружаем датасет Concrete Compressive Strength (id=165)
concrete = fetch_ucirepo(id=165)

print("--- METADATA ---")
print(concrete.metadata)
print("\n--- VARIABLES ---")
print(concrete.variables)

X = concrete.data.features.copy()
y = concrete.data.targets.iloc[:, 0].rename("strength")

# Переименовываем колонки по порядку из variables
X.columns = [
    "cement", "slag", "ash", "water", "superplastic",
    "coarse_agg", "fine_agg", "age"
]

os.makedirs("data", exist_ok=True)
df = X.assign(strength=y)
df.to_csv("data/concrete.csv", index=False)
print("\nSaved cleaned column names to data/concrete.csv. Shape:", df.shape)
