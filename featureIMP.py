import pandas as pd
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split

# -----------------------------
# Load a subset of your dataset safely
# -----------------------------
subset_rows = 200000  # load first 200k rows
df = pd.read_csv("cicids2019_reduced.csv", nrows=subset_rows, low_memory=False)

# -----------------------------
# Strip spaces from column names
# -----------------------------
df.columns = df.columns.str.strip()

# -----------------------------
# Define features and target
# -----------------------------
target_column = "Label"
X = df.drop(target_column, axis=1)
y = df[target_column]

# Convert all features to numeric and fill NaNs
X = X.apply(pd.to_numeric, errors='coerce').fillna(0)

# -----------------------------
# Split dataset
# -----------------------------
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# -----------------------------
# Train Random Forest
# -----------------------------
model = RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1)
model.fit(X_train, y_train)

# -----------------------------
# Get feature importances
# -----------------------------
importances = model.feature_importances_
features = X.columns

fi_df = pd.DataFrame({"Feature": features, "Importance": importances})
fi_df = fi_df.sort_values(by="Importance", ascending=False)

# -----------------------------
# Plot top 20 feature importances
# -----------------------------
plt.figure(figsize=(10, 6))
plt.barh(fi_df["Feature"][:20], fi_df["Importance"][:20])
plt.gca().invert_yaxis()
plt.title("Top 20 Feature Importances")
plt.xlabel("Importance")
plt.ylabel("Feature")
plt.show()
