import pandas as pd
import joblib
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

# Load the test dataset
test_df = pd.read_csv("test.csv")

# Clean column names (remove extra spaces)
test_df.columns = test_df.columns.str.strip()

print("✅ Cleaned test dataset columns:", test_df.columns.tolist())

# Drop unwanted columns if they exist
drop_cols = ["Unnamed: 0"]
for col in drop_cols:
    if col in test_df.columns:
        test_df = test_df.drop(col, axis=1)

# Split into features (X) and label (y)
X_test = test_df.drop("Label", axis=1)
y_test = test_df["Label"]

# Load the trained RandomForest model
model = joblib.load("nids_randomforest_model.pkl")

# Make predictions
y_pred = model.predict(X_test)

# Evaluate the model
print("\n✅ Model Testing Results:")
print("Accuracy:", accuracy_score(y_test, y_pred))
print("\nClassification Report:\n", classification_report(y_test, y_pred))
print("\nConfusion Matrix:\n", confusion_matrix(y_test, y_pred))
