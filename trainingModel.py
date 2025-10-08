import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, accuracy_score, confusion_matrix
import joblib

# Load training and testing data
train_df = pd.read_csv("train.csv")
test_df = pd.read_csv("test.csv")

# Clean column names
train_df.columns = train_df.columns.str.strip()
test_df.columns = test_df.columns.str.strip()

# Drop useless index-like columns
for col in ["Unnamed: 0", "id", "ID"]:
    if col in train_df.columns:
        train_df = train_df.drop(col, axis=1)
    if col in test_df.columns:
        test_df = test_df.drop(col, axis=1)

# Detect target column
possible_labels = ["Label", "label", "Attack", "Class", "Target", "Category"]
target_col = None
for col in possible_labels:
    if col in train_df.columns:
        target_col = col
        break

if target_col is None:
    raise ValueError("❌ No valid target column found! Please rename your label column to 'Label'.")

print(f"✅ Using '{target_col}' as the target column.")

# Features & labels
X_train = train_df.drop(target_col, axis=1)
y_train = train_df[target_col]

X_test = test_df.drop(target_col, axis=1)
y_test = test_df[target_col]

# OPTIONAL: Downsample training data (uncomment if memory still crashes)
# train_sample = 500000  # adjust based on RAM
# if len(X_train) > train_sample:
#     X_train = X_train.sample(train_sample, random_state=42)
#     y_train = y_train.loc[X_train.index]

# Initialize Random Forest with lighter settings
rf = RandomForestClassifier(
    n_estimators=50,     # reduce trees (100 → 50)
    max_depth=15,        # limit depth to save memory
    random_state=42,
    n_jobs=1             # use single core to avoid memory duplication
)

print("🚀 Training the model...")
rf.fit(X_train, y_train)

# Predictions
y_pred = rf.predict(X_test)

# Evaluation
print("\n✅ Model Evaluation:")
print("Accuracy:", accuracy_score(y_test, y_pred))
print("\nClassification Report:\n", classification_report(y_test, y_pred))
print("\nConfusion Matrix:\n", confusion_matrix(y_test, y_pred))

# Save model
joblib.dump(rf, "nids_randomforest_model.pkl")
print("\n💾 Model saved as nids_randomforest_model.pkl")
