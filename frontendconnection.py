import pandas as pd
from flask import Flask, request, jsonify
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
import joblib
from flask_cors import CORS

app = Flask(__name__)
# Allow all origins so frontend can call API from any URL
CORS(app, resources={r"/*": {"origins": "*"}})

# Load trained model
try:
    model = joblib.load("nids_randomforest_model.pkl")
except Exception as e:
    raise RuntimeError(f"Could not load model: {e}")

@app.route('/')
def home():
    return jsonify({"message": "Backend is running. Use POST /upload with a CSV file."})

@app.route('/upload', methods=['POST'])
def upload_file():
    if 'file' not in request.files:
        return jsonify({"error": "No file part in request"}), 400

    file = request.files['file']
    if file.filename == '':
        return jsonify({"error": "No file selected"}), 400

    try:
        # Read CSV
        df = pd.read_csv(file)

        # Drop any unnamed index columns (like Unnamed: 0)
        df = df.loc[:, ~df.columns.str.contains('^Unnamed')]

        # Check if CSV has at least one feature + label column
        if df.shape[1] < 2:
            return jsonify({"error": "CSV must have at least one feature column + label column"}), 400

        # Last column = label
        X = df.iloc[:, :-1]
        y_true = df.iloc[:, -1]

        # Predict
        y_pred = model.predict(X)

        # Metrics
        metrics = {
            "accuracy": round(accuracy_score(y_true, y_pred), 4),
            "precision": round(precision_score(y_true, y_pred, average="weighted", zero_division=0), 4),
            "recall": round(recall_score(y_true, y_pred, average="weighted", zero_division=0), 4),
            "f1": round(f1_score(y_true, y_pred, average="weighted", zero_division=0), 4)
        }

        return jsonify(metrics)

    except Exception as e:
        return jsonify({"error": str(e)}), 500


if __name__ == '__main__':
    # Listen on all interfaces to allow frontend connections
    app.run(debug=True, host='0.0.0.0', port=5000)
