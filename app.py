from flask import Flask, request, jsonify
import pandas as pd
import joblib

app = Flask(__name__)

# Load trained ML model
model = joblib.load("model/expense_model.pkl")


@app.route("/", methods=["GET"])
def home():
    return jsonify({"message": "Expense Analytics API is running"})


@app.route("/predict", methods=["POST"])
def predict():

    data = request.get_json()

    required_fields = ["Amount", "Expense_Type", "Payment_Mode", "Day_type"]

    if not data or not all(field in data for field in required_fields):
        return jsonify({"error": "Missing required fields"}), 400

    try:
        data["Amount"] = float(data["Amount"])
    except (ValueError, TypeError):
        return jsonify({"error": "Amount must be a number"}), 400

    input_data = pd.DataFrame([{
        "Amount": data["Amount"],
        "Expense_Type": data["Expense_Type"],
        "Payment_Mode": data["Payment_Mode"],
        "Day_type": data["Day_type"]
    }])

    prediction = int(model.predict(input_data)[0])

    result = "Normal Expense" if prediction == 1 else "Potential Anomaly"

    return jsonify({
        "Prediction": prediction,
        "Result": result
    })


if __name__ == "__main__":
    app.run(debug=True)