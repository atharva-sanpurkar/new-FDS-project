from flask import Flask, request, jsonify, render_template
import joblib
import pandas as pd

app = Flask(__name__)

# Load model and feature columns
try:
    model = joblib.load("loan_model.pkl")
    model_columns = joblib.load("columns.pkl")
    print("Model and columns loaded successfully.")
except FileNotFoundError:
    print("Warning: 'loan_model.pkl' or 'columns.pkl' not found.")
    model = None
    model_columns = None

def run_rule_based_checks(input_data):
    """
    Run rule-based checks that override ML prediction.
    Returns (is_rejected: bool, explanations: list)
    """
    is_rejected = False
    explanations = []

    # Rules that trigger automatic rejection
    if input_data['dti'] > 50:
        is_rejected = True
    if input_data['annual_inc'] < 10000:
        is_rejected = True
    if input_data['loan_amnt'] > 80000 and input_data['annual_inc'] < 20000:
        is_rejected = True

    # Generate explanations based on conditions
    if input_data['dti'] > 50:
        explanations.append("Very high debt-to-income ratio")
    if input_data['annual_inc'] < 20000:
        explanations.append("Low annual income")
    if input_data['loan_amnt'] > 50000:
        explanations.append("Large loan amount")

    return is_rejected, explanations

def get_ml_prediction(input_data):
    """ Runs the input data through the trained machine learning model. """
    df = pd.DataFrame([input_data])
    categorical_columns = ['emp_length', 'home_ownership', 'purpose']
    df_encoded = pd.get_dummies(df, columns=categorical_columns)
    
    # Ensure columns match exactly with model schema
    df_final = df_encoded.reindex(columns=model_columns, fill_value=0)

    probs = model.predict_proba(df_final)[0]
    risk_probability = probs[1] if len(probs) > 1 else 0
    return float(risk_probability)

def evaluate_decision(risk_probability, is_force_rejected):
    """ Evaluates the final decision given ML probability and rule overrides. """
    if is_force_rejected:
        return "Rejected \uD83D\uDEA8", "High Risk", risk_probability

    if risk_probability < 0.25:
        return "Approved \u2705", "Low Risk", risk_probability
    elif 0.25 <= risk_probability <= 0.5:
        return "Review \u26A0\uFE0F", "Medium Risk", risk_probability
    else:
        return "Rejected \uD83D\uDEA8", "High Risk", risk_probability

@app.route("/")
def index():
    # Renders our modernized startup UI
    return render_template("index.html")

@app.route("/predict", methods=["POST"])
def predict():
    if not model or not model_columns:
        return jsonify({"error": "Model not found on the server."}), 500

    try:
        data = request.json if request.is_json else request.form

        # Extract numeric and string features securely
        input_data = {
            'loan_amnt': float(data.get('loan_amnt', 0)),
            'int_rate': float(data.get('int_rate', 0)),
            'annual_inc': float(data.get('annual_inc', 0)),
            'dti': float(data.get('dti', 0)),
            'emp_length': str(data.get('emp_length', '')),
            'home_ownership': str(data.get('home_ownership', '')),
            'purpose': str(data.get('purpose', ''))
        }

        # 1. Check strict rules
        is_force_rejected, explanations = run_rule_based_checks(input_data)

        # 2. Get ML Propensity 
        risk_probability = get_ml_prediction(input_data)
        
        # 3. Combine rules & ML for the final decision
        decision_text, risk_level, final_prob = evaluate_decision(risk_probability, is_force_rejected)

        return jsonify({
            "decision": decision_text,
            "risk_level": risk_level,
            "probability_pct": float(round(final_prob * 100, 2)),
            "reasons": explanations
        })

    except Exception as e:
        return jsonify({"error": str(e)}), 400

if __name__ == "__main__":
    app.run(debug=True)
