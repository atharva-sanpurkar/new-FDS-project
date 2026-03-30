import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
import joblib

def load_and_preprocess_data(file_path):
    # 1. Load dataset
    print(f"Loading dataset from {file_path}...")
    df = pd.read_csv(file_path)

    # 2. Select specific columns
    columns_to_keep = [
        'loan_amnt', 'int_rate', 'annual_inc', 'dti', 
        'emp_length', 'home_ownership', 'purpose', 'loan_status'
    ]
    df = df[columns_to_keep]

    # 3. Clean data: Filter loan_status and map values
    print("Cleaning data...")
    df = df[df['loan_status'].isin(["Fully Paid", "Charged Off"])].copy()
    df['loan_status'] = df['loan_status'].map({"Charged Off": 1, "Fully Paid": 0})

    # 4. Clean interest rate: Remove '%' and convert to float
    # We check if it is of string type to support multiple re-runs cleanly
    if df['int_rate'].dtype == 'object':
        df['int_rate'] = df['int_rate'].str.replace('%', '').astype(float)

    # 5. Handle missing values
    df.dropna(inplace=True)

    # 6. Sample dataset: Randomly select 50,000 rows
    print(f"Sampling 50,000 rows (current size: {len(df)})...")
    if len(df) > 50000:
        df = df.sample(n=50000, random_state=42)
    else:
        print(f"Dataset has only {len(df)} rows, using all available data instead.")

    # 7. Encode categorical variables
    print("Encoding categorical variables...")
    categorical_columns = ['emp_length', 'home_ownership', 'purpose']
    df = pd.get_dummies(df, columns=categorical_columns, drop_first=True)

    return df

def train_and_evaluate_model(df):
    # 8. Split into X (features) and y (target)
    print("Splitting data into features and target...")
    X = df.drop('loan_status', axis=1)
    y = df['loan_status']
    
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

    # 9. Train RandomForestClassifier
    print("Training Random Forest Classifier...")
    model = RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1)
    model.fit(X_train, y_train)

    # 10. Evaluate model
    print("Evaluating model...")
    y_pred = model.predict(X_test)
    
    accuracy = accuracy_score(y_test, y_pred)
    precision = precision_score(y_test, y_pred)
    recall = recall_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred)
    
    print("\n--- Model Evaluation Metrics ---")
    print(f"Accuracy:  {accuracy:.4f}")
    print(f"Precision: {precision:.4f}")
    print(f"Recall:    {recall:.4f}")
    print(f"F1-score:  {f1:.4f}")
    print("--------------------------------\n")

    return model, X.columns

def main():
    file_path = "loan_sample.csv"
    
    try:
        df = load_and_preprocess_data(file_path)
    except FileNotFoundError:
        print(f"Error: The file '{file_path}' was not found. Please ensure it's in the same directory.")
        return
        
    model, features = train_and_evaluate_model(df)
    
    # 11. Save model and feature columns
    print("Saving model and features...")
    # Save the trained model
    joblib.dump(model, "loan_model.pkl")
    # Save the exact list of feature names used for training
    joblib.dump(list(features), "columns.pkl")
    
    print("Successfully saved 'loan_model.pkl' and 'columns.pkl'.")

if __name__ == "__main__":
    main()
