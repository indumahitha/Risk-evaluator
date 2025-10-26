from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report

def train_risk_model(X_train, y_train, random_state=42):
    """
    Train a Random Forest model for risk evaluation.

    Risk scoring using Random Forest classifier.
    """
    model = RandomForestClassifier(n_estimators=100, random_state=random_state)
    model.fit(X_train, y_train)
    return model

def predict_risk(model, X_test):
    """
    Predict risk levels using the trained model.
    """
    predictions = model.predict(X_test)
    return predictions

def evaluate_model(model, X_test, y_test):
    """
    Evaluate the model performance.
    """
    predictions = predict_risk(model, X_test)
    accuracy = accuracy_score(y_test, predictions)
    report = classification_report(y_test, predictions, target_names=['Low', 'Medium', 'High'])
    return accuracy, report, predictions

if __name__ == "__main__":
    from preprocessing import load_and_preprocess_data
    X_train, X_test, y_train, y_test, _ = load_and_preprocess_data()
    model = train_risk_model(X_train, y_train)
    accuracy, report, predictions = evaluate_model(model, X_test, y_test)
    print(f"Model Accuracy: {accuracy:.2f}")
    print("Classification Report:")
    print(report)
