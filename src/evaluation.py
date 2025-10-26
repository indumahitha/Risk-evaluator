from sklearn.metrics import confusion_matrix
import numpy as np

def compute_risk_score(predictions, probabilities=None):
    """
    Compute risk scores based on predictions.

    Risk levels: 0 (Low), 1 (Medium), 2 (High)
    """
    risk_scores = []
    for pred in predictions:
        if pred == 0:
            risk_scores.append('Low')
        elif pred == 1:
            risk_scores.append('Medium')
        else:
            risk_scores.append('High')
    return risk_scores

def get_confusion_matrix(y_true, y_pred):
    """
    Compute confusion matrix.
    """
    cm = confusion_matrix(y_true, y_pred)
    return cm

if __name__ == "__main__":
    from preprocessing import load_and_preprocess_data
    from model import train_risk_model, evaluate_model
    X_train, X_test, y_train, y_test, _ = load_and_preprocess_data()
    model = train_risk_model(X_train, y_train)
    accuracy, report, predictions = evaluate_model(model, X_test, y_test)
    risk_scores = compute_risk_score(predictions)
    cm = get_confusion_matrix(y_test, predictions)
    print("Sample Risk Outputs:")
    for i in range(10):
        print(f"Sample {i+1}: Predicted Risk - {risk_scores[i]}")
    print("Confusion Matrix:")
    print(cm)
