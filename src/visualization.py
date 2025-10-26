import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix

def plot_confusion_matrix(cm, labels=['Low', 'Medium', 'High']):
    """
    Plot confusion matrix using seaborn.
    """
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=labels, yticklabels=labels)
    plt.title('Confusion Matrix for Risk Evaluation')
    plt.xlabel('Predicted')
    plt.ylabel('Actual')
    plt.savefig('reports/confusion_matrix.png')
    # plt.show()  # Comment out to avoid blocking

def plot_risk_distribution(predictions):
    """
    Plot distribution of predicted risk levels.
    """
    risk_counts = {'Low': 0, 'Medium': 0, 'High': 0}
    for pred in predictions:
        if pred == 0:
            risk_counts['Low'] += 1
        elif pred == 1:
            risk_counts['Medium'] += 1
        else:
            risk_counts['High'] += 1

    plt.figure(figsize=(8, 6))
    plt.bar(risk_counts.keys(), risk_counts.values(), color=['green', 'yellow', 'red'])
    plt.title('Distribution of Predicted Risk Levels')
    plt.xlabel('Risk Level')
    plt.ylabel('Count')
    plt.savefig('reports/risk_distribution.png')
    # plt.show()  # Comment out to avoid blocking

if __name__ == "__main__":
    from preprocessing import load_and_preprocess_data
    from model import train_risk_model, evaluate_model
    from evaluation import get_confusion_matrix
    X_train, X_test, y_train, y_test, _ = load_and_preprocess_data()
    model = train_risk_model(X_train, y_train)
    accuracy, report, predictions = evaluate_model(model, X_test, y_test)
    cm = get_confusion_matrix(y_test, predictions)
    plot_confusion_matrix(cm)
    plot_risk_distribution(predictions)
