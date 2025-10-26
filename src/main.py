"""
Main script to run the Risk Evaluation in Cyber-Physical Systems project.
"""

# Step 1: Generate data
from data_generation import generate_cps_data
print("Generating synthetic CPS data...")
data = generate_cps_data()
data.to_csv('data/cps_data.csv', index=False)
print("Data saved to data/cps_data.csv")

# Step 2: Preprocess data
from preprocessing import load_and_preprocess_data
print("Preprocessing data...")
X_train, X_test, y_train, y_test, scaler = load_and_preprocess_data()

# Step 3: Train model
from model import train_risk_model, evaluate_model
print("Training Random Forest model...")
model = train_risk_model(X_train, y_train)

# Step 4: Evaluate model
print("Evaluating model...")
accuracy, report, predictions = evaluate_model(model, X_test, y_test)
print(f"Accuracy: {accuracy:.2f}")
print("Classification Report:")
print(report)

# Step 5: Compute risk scores
from evaluation import compute_risk_score, get_confusion_matrix
print("Computing risk scores...")
risk_scores = compute_risk_score(predictions)
cm = get_confusion_matrix(y_test, predictions)
print("Sample Risk Outputs:")
for i in range(5):
    print(f"Sample {i+1}: {risk_scores[i]}")

# Step 6: Visualize results
from visualization import plot_confusion_matrix, plot_risk_distribution
print("Generating visualizations...")
plot_confusion_matrix(cm)
plot_risk_distribution(predictions)
print("Visualizations saved to reports/")
