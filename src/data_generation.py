import pandas as pd
import numpy as np
from sklearn.datasets import make_classification

def generate_cps_data(n_samples=1000, n_features=5, n_classes=3, random_state=42):
    """
    Generate synthetic data for Cyber-Physical Systems risk evaluation.

    Features:
    - sensor_temp: Temperature sensor reading (0-100)
    - network_latency: Network latency in ms (0-500)
    - actuator_status: Actuator status (0-1, binary)
    - cyber_threat_level: Simulated cyber threat level (0-10)
    - physical_vibration: Physical vibration level (0-100)

    Labels:
    - Risk levels: 0 (Low), 1 (Medium), 2 (High)
    """
    # Generate features
    X, y = make_classification(
        n_samples=n_samples,
        n_features=n_features,
        n_informative=4,
        n_redundant=1,
        n_classes=n_classes,
        random_state=random_state
    )

    # Scale features to realistic ranges
    X[:, 0] = np.interp(X[:, 0], (X[:, 0].min(), X[:, 0].max()), (0, 100))  # sensor_temp
    X[:, 1] = np.interp(X[:, 1], (X[:, 1].min(), X[:, 1].max()), (0, 500))  # network_latency
    X[:, 2] = np.round(np.interp(X[:, 2], (X[:, 2].min(), X[:, 2].max()), (0, 1)))  # actuator_status
    X[:, 3] = np.interp(X[:, 3], (X[:, 3].min(), X[:, 3].max()), (0, 10))  # cyber_threat_level
    X[:, 4] = np.interp(X[:, 4], (X[:, 4].min(), X[:, 4].max()), (0, 100))  # physical_vibration

    # Create DataFrame
    feature_names = ['sensor_temp', 'network_latency', 'actuator_status', 'cyber_threat_level', 'physical_vibration']
    df = pd.DataFrame(X, columns=feature_names)
    df['risk_level'] = y

    return df

if __name__ == "__main__":
    data = generate_cps_data()
    data.to_csv('data/cps_data.csv', index=False)
    print("Synthetic CPS data generated and saved to data/cps_data.csv")
