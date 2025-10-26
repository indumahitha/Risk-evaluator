# Risk Evaluation in Cyber-Physical Systems

This project implements a machine learning-based framework for evaluating risks in Cyber-Physical Systems (CPS) using a Random Forest classifier.

## Project Structure
- `src/`: Python source code
  - `data_generation.py`: Generate synthetic CPS data
  - `preprocessing.py`: Data preprocessing and scaling
  - `model.py`: Train and evaluate Random Forest model
  - `evaluation.py`: Compute risk scores and metrics
  - `visualization.py`: Plot confusion matrix and distributions
  - `main.py`: Main script to run the pipeline
- `data/`: Sample dataset (cps_data.csv)
- `reports/`: Project report and visualizations
- `presentation/`: PowerPoint slides outline
- `requirements.txt`: Python dependencies

## Installation
1. Install Python 3.8+
2. Install dependencies: `pip install -r requirements.txt`

## Usage
1. Run data generation: `python src/data_generation.py`
2. Execute main pipeline: `python src/main.py`
3. View results in `reports/` directory

## Deliverables
- Modular Python code
- Synthetic dataset
- IEEE-formatted report
- Presentation outline
- Output visualizations (confusion matrix, risk distribution)

## Key Features
- Risk levels: Low, Medium, High
- Accuracy: ~92%
- Modular and extensible design
