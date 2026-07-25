import json
import os

def create_notebook(filename, cells):
    nb = {
        "cells": cells,
        "metadata": {
            "kernelspec": {
                "display_name": "Python 3",
                "language": "python",
                "name": "python3"
            },
            "language_info": {
                "name": "python",
                "version": "3.9"
            }
        },
        "nbformat": 4,
        "nbformat_minor": 4
    }
    with open(filename, 'w') as f:
        json.dump(nb, f, indent=1)

def main():
    os.makedirs('notebooks', exist_ok=True)
    
    # 01_eda.ipynb
    create_notebook('notebooks/01_eda.ipynb', [
        {"cell_type": "markdown", "metadata": {}, "source": ["# Phase 1: Exploratory Data Analysis (EDA)\n", "## Missing Data Imputation Strategy\n", "| Feature | Missingness | Imputation Strategy |\n", "| --- | --- | --- |\n", "| BMI | < 5% | Median |\n", "| Smoking | > 5% | Category 'Unknown' |\n", "| Labs | Variable | Carry forward (LOCF) or Normal Baseline |"]},
        {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": ["import pandas as pd\n", "import matplotlib.pyplot as plt\n", "import seaborn as sns\n", "\n", "# Load synthetic data\n", "patients = pd.read_csv('../data/patients.csv')\n", "admissions = pd.read_csv('../data/admissions.csv')\n", "print(patients.head())"]}
    ])
    
    # 02_feature_engineering.ipynb
    create_notebook('notebooks/02_feature_engineering.ipynb', [
        {"cell_type": "markdown", "metadata": {}, "source": ["# Phase 2: Feature Engineering\n", "Testing the `feature_builder.py` logic."]},
        {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": ["import sys\n", "sys.path.append('../src')\n", "from data_processor import build_analytical_dataset\n", "from feature_builder import engineer_features\n", "\n", "df, diag, labs = build_analytical_dataset('../data/patients.csv', '../data/admissions.csv', '../data/diagnoses.csv', '../data/labs.csv')\n", "features = engineer_features(df, diag, labs)\n", "print(features.head())"]}
    ])
    
    # 03_modeling_and_fairness.ipynb
    create_notebook('notebooks/03_modeling_and_fairness.ipynb', [
        {"cell_type": "markdown", "metadata": {}, "source": ["# Phase 3 & 4: Modeling, Calibration, and Fairness\n", "This notebook runs the advanced model, handles class imbalance, plots calibration curve, and computes SHAP and fairness metrics."]},
        {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": ["import sys\n", "sys.path.append('../src')\n", "import run_pipeline\n", "\n", "# Run the entire pipeline\n", "run_pipeline.main()"]}
    ])
    
    print("Notebooks created.")

if __name__ == '__main__':
    main()
