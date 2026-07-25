# Repredict: Hospital Readmissions Pipeline & Dashboard

This project implements an end-to-end machine learning pipeline to predict 30-day hospital readmissions and a Streamlit clinical decision support dashboard, matching the rigorous requirements of a clinical data science task.

## Quick Start

### 1. Environment Setup & Data Generation
This project relies on synthetic data to avoid HIPAA constraints. Generate the data and train the model using:
```bash
# Create a virtual environment
python -m venv venv
source venv/bin/activate

# Install dependencies
pip install -r requirements.txt

# Generate synthetic EHR data (patients, admissions, diagnoses, labs)
python src/generate_synthetic_data.py

# Run the complete pipeline (Feature Engineering, Modeling, Calibration, Fairness)
# This will save model artifacts to `dashboard/models/`
python src/run_pipeline.py
```

### 2. Run Dashboard Locally
```bash
streamlit run dashboard/app.py
```

### 3. Run with Docker Compose
```bash
docker-compose up --build
```
Access the dashboard at `http://localhost:8501`.

## Project Structure
- `data/`: Contains raw and processed synthetic data.
- `notebooks/`: Jupyter notebooks for EDA, Feature Engineering, and Modeling.
- `src/`: Reusable Python modules (`data_processor.py`, `feature_builder.py`, `model_trainer.py`, `fairness_audit.py`).
- `dashboard/`: Streamlit application (`app.py`) and intervention logic (`interventions.json`).
- `reports/`: PDF deliverables detailing Clinical Validation and Executive Summaries.
