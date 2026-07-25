import streamlit as st
import pandas as pd
import numpy as np
import pickle
import json
import shap
import matplotlib.pyplot as plt
import os

# Ensure Streamlit uses full width
st.set_page_config(layout="wide", page_title="Clinical Decision Support Dashboard")

# Caching the model and explainer
@st.cache_resource
def load_models_and_data():
    base_dir = os.path.dirname(os.path.abspath(__file__))
    model_path = os.path.join(base_dir, 'models', 'model.pkl')
    imputer_path = os.path.join(base_dir, 'models', 'imputer.pkl')
    features_path = os.path.join(base_dir, 'models', 'features.pkl')
    
    with open(model_path, 'rb') as f:
        model = pickle.load(f)
    with open(imputer_path, 'rb') as f:
        imputer = pickle.load(f)
    with open(features_path, 'rb') as f:
        feature_cols = pickle.load(f)
        
    # Test set to select patients from
    # In a real app, this would be live patients ready for discharge today
    test_data_path = os.path.join(base_dir, '..', 'data', 'test_set.csv')
    if os.path.exists(test_data_path):
        test_df = pd.read_csv(test_data_path)
    else:
        # Fallback if file not generated yet
        test_df = pd.DataFrame(columns=['patient_id', 'age', 'gender', 'target_readmitted_30d'] + feature_cols)
        
    # The underlying base estimator is a LightGBM model, wrapped in CalibratedClassifierCV
    # CalibratedClassifierCV has a `.calibrated_classifiers_` attribute containing the fitted estimators.
    # To use SHAP, we need a tree-based model. We'll use the first base estimator.
    base_estimator = model.calibrated_classifiers_[0].estimator
    explainer = shap.TreeExplainer(base_estimator)
    
    return model, imputer, feature_cols, test_df, explainer, base_estimator

try:
    model, imputer, feature_cols, test_df, explainer, base_estimator = load_models_and_data()
except Exception as e:
    st.error(f"Error loading models or data. Make sure to train the model first. Exception: {str(e)}")
    st.stop()

def load_interventions():
    base_dir = os.path.dirname(os.path.abspath(__file__))
    path = os.path.join(base_dir, 'interventions.json')
    with open(path, 'r') as f:
        return json.load(f)
        
interventions_dict = load_interventions()

st.title("Hospital Readmission Clinical Decision Support")

# Sidebar
st.sidebar.header("Patient Selection")
patient_options = test_df['patient_id'].unique().tolist() if not test_df.empty else []

if not patient_options:
    st.warning("No test data available.")
    st.stop()

selected_patient = st.sidebar.selectbox("Select Patient ID", patient_options)

# Get patient data
patient_data = test_df[test_df['patient_id'] == selected_patient].iloc[0]

# Display Demographics
st.header(f"Patient Profile: {selected_patient}")
col1, col2, col3 = st.columns(3)
gender_map = {0: 'F', 1: 'M'}
race_map = {0: 'Asian', 1: 'Black', 2: 'Hispanic', 3: 'Other', 4: 'White'}

col1.metric("Age", round(patient_data.get('age', 0), 1))
col2.metric("Gender", gender_map.get(patient_data.get('gender'), 'Unknown'))
col3.metric("Race", race_map.get(patient_data.get('race'), 'Unknown'))

# Predict Risk
# Extract features and impute
raw_features = pd.DataFrame([patient_data[feature_cols]])
imputed_features = imputer.transform(raw_features)

# Use calibrated model for probability
risk_prob = model.predict_proba(imputed_features)[0, 1]
risk_pct = risk_prob * 100

st.markdown("---")
st.subheader("Readmission Risk Assessment")

# Risk styling
if risk_prob > 0.6:
    risk_color = "red"
    risk_level = "HIGH RISK"
elif risk_prob > 0.3:
    risk_color = "orange"
    risk_level = "MODERATE RISK"
else:
    risk_color = "green"
    risk_level = "LOW RISK"
    
st.markdown(f"<h2 style='color:{risk_color};'>Risk Score: {risk_pct:.1f}% - {risk_level}</h2>", unsafe_allow_html=True)

# Generate SHAP values for the local explanation
st.markdown("---")
st.subheader("Risk Drivers (SHAP Waterfall)")

# Because SHAP tree explainer needs uncalibrated inputs typically, we explain the base LightGBM model
shap_values = explainer(pd.DataFrame(imputed_features, columns=feature_cols))

# Matplotlib figure
fig, ax = plt.subplots(figsize=(8, 4))
shap.plots.waterfall(shap_values[0], max_display=10, show=False)
st.pyplot(fig)

# Interventions
st.markdown("---")
st.subheader("Recommended Interventions")

# Get top SHAP feature
# shap_values.values contains the contribution of each feature
feature_contributions = dict(zip(feature_cols, shap_values.values[0]))
top_features = sorted(feature_contributions.items(), key=lambda x: abs(x[1]), reverse=True)
top_feature_names = [f[0] for f in top_features[:3]]

recommendations = []
for rule in interventions_dict['interventions']:
    condition = rule['condition']
    if risk_prob >= condition['risk_threshold'] and condition['top_feature'] in top_feature_names:
        recommendations.append(rule['recommendation'])

if not recommendations:
    if risk_prob > 0.6:
        recommendations = interventions_dict['default_high_risk']
    else:
        recommendations = interventions_dict['default_low_risk']

for rec in recommendations:
    st.info(rec)
