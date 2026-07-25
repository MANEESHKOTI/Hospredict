import pandas as pd
import numpy as np

def calculate_prior_utilization(admissions_df, window_days=180):
    """
    Calculate the number of inpatient admissions the patient had in the preceding window_days.
    """
    df = admissions_df.sort_values(['patient_id', 'admission_date']).copy()
    prior_counts = []
    
    for i, row in df.iterrows():
        past_admissions = df[(df['patient_id'] == row['patient_id']) & 
                             (df['admission_date'] < row['admission_date'])]
        cutoff_date = row['admission_date'] - pd.Timedelta(days=window_days)
        in_window = past_admissions[past_admissions['admission_date'] >= cutoff_date]
        prior_counts.append(len(in_window))
        
    df['prior_admissions_180d'] = prior_counts
    return df

def calculate_comorbidity(diagnoses_df):
    """
    Map ICD-10 codes to a basic Charlson Comorbidity Index proxy.
    """
    cci_weights = {
        'E11.9': 1, 'I50.9': 2, 'J44.9': 1, 'I10': 0, 
        'N18.3': 2, 'Z21': 6, 'J18.9': 1, 'I21.9': 2
    }
    diagnoses_df['weight'] = diagnoses_df['icd_code'].map(cci_weights).fillna(0)
    cci_scores = diagnoses_df.groupby('admission_id')['weight'].sum().reset_index()
    cci_scores.rename(columns={'weight': 'charlson_comorbidity_index'}, inplace=True)
    return cci_scores

def calculate_lab_features(labs_df):
    """
    Create summary statistics for labs during the stay: min, max, mean, and last_value_before_discharge.
    """
    labs_df = labs_df.sort_values(by=['admission_id', 'lab_name', 'lab_time'])
    agg_labs = labs_df.groupby(['admission_id', 'lab_name'])['lab_value'].agg(['min', 'max', 'mean']).unstack()
    agg_labs.columns = [f"{col[1]}_{col[0]}" for col in agg_labs.columns]
    
    last_labs = labs_df.groupby(['admission_id', 'lab_name']).last().unstack()['lab_value']
    last_labs.columns = [f"{col}_last" for col in last_labs.columns]
    
    lab_features = pd.concat([agg_labs, last_labs], axis=1).reset_index()
    return lab_features

def engineer_features(df, diagnoses_df, labs_df):
    """
    Run all feature engineering steps and combine into a single feature matrix.
    """
    df = calculate_prior_utilization(df)
    cci = calculate_comorbidity(diagnoses_df)
    df = df.merge(cci, on='admission_id', how='left')
    df['charlson_comorbidity_index'] = df['charlson_comorbidity_index'].fillna(0)
    
    lab_feats = calculate_lab_features(labs_df)
    df = df.merge(lab_feats, on='admission_id', how='left')
    df['polypharmacy_flag'] = (df['charlson_comorbidity_index'] >= 2).astype(int)
    
    return df
