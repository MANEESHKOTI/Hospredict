import pandas as pd
import numpy as np

def build_analytical_dataset(patients_path, admissions_path, diagnoses_path, labs_path):
    """
    Integrates disparate EHR tables into a single analytical dataframe.
    """
    patients = pd.read_csv(patients_path)
    admissions = pd.read_csv(admissions_path)
    diagnoses = pd.read_csv(diagnoses_path)
    labs = pd.read_csv(labs_path)
    
    admissions['admission_date'] = pd.to_datetime(admissions['admission_date'])
    admissions['discharge_date'] = pd.to_datetime(admissions['discharge_date'])
    labs['lab_time'] = pd.to_datetime(labs['lab_time'])
    patients['dob'] = pd.to_datetime(patients['dob'])
    
    admissions = admissions.sort_values(by=['patient_id', 'admission_date'])
    admissions['next_admission_date'] = admissions.groupby('patient_id')['admission_date'].shift(-1)
    
    admissions['days_to_next_admission'] = (admissions['next_admission_date'] - admissions['discharge_date']).dt.days
    admissions['target_readmitted_30d'] = (admissions['days_to_next_admission'] <= 30) & (admissions['days_to_next_admission'] >= 0)
    
    admissions = admissions[admissions['discharge_destination'] != 'Expired']
    
    df = admissions.merge(patients, on='patient_id', how='left')
    df['age'] = (df['admission_date'] - df['dob']).dt.days / 365.25
    
    return df, diagnoses, labs
