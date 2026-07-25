import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import os
import random

# Ensure reproducible results
np.random.seed(42)
random.seed(42)

NUM_PATIENTS = 2000
MAX_ADMISSIONS_PER_PATIENT = 5

def generate_synthetic_data(output_dir="data"):
    os.makedirs(output_dir, exist_ok=True)
    
    print("Generating patients...")
    patient_ids = [f"P{str(i).zfill(5)}" for i in range(1, NUM_PATIENTS + 1)]
    genders = np.random.choice(["M", "F"], size=NUM_PATIENTS, p=[0.48, 0.52])
    dobs = [datetime(2025, 1, 1) - timedelta(days=np.random.randint(30*365, 90*365)) for _ in range(NUM_PATIENTS)]
    races = np.random.choice(["White", "Black", "Hispanic", "Asian", "Other"], size=NUM_PATIENTS, p=[0.6, 0.15, 0.15, 0.05, 0.05])
    
    patients_df = pd.DataFrame({
        "patient_id": patient_ids,
        "gender": genders,
        "dob": [d.strftime('%Y-%m-%d') for d in dobs],
        "race": races
    })
    
    print("Generating admissions...")
    admissions = []
    diagnoses = []
    labs = []
    
    admission_counter = 1
    
    icd_codes = ["E11.9", "I50.9", "J44.9", "I10", "N18.3", "Z21", "J18.9", "I21.9"]
    icd_probs = [0.2, 0.15, 0.1, 0.3, 0.1, 0.02, 0.08, 0.05]
    lab_names = ["Creatinine", "Heart Rate", "Hemoglobin", "WBC", "Sodium"]
    
    for pid in patient_ids:
        num_admissions = np.random.choice(range(1, MAX_ADMISSIONS_PER_PATIENT + 1), p=[0.6, 0.2, 0.1, 0.05, 0.05])
        current_date = datetime(2023, 1, 1) + timedelta(days=np.random.randint(0, 365))
        
        for i in range(num_admissions):
            admission_id = f"A{str(admission_counter).zfill(6)}"
            admission_counter += 1
            
            los_days = np.random.randint(1, 15)
            discharge_date = current_date + timedelta(days=los_days)
            discharge_destination = np.random.choice(["Home", "SNF", "Rehab", "Expired"], p=[0.75, 0.15, 0.08, 0.02])
            
            admissions.append({
                "admission_id": admission_id,
                "patient_id": pid,
                "admission_date": current_date.strftime('%Y-%m-%d %H:%M:%S'),
                "discharge_date": discharge_date.strftime('%Y-%m-%d %H:%M:%S'),
                "discharge_destination": discharge_destination
            })
            
            num_diagnoses = np.random.randint(1, 6)
            selected_icds = np.random.choice(icd_codes, size=num_diagnoses, replace=False, p=icd_probs)
            for icd in selected_icds:
                diagnoses.append({
                    "admission_id": admission_id,
                    "icd_code": icd
                })
            
            num_labs = np.random.randint(5, 15)
            for _ in range(num_labs):
                lname = np.random.choice(lab_names)
                ltime = current_date + timedelta(days=np.random.uniform(0, los_days))
                
                if lname == "Creatinine":
                    lval = np.random.normal(1.0, 0.3)
                elif lname == "Heart Rate":
                    lval = np.random.normal(80, 15)
                elif lname == "Hemoglobin":
                    lval = np.random.normal(13.5, 2.0)
                elif lname == "WBC":
                    lval = np.random.normal(8.0, 2.5)
                else:
                    lval = np.random.normal(140, 5)
                    
                labs.append({
                    "admission_id": admission_id,
                    "lab_name": lname,
                    "lab_value": round(lval, 2),
                    "lab_time": ltime.strftime('%Y-%m-%d %H:%M:%S')
                })
            
            if discharge_destination == "Expired":
                break
                
            if np.random.rand() < 0.2:
                gap_days = np.random.randint(2, 28)
            else:
                gap_days = np.random.randint(31, 365)
                
            current_date = discharge_date + timedelta(days=gap_days)
            
    admissions_df = pd.DataFrame(admissions)
    diagnoses_df = pd.DataFrame(diagnoses)
    labs_df = pd.DataFrame(labs)
    
    patients_df.to_csv(os.path.join(output_dir, "patients.csv"), index=False)
    admissions_df.to_csv(os.path.join(output_dir, "admissions.csv"), index=False)
    diagnoses_df.to_csv(os.path.join(output_dir, "diagnoses.csv"), index=False)
    labs_df.to_csv(os.path.join(output_dir, "labs.csv"), index=False)
    
    print("Data generation complete.")

if __name__ == "__main__":
    generate_synthetic_data()
