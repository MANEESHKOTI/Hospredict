import os
import pandas as pd
from data_processor import build_analytical_dataset
from feature_builder import engineer_features
from model_trainer import temporal_train_test_split, prepare_data, train_baseline_model, train_advanced_model, save_artifacts
from fairness_audit import evaluate_fairness
import matplotlib.pyplot as plt
from sklearn.calibration import calibration_curve

def main():
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    data_dir = os.path.join(base_dir, "data")
    dashboard_models_dir = os.path.join(base_dir, "dashboard", "models")
    
    print("Loading and processing data...")
    df, diagnoses_df, labs_df = build_analytical_dataset(
        os.path.join(data_dir, "patients.csv"),
        os.path.join(data_dir, "admissions.csv"),
        os.path.join(data_dir, "diagnoses.csv"),
        os.path.join(data_dir, "labs.csv")
    )
    
    print("Engineering features...")
    features_df = engineer_features(df, diagnoses_df, labs_df)
    
    feature_cols = [c for c in features_df.columns if c not in [
        'admission_id', 'patient_id', 'admission_date', 'discharge_date',
        'discharge_destination', 'next_admission_date', 'days_to_next_admission',
        'target_readmitted_30d', 'dob'
    ]]
    
    for col in feature_cols:
        if not pd.api.types.is_numeric_dtype(features_df[col]):
            features_df[col] = features_df[col].astype('category').cat.codes
    
    print("Splitting data temporally...")
    train_df, val_df, test_df = temporal_train_test_split(features_df)
    
    X_train, X_val, X_test, y_train, y_val, y_test, imputer = prepare_data(train_df, val_df, test_df, feature_cols)
    
    print("Training Baseline Model...")
    lr_model, lr_metrics = train_baseline_model(X_train, y_train, X_test, y_test)
    
    print("Training Advanced Model (LightGBM)...")
    advanced_model, adv_metrics = train_advanced_model(X_train, y_train, X_test, y_test)
    
    print("Conducting Fairness Audit on Advanced Model...")
    preds = advanced_model.predict(X_test)
    fairness_metrics = evaluate_fairness(y_test, preds, test_df['race'])
    
    print("Saving artifacts for Dashboard...")
    save_artifacts(advanced_model, imputer, feature_cols, dashboard_models_dir)
    
    test_df_save_path = os.path.join(data_dir, "test_set.csv")
    test_df.to_csv(test_df_save_path, index=False)
    print("Pipeline completed successfully.")

if __name__ == "__main__":
    main()
