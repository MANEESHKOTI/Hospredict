import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, average_precision_score, brier_score_loss
from sklearn.calibration import CalibratedClassifierCV
import lightgbm as lgb
from imblearn.over_sampling import SMOTE
from sklearn.impute import SimpleImputer
import pickle
import os

def temporal_train_test_split(df, train_frac=0.7, val_frac=0.15):
    """
    Implement strict temporal hold-out strategy based on discharge date.
    """
    df = df.sort_values('discharge_date')
    n = len(df)
    train_end = int(n * train_frac)
    val_end = int(n * (train_frac + val_frac))
    
    train_df = df.iloc[:train_end].copy()
    val_df = df.iloc[train_end:val_end].copy()
    test_df = df.iloc[val_end:].copy()
    
    return train_df, val_df, test_df

def prepare_data(train_df, val_df, test_df, features):
    """
    Imputes missing values with statistics learned strictly from the training set.
    """
    imputer = SimpleImputer(strategy='median')
    X_train = imputer.fit_transform(train_df[features])
    X_val = imputer.transform(val_df[features])
    X_test = imputer.transform(test_df[features])
    
    y_train = train_df['target_readmitted_30d'].astype(int)
    y_val = val_df['target_readmitted_30d'].astype(int)
    y_test = test_df['target_readmitted_30d'].astype(int)
    
    return X_train, X_val, X_test, y_train, y_val, y_test, imputer

def train_baseline_model(X_train, y_train, X_test, y_test):
    """
    Train Logistic Regression baseline model.
    """
    lr = LogisticRegression(max_iter=1000, class_weight='balanced', random_state=42)
    lr.fit(X_train, y_train)
    preds = lr.predict_proba(X_test)[:, 1]
    
    auc = roc_auc_score(y_test, preds)
    pr_auc = average_precision_score(y_test, preds)
    brier = brier_score_loss(y_test, preds)
    
    return lr, {'AUC-ROC': auc, 'AUC-PR': pr_auc, 'Brier Score': brier}

def train_advanced_model(X_train, y_train, X_test, y_test):
    """
    Train LightGBM optimized for imbalanced classification.
    Apply SMOTE only on training set.
    """
    smote = SMOTE(random_state=42)
    X_resampled, y_resampled = smote.fit_resample(X_train, y_train)
    
    lgb_model = lgb.LGBMClassifier(random_state=42, n_estimators=100, learning_rate=0.05)
    calibrated_lgb = CalibratedClassifierCV(lgb_model, method='isotonic', cv=3)
    calibrated_lgb.fit(X_resampled, y_resampled)
    
    preds = calibrated_lgb.predict_proba(X_test)[:, 1]
    auc = roc_auc_score(y_test, preds)
    pr_auc = average_precision_score(y_test, preds)
    brier = brier_score_loss(y_test, preds)
    
    return calibrated_lgb, {'AUC-ROC': auc, 'AUC-PR': pr_auc, 'Brier Score': brier}

def save_artifacts(model, imputer, features, output_dir="dashboard/models"):
    os.makedirs(output_dir, exist_ok=True)
    with open(f"{output_dir}/model.pkl", "wb") as f:
        pickle.dump(model, f)
    with open(f"{output_dir}/imputer.pkl", "wb") as f:
        pickle.dump(imputer, f)
    with open(f"{output_dir}/features.pkl", "wb") as f:
        pickle.dump(features, f)
