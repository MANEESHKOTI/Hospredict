import pandas as pd
from fairlearn.metrics import demographic_parity_difference, equalized_odds_difference

def evaluate_fairness(y_true, y_pred, sensitive_features):
    """
    Calculate fairness metrics based on protected attributes (e.g., race, gender).
    """
    dp_diff = demographic_parity_difference(y_true, y_pred, sensitive_features=sensitive_features)
    eo_diff = equalized_odds_difference(y_true, y_pred, sensitive_features=sensitive_features)
    
    return {
        'Demographic Parity Difference': dp_diff,
        'Equalized Odds Difference': eo_diff
    }
