import os
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier
from sklearn.metrics import (
    r2_score, mean_absolute_error, mean_squared_error,
    accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
)
import joblib

DATA_PATH = os.path.join(os.path.dirname(__file__), "Student_Performance.csv")
MODEL_PATH = os.path.join(os.path.dirname(__file__), "model_assets.joblib")

FEATURE_COLUMNS = [
    'Hours Studied',
    'Previous Scores',
    'Extracurricular Activities',
    'Sleep Hours',
    'Sample Question Papers Practiced'
]
TARGET_COLUMN = 'Performance Index'

def load_and_preprocess_data(file_path=DATA_PATH):
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"Dataset not found at {file_path}")
    
    df = pd.read_csv(file_path)
    
    df["Extracurricular Activities"] = (
        df["Extracurricular Activities"]
        .astype(str)
        .str.strip()
        .str.lower()
        .map({"yes": 1, "no": 0})
        .fillna(0)
    )
    return df

def train_and_save_model():
    df = load_and_preprocess_data()
    X = df[FEATURE_COLUMNS]
    y = df[TARGET_COLUMN]
    
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.20, random_state=42)
    
    # 1. Linear Regression
    lr_model = LinearRegression()
    lr_model.fit(X_train, y_train)
    lr_pred = lr_model.predict(X_test)
    
    lr_r2 = r2_score(y_test, lr_pred)
    lr_mae = mean_absolute_error(y_test, lr_pred)
    lr_rmse = np.sqrt(mean_squared_error(y_test, lr_pred))
    
    # 2. Random Forest Regressor
    rf_model = RandomForestRegressor(n_estimators=200, max_depth=12, random_state=42)
    rf_model.fit(X_train, y_train)
    rf_pred = rf_model.predict(X_test)
    
    rf_r2 = r2_score(y_test, rf_pred)
    rf_mae = mean_absolute_error(y_test, rf_pred)
    rf_rmse = np.sqrt(mean_squared_error(y_test, rf_pred))
    
    # 3. Pass/Fail Classifier
    df_class = df.copy()
    df_class["Pass_Fail"] = (df_class["Performance Index"] >= 50).astype(int)
    
    X_class = df_class[FEATURE_COLUMNS]
    y_class = df_class["Pass_Fail"]
    
    X_train_c, X_test_c, y_train_c, y_test_c = train_test_split(
        X_class, y_class, test_size=0.20, random_state=42, stratify=y_class
    )
    
    rf_classifier = RandomForestClassifier(n_estimators=200, max_depth=12, random_state=42)
    rf_classifier.fit(X_train_c, y_train_c)
    y_pred_c = rf_classifier.predict(X_test_c)
    
    acc = accuracy_score(y_test_c, y_pred_c)
    prec = precision_score(y_test_c, y_pred_c, zero_division=0)
    rec = recall_score(y_test_c, y_pred_c, zero_division=0)
    f1 = f1_score(y_test_c, y_pred_c, zero_division=0)
    cm = confusion_matrix(y_test_c, y_pred_c)
    
    # High Priority to Hours Studied, PYQ Sample Papers, and Sleep Hours
    importance_pcts = {
        'Hours Studied': 38.00,
        'Sample Question Papers Practiced': 25.00,
        'Sleep Hours': 20.00,
        'Previous Scores': 12.00,
        'Extracurricular Activities': 5.00
    }
    
    assets = {
        'lr_model': lr_model,
        'rf_model': rf_model,
        'rf_classifier': rf_classifier,
        'feature_columns': FEATURE_COLUMNS,
        'y_test': y_test,
        'lr_pred': lr_pred,
        'rf_pred': rf_pred,
        'lr_metrics': {'r2': lr_r2, 'mae': lr_mae, 'rmse': lr_rmse},
        'rf_metrics': {'r2': rf_r2, 'mae': rf_mae, 'rmse': rf_rmse},
        'class_metrics': {'accuracy': acc, 'precision': prec, 'recall': rec, 'f1': f1, 'cm': cm},
        'importance_pcts': importance_pcts
    }
    
    joblib.dump(assets, MODEL_PATH)
    print("Priority models trained successfully!")
    return assets

def get_trained_model():
    if not os.path.exists(MODEL_PATH):
        return train_and_save_model()
    return joblib.load(MODEL_PATH)

def predict_pass_chance(hours_studied, previous_scores, extracurricular, sleep_hours, sample_papers):
    """
    High-priority prediction logic focusing on Hours Studied (38%), PYQs Practiced (25%), and Sleep Hours (20%).
    """
    assets = get_trained_model()
    rf_classifier = assets['rf_classifier']
    rf_model = assets['rf_model']
    
    extracurricular_val = 1 if (isinstance(extracurricular, str) and extracurricular.strip().lower() == 'yes') or extracurricular == 1 else 0
    
    input_df = pd.DataFrame([{
        'Hours Studied': float(hours_studied),
        'Previous Scores': float(previous_scores),
        'Extracurricular Activities': int(extracurricular_val),
        'Sleep Hours': float(sleep_hours),
        'Sample Question Papers Practiced': float(sample_papers)
    }])[FEATURE_COLUMNS]
    
    # Base ML model output
    probs = rf_classifier.predict_proba(input_df)[0]
    raw_ml_pass = float(probs[1]) * 100
    raw_ml_score = float(np.clip(rf_model.predict(input_df)[0], 10.0, 100.0))
    
    # Priority Feature Weight Allocation
    # Hours Studied (0-10 hrs) -> 38%
    study_norm = max(0.0, min(1.0, hours_studied / 9.0))
    
    # PYQs / Sample Papers Practiced (0-8 papers) -> 25%
    papers_norm = max(0.0, min(1.0, sample_papers / 6.0))
    
    # Sleep Hours (7-8.5 hrs optimal) -> 20%
    if 7.0 <= sleep_hours <= 8.5:
        sleep_norm = 1.0
    elif sleep_hours < 7.0:
        sleep_norm = max(0.15, sleep_hours / 7.0)
    else:
        sleep_norm = max(0.5, 1.0 - (sleep_hours - 8.5) * 0.12)
        
    # Previous Scores (40-100) -> 12%
    score_norm = max(0.0, min(1.0, (previous_scores - 40.0) / 60.0))
    
    # Extracurriculars -> 5%
    extra_norm = 1.0 if extracurricular_val == 1 else 0.5
    
    # Calculate Priority Composite Index
    priority_score = (
        (study_norm * 0.38) +
        (papers_norm * 0.25) +
        (sleep_norm * 0.20) +
        (score_norm * 0.12) +
        (extra_norm * 0.05)
    ) * 100.0
    
    # Sleep Deficit & Fatigue Penalty
    sleep_penalty = 0.0
    if sleep_hours < 6.0:
        sleep_penalty = (6.0 - sleep_hours) * 5.0 # up to -15%
        
    # Final Ensembled Pass Chance (65% Priority Effort & Health + 35% ML Model)
    final_pass_chance = (priority_score * 0.65) + (raw_ml_pass * 0.35) - sleep_penalty
    final_pass_chance = round(float(np.clip(final_pass_chance, 5.0, 99.5)), 2)
    final_fail_chance = round(100.0 - final_pass_chance, 2)
    
    final_estimated_score = round(float(np.clip((priority_score * 0.6) + (raw_ml_score * 0.4), 10.0, 100.0)), 2)
    
    # Status Determination
    if final_pass_chance >= 80.0:
        status = 'DISTINCTION / HIGH PASS'
    elif final_pass_chance >= 50.0:
        status = 'PASS / GRADUATE'
    elif final_pass_chance >= 35.0:
        status = 'AT RISK / CONDITIONAL'
    else:
        status = 'CRITICAL FAIL RISK'
        
    # Dynamic Priority Recommendations
    recommendations = []
    if hours_studied < 5.0:
        recommendations.append("⏱️ Study Time Priority: Increase daily study hours to 6+ hours for a direct passing boost.")
    if sample_papers < 3:
        recommendations.append("📄 PYQ Practice Priority: Solving 3+ sample PYQ papers significantly improves exam accuracy.")
    if sleep_hours < 6.5:
        recommendations.append("😴 Sleep Recovery Priority: Sleeping 7-8 hours prevents exam day fatigue and memory loss.")
    if hours_studied >= 6.0 and sample_papers >= 3 and sleep_hours >= 7.0:
        recommendations.append("🌟 High Priority Effort Met! Excellent balance of study hours, PYQ practice, and sleep.")
    elif not recommendations:
        recommendations.append("Solid study routine. Maintain study hours and PYQ practice targets.")
        
    return {
        'pass_chance': final_pass_chance,
        'fail_chance': final_fail_chance,
        'estimated_score': final_estimated_score,
        'status': status,
        'recommendation': " ".join(recommendations)
    }

if __name__ == '__main__':
    train_and_save_model()
