"""
Airline Flight Delay Prediction - Model Training Pipeline
Features used: Pre-flight observable attributes only (NO post-flight delay breakdown, NO user weather input required)
- Airline, Origin, Destination, Month, DayOfWeek, ScheduledDepartureHour, ScheduledArrivalHour, Distance_km, IsWeekend, IsHolidaySeason
Models trained:
1. Classification (Logistic Regression, Random Forest, XGBoost) -> predicts Delayed (0/1)
2. Regression (XGBoost Regressor) -> predicts DelayMinutes (exact duration)
"""

import os
import json
import warnings
warnings.filterwarnings('ignore')

import matplotlib
matplotlib.use('Agg')

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import joblib

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                             f1_score, confusion_matrix, roc_auc_score, roc_curve,
                             mean_absolute_error, mean_squared_error, r2_score)

from xgboost import XGBClassifier, XGBRegressor

# ── Paths ──────────────────────────────────────────────────────────────────────
DATA_PATH = 'data/airline_delay_dataset.csv'
MODEL_DIR = 'models'
IMG_DIR = 'static/images'

os.makedirs(MODEL_DIR, exist_ok=True)
os.makedirs(IMG_DIR, exist_ok=True)


def load_and_prepare():
    """Load CSV, encode categoricals, return features and targets."""
    df = pd.read_csv(DATA_PATH)
    print(f"Loaded {len(df):,} rows, delay rate: {df['Delayed'].mean():.1%}")

    # Standard pre-flight features only
    feature_cols = [
        'Airline', 'Origin', 'Destination', 'Month', 'DayOfWeek',
        'ScheduledDepartureHour', 'ScheduledArrivalHour', 'Distance_km',
        'IsWeekend', 'IsHolidaySeason'
    ]

    encoders = {}
    for col in ['Airline', 'Origin', 'Destination']:
        le = LabelEncoder()
        df[col] = le.fit_transform(df[col])
        encoders[col] = le

    X = df[feature_cols]
    y_class = df['Delayed']
    y_reg = df['DelayMinutes']

    return X, y_class, y_reg, encoders, feature_cols


def train_classifiers(X_train, X_test, y_train, y_test):
    """Train Logistic Regression, Random Forest, XGBoost classifiers."""
    models = {
        'Logistic Regression': LogisticRegression(max_iter=1000, random_state=42),
        'Random Forest': RandomForestClassifier(n_estimators=200, max_depth=10,
                                                 random_state=42, n_jobs=-1),
        'XGBoost': XGBClassifier(n_estimators=200, max_depth=5, learning_rate=0.08,
                                  eval_metric='logloss',
                                  random_state=42, verbosity=0),
    }

    results = {}
    for name, model in models.items():
        print(f"Training Classifier: {name} ...")
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)
        y_prob = model.predict_proba(X_test)[:, 1]

        metrics = {
            'accuracy': round(accuracy_score(y_test, y_pred), 4),
            'precision': round(precision_score(y_test, y_pred), 4),
            'recall': round(recall_score(y_test, y_pred), 4),
            'f1': round(f1_score(y_test, y_pred), 4),
            'roc_auc': round(roc_auc_score(y_test, y_prob), 4),
        }
        cm = confusion_matrix(y_test, y_pred)
        fpr, tpr, _ = roc_curve(y_test, y_prob)

        results[name] = {
            'model': model, 'metrics': metrics, 'cm': cm,
            'fpr': fpr, 'tpr': tpr, 'y_pred': y_pred, 'y_prob': y_prob,
        }
        print(f"  → Accuracy={metrics['accuracy']}  F1={metrics['f1']}  ROC-AUC={metrics['roc_auc']}")

    return results


def train_regressor(X_train, X_test, y_train, y_test):
    """Train XGBoost Regressor to predict exact delay minutes."""
    print("\nTraining Delay Duration Regressor (XGBoost Regressor) ...")
    regressor = XGBRegressor(n_estimators=220, max_depth=5, learning_rate=0.08,
                             random_state=42, verbosity=0)
    regressor.fit(X_train, y_train)
    y_pred = regressor.predict(X_test)
    y_pred = np.maximum(0, y_pred)

    mae = mean_absolute_error(y_test, y_pred)
    rmse = np.sqrt(mean_squared_error(y_test, y_pred))
    r2 = r2_score(y_test, y_pred)

    print(f"  → Delay Regressor MAE: {mae:.2f} mins | RMSE: {rmse:.2f} mins | R²: {r2:.4f}")
    return regressor, {'mae': round(mae, 2), 'rmse': round(rmse, 2), 'r2': round(r2, 4)}


# ── Visualization helpers ──────────────────────────────────────────────────────

def plot_confusion_matrix(results, best_name, y_test):
    cm = results[best_name]['cm']
    plt.figure(figsize=(7, 5))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=['On-Time', 'Delayed'],
                yticklabels=['On-Time', 'Delayed'])
    plt.title(f'Confusion Matrix — {best_name}', fontsize=13, fontweight='bold')
    plt.xlabel('Predicted Class', fontweight='bold')
    plt.ylabel('Actual Ground Truth', fontweight='bold')
    plt.tight_layout()
    plt.savefig(os.path.join(IMG_DIR, 'confusion_matrix.png'), dpi=150)
    plt.close()


def plot_roc_curves(results):
    plt.figure(figsize=(8, 6))
    for name, r in results.items():
        plt.plot(r['fpr'], r['tpr'], lw=2,
                 label=f"{name} (AUC={r['metrics']['roc_auc']:.3f})")
    plt.plot([0, 1], [0, 1], 'k--', alpha=0.4)
    plt.xlabel('False Positive Rate', fontweight='bold')
    plt.ylabel('True Positive Rate', fontweight='bold')
    plt.title('ROC Curves — Classifier Benchmarks', fontsize=13, fontweight='bold')
    plt.legend(loc='lower right')
    plt.tight_layout()
    plt.savefig(os.path.join(IMG_DIR, 'roc_curve.png'), dpi=150)
    plt.close()


def plot_feature_importance(model, feature_cols, model_name):
    importances = model.feature_importances_
    idx = np.argsort(importances)[::-1]
    plt.figure(figsize=(10, 6))
    sns.barplot(x=importances[idx], y=np.array(feature_cols)[idx], palette='viridis')
    plt.title(f'Feature Importance — {model_name}', fontsize=13, fontweight='bold')
    plt.xlabel('Relative Importance Score', fontweight='bold')
    plt.ylabel('Predictors', fontweight='bold')
    plt.tight_layout()
    plt.savefig(os.path.join(IMG_DIR, 'feature_importance.png'), dpi=150)
    plt.close()


def plot_model_comparison(results):
    names = list(results.keys())
    acc = [results[n]['metrics']['accuracy'] for n in names]
    f1 = [results[n]['metrics']['f1'] for n in names]

    x = np.arange(len(names))
    w = 0.35
    plt.figure(figsize=(9, 5))
    plt.bar(x - w/2, acc, w, label='Accuracy', color='#3b82f6')
    plt.bar(x + w/2, f1, w, label='F1-Score', color='#1e3a8a')
    plt.xticks(x, names, fontweight='bold')
    plt.ylim(0, 1.05)
    plt.ylabel('Score', fontweight='bold')
    plt.title('Classifier Performance Comparison', fontsize=13, fontweight='bold')
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(IMG_DIR, 'model_comparison.png'), dpi=150)
    plt.close()


def plot_delay_distribution(y):
    counts = y.value_counts()
    labels = ['On-Time (≤15m)', 'Delayed (>15m)']
    sizes = [counts.get(0, 0), counts.get(1, 0)]
    colors = ['#10b981', '#ef4444']
    plt.figure(figsize=(6, 6))
    plt.pie(sizes, labels=labels, colors=colors, autopct='%1.1f%%',
            startangle=140, textprops={'fontsize': 13, 'fontweight': 'bold'})
    plt.title('Flight Delay Distribution', fontsize=13, fontweight='bold')
    plt.tight_layout()
    plt.savefig(os.path.join(IMG_DIR, 'delay_distribution.png'), dpi=150)
    plt.close()


# ── Main ───────────────────────────────────────────────────────────────────────

def main():
    X, y_class, y_reg, encoders, feature_cols = load_and_prepare()
    print(f"Features: {feature_cols}")

    X_train, X_test, y_class_train, y_class_test, y_reg_train, y_reg_test = train_test_split(
        X, y_class, y_reg, test_size=0.2, random_state=42, stratify=y_class
    )

    class_results = train_classifiers(X_train, X_test, y_class_train, y_class_test)

    best_name = max(class_results, key=lambda n: class_results[n]['metrics']['f1'])
    best_classifier = class_results[best_name]['model']
    print(f"\n✓ Best Classifier: {best_name}")

    regressor, reg_metrics = train_regressor(X_train, X_test, y_reg_train, y_reg_test)

    # Save artifacts
    joblib.dump(best_classifier, os.path.join(MODEL_DIR, 'best_model.pkl'))
    joblib.dump(regressor, os.path.join(MODEL_DIR, 'delay_regressor.pkl'))
    joblib.dump(encoders, os.path.join(MODEL_DIR, 'encoders.pkl'))
    joblib.dump(feature_cols, os.path.join(MODEL_DIR, 'feature_cols.pkl'))
    print("✓ Model artifacts saved to models/")

    # Save metrics JSON
    metrics_out = {name: r['metrics'] for name, r in class_results.items()}
    metrics_out['best_model'] = best_name
    metrics_out['regression'] = reg_metrics
    with open(os.path.join(MODEL_DIR, 'metrics.json'), 'w') as f:
        json.dump(metrics_out, f, indent=2)
    print("✓ Metrics saved → models/metrics.json")

    # Generate plots
    plot_confusion_matrix(class_results, best_name, y_class_test)
    plot_roc_curves(class_results)
    fi_name = 'XGBoost' if 'XGBoost' in class_results else 'Random Forest'
    plot_feature_importance(class_results[fi_name]['model'], feature_cols, fi_name)
    plot_model_comparison(class_results)
    plot_delay_distribution(y_class)
    print("✓ All visual plots saved → static/images/")


if __name__ == '__main__':
    main()
