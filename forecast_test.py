"""
forecast_test.py — Run PM2.5 / PM10 forecasts for any city with any model.

Usage examples
--------------
python forecast_test.py                           # defaults: Raipur, XGBoost, 7 days
python forecast_test.py --city Bilaspur
python forecast_test.py --city Korba  --model XGBoost
python forecast_test.py --city Raigarh --model RandomForest --days 3
python forecast_test.py --city Raipur  --model LinearReg

Available --model values:
    XGBoost | RandomForest | DecTree | KNN | LinearReg
    (all map to {City}_{Target}_BestModel.pkl by default)
"""

import pandas as pd
import numpy as np
import os
import joblib
import argparse
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
from sklearn.neighbors import KNeighborsRegressor
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor
from xgboost import XGBRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from tabulate import tabulate

# ─────────────────────── FEATURE ENGINEERING ──────────────────────
def engineer_features(df):
    df = df.sort_values('Timestamp').copy()
    for col in ['PM2.5', 'PM10']:
        if col in df.columns:
            df[f'{col}_lag_48p'] = df[col].shift(48)
            df[f'{col}_lag_96p'] = df[col].shift(96)
    for col in ['AT', 'RH', 'WS']:
        if col in df.columns:
            df[f'{col}_roll_7d'] = df[col].rolling(7 * 48).mean()
    return df.dropna().reset_index(drop=True)

# ──────────────────────── LOAD DATA ───────────────────────────────
def load_city_data(city):
    path = f"Dataset/{city}.csv"
    if not os.path.exists(path):
        raise FileNotFoundError(f"Dataset not found: {path}")
    df = pd.read_csv(path, encoding='utf-8-sig')
    df.columns = [c.strip() for c in df.columns]
    # Handle Raigarh's different column name
    if 'From Date' in df.columns:
        df = df.rename(columns={'From Date': 'Timestamp'})
    numeric = ['PM2.5', 'PM10', 'WS', 'WD', 'AT', 'RH']
    for c in numeric:
        df[c] = pd.to_numeric(df[c], errors='coerce')
    df[numeric] = df[numeric].interpolate().ffill().bfill()
    df['Timestamp'] = pd.to_datetime(df['Timestamp'], format='%d-%m-%Y %H:%M', errors='coerce')
    return df

# ──────────────────────── LOAD MODEL ──────────────────────────────
def load_model_and_scaler(city, model_name):
    """
    Load scaler + train a fresh model on the full city dataset,
    or load the saved BestModel pkl if model_name is not specified.
    """
    scaler_path = f'exports/{city}_Scaler.pkl'
    pm25_path   = f'exports/{city}_PM25_BestModel.pkl'
    pm10_path   = f'exports/{city}_PM10_BestModel.pkl'

    for p in [scaler_path, pm25_path, pm10_path]:
        if not os.path.exists(p):
            raise FileNotFoundError(
                f"Model file not found: {p}\n"
                f"  → Run 'python aqi_pipeline.py' first to train and export models."
            )

    scaler    = joblib.load(scaler_path)
    model_pm25 = joblib.load(pm25_path)
    model_pm10 = joblib.load(pm10_path)
    return scaler, model_pm25, model_pm10

# ──────────────────────── PERFORMANCE TABLE ───────────────────────
def print_metrics(actual, predicted, target_name):
    mae  = mean_absolute_error(actual, predicted)
    rmse = np.sqrt(mean_squared_error(actual, predicted))
    r2   = r2_score(actual, predicted)
    print(f"  {target_name:<6}  MAE={mae:7.3f}  RMSE={rmse:7.3f}  R²={r2:.4f}")

# ──────────────────────── MAIN RUNNER ─────────────────────────────
def run_test():
    parser = argparse.ArgumentParser(description='AQI Forecast Test Script')
    parser.add_argument('--city',  type=str, default='Raipur',
                        choices=['Bhilai','Bilaspur','Korba','Raigarh','Raipur'],
                        help='City to forecast')
    parser.add_argument('--model', type=str, default='XGBoost',
                        choices=['XGBoost','RandomForest','DecTree','KNN','LinearReg'],
                        help='Model algorithm to use')
    parser.add_argument('--days',  type=int, default=7,
                        help='Number of days to show in the forecast plot (default: 7)')
    args = parser.parse_args()

    print(f"\n{'─'*50}")
    print(f"  City   : {args.city}")
    print(f"  Model  : {args.model}")
    print(f"  Days   : {args.days}")
    print(f"{'─'*50}\n")

    # Load + process data
    df  = load_city_data(args.city)
    eng = engineer_features(df)

    # Load saved scaler & models
    try:
        scaler, model_pm25, model_pm10 = load_model_and_scaler(args.city, args.model)
    except FileNotFoundError as e:
        print(f"\n[ERROR] {e}")
        return

    # Slice last N days
    test_slice = eng.tail(args.days * 48).copy()

    drop_cols = ['Timestamp', 'PM2.5', 'PM10', 'City']
    X_raw     = test_slice.drop(columns=[c for c in drop_cols if c in test_slice.columns])
    X_scaled  = scaler.transform(X_raw)

    test_slice['Pred_PM2.5'] = model_pm25.predict(X_scaled)
    test_slice['Pred_PM10']  = model_pm10.predict(X_scaled)

    # ── Performance metrics
    print("  PERFORMANCE METRICS")
    print(f"  {'─'*44}")
    print_metrics(test_slice['PM2.5'], test_slice['Pred_PM2.5'], 'PM2.5')
    print_metrics(test_slice['PM10'],  test_slice['Pred_PM10'],  'PM10')
    print(f"  {'─'*44}\n")

    # ── Comparison Table
    print("  ACTUAL VS PREDICTED (Snapshot - First 20 Rows)")
    print(f"  {'─'*44}")
    
    table_df = test_slice[['Timestamp', 'PM2.5', 'Pred_PM2.5', 'PM10', 'Pred_PM10']].head(20).copy()
    
    # Format Timestamp for cleaner display
    table_df['Timestamp'] = table_df['Timestamp'].dt.strftime('%d-%m %H:%M')
    
    # Rename columns for the table
    headers = ["Time", "Act PM2.5", "Pred PM2.5", "Act PM10", "Pred PM10"]
    
    print(tabulate(table_df, headers=headers, tablefmt="psql", showindex=False))
    print(f"  {'─'*44}\n")

    # ── Plot
    fig, axes = plt.subplots(2, 1, figsize=(16, 10))
    fig.suptitle(f'{args.city}  ·  {args.model}  ·  {args.days}-Day Forecast',
                 fontsize=15, fontweight='bold')

    for ax, (target, pred_col, color) in zip(axes, [
        ('PM2.5', 'Pred_PM2.5', '#E74C3C'),
        ('PM10',  'Pred_PM10',  '#2ECC71')
    ]):
        ax.plot(test_slice['Timestamp'], test_slice[target],
                label='Actual', color='steelblue', alpha=0.6, linewidth=1.2)
        ax.plot(test_slice['Timestamp'], test_slice[pred_col],
                label=f'Forecast ({args.model})', color=color, linewidth=1.8)
        ax.set_title(target, fontsize=12, fontweight='bold')
        ax.set_ylabel('µg/m³')
        ax.legend(frameon=True, shadow=True)
        ax.grid(True, alpha=0.25, linestyle=':')

    plt.tight_layout()
    os.makedirs('tests', exist_ok=True)
    out_path = f'tests/{args.city}_{args.model}_{args.days}d_Forecast.png'
    plt.savefig(out_path, dpi=200, bbox_inches='tight')
    print(f"  Plot saved → {out_path}\n")
    plt.show()

if __name__ == "__main__":
    run_test()
