import pandas as pd
import numpy as np
import os
import joblib
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler
from xgboost import XGBRegressor
from sklearn.metrics import r2_score
import warnings

warnings.filterwarnings('ignore')

def load_and_preprocess_data(data_dir):
    cities = ['Bhilai', 'Bilaspur', 'Korba', 'Raigarh', 'Raipur']
    combined_df = []
    
    print("Step 1: Loading Data (Simplified Features)...")
    for city in cities:
        file_path = os.path.join(data_dir, f"{city}.csv")
        if os.path.exists(file_path):
            df = pd.read_csv(file_path, encoding='utf-8-sig')
            df.columns = [c.strip() for c in df.columns]
            
            # Robust Timestamp Mapping
            if 'From Date' in df.columns:
                df = df.rename(columns={'From Date': 'Timestamp'})
            
            if 'Timestamp' not in df.columns:
                print(f"Error: {city} is missing Timestamp/From Date. Columns: {df.columns.tolist()}")
                continue
                
            df['City'] = city
            df['Timestamp'] = pd.to_datetime(df['Timestamp'], format='%d-%m-%Y %H:%M', errors='coerce')
            
            # Numeric Feature set from user
            numeric_cols = ['PM2.5', 'PM10', 'WS', 'WD', 'AT', 'RH']
            
            # Handle possible 'None' strings or malformed data
            for col in numeric_cols:
                if col in df.columns:
                    df[col] = pd.to_numeric(df[col], errors='coerce')
            
            # Select and Impute
            available_cols = ['Timestamp', 'City'] + [c for c in numeric_cols if c in df.columns]
            df = df[available_cols]
            df[numeric_cols] = df[numeric_cols].interpolate().ffill().bfill()
            combined_df.append(df)
            
    if not combined_df: raise ValueError("No data loaded.")
    return pd.concat(combined_df, ignore_index=True)

def engineer_features(df):
    print("Step 2: Feature Engineering (Lags and Rolling)...")
    lags = [48, 96]
    lag_targets = ['PM2.5', 'PM10']
    rolling_met = ['AT', 'RH', 'WS']
    rolling_window = 7 * 48 

    city_dfs = []
    for city, group in df.groupby('City'):
        group = group.copy().sort_values('Timestamp')
        for col in lag_targets:
            for lag in lags:
                group[f'{col}_lag_{lag}p'] = group[col].shift(lag)
        for col in rolling_met:
            group[f'{col}_roll_7d'] = group[col].rolling(window=rolling_window).mean()
        city_dfs.append(group)
        
    return pd.concat(city_dfs).dropna().reset_index(drop=True)

def train_models(df):
    print("Step 3: Training XGBoost Models...")
    os.makedirs('exports', exist_ok=True)
    cities = df['City'].unique()
    targets = ['PM2.5', 'PM10']
    drop_cols = ['City', 'Timestamp', 'PM2.5', 'PM10']
    
    results = []
    for city in cities:
        print(f"Training {city}...")
        city_data = df[df['City'] == city].sort_values('Timestamp')
        scaler = StandardScaler()
        X = city_data.drop(columns=drop_cols)
        X_scaled = scaler.fit_transform(X)
        joblib.dump(scaler, f'exports/{city}_Scaler.pkl')
        
        for target in targets:
            y = city_data[target]
            model = XGBRegressor(n_estimators=100, random_state=42)
            model.fit(X_scaled, y)
            joblib.dump(model, f'exports/{city}_{target.replace(".", "")}_BestModel.pkl')
            r2 = r2_score(y, model.predict(X_scaled))
            results.append({'City': city, 'Target': target, 'R2': r2})

    return pd.DataFrame(results)

if __name__ == "__main__":
    try:
        raw_data = load_and_preprocess_data('Dataset')
        eng_data = engineer_features(raw_data)
        report = train_models(eng_data)
        print("\n--- MODEL PERFORMANCE (R2) ---")
        print(report.to_string(index=False))
    except Exception as e:
        print(f"Pipeline failed: {e}")
