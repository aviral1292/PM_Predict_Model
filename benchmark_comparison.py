import pandas as pd
import numpy as np
import os
import joblib
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression
from sklearn.neighbors import KNeighborsRegressor
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor
from xgboost import XGBRegressor
from sklearn.metrics import r2_score
import warnings

warnings.filterwarnings('ignore')

def load_and_preprocess(data_dir):
    cities = ['Bhilai', 'Bilaspur', 'Korba', 'Raigarh', 'Raipur']
    data_list = []
    for city in cities:
        path = f"{data_dir}/{city}.csv"
        if os.path.exists(path):
            df = pd.read_csv(path, encoding='utf-8-sig')
            df.columns = [c.strip() for c in df.columns]
            if 'From Date' in df.columns: df = df.rename(columns={'From Date': 'Timestamp'})
            df['City'] = city
            df['Timestamp'] = pd.to_datetime(df['Timestamp'], format='%d-%m-%Y %H:%M', errors='coerce')
            numeric = ['PM2.5', 'PM10', 'WS', 'WD', 'AT', 'RH']
            for c in numeric: df[c] = pd.to_numeric(df[c], errors='coerce')
            df[numeric] = df[numeric].interpolate().ffill().bfill()
            data_list.append(df)
    return pd.concat(data_list, ignore_index=True)

def engineer_features(df):
    lags = [48, 96]
    rolling_window = 7 * 48 
    city_dfs = []
    for city, group in df.groupby('City'):
        group = group.sort_values('Timestamp').copy()
        for col in ['PM2.5', 'PM10']:
            for lag in lags: group[f'{col}_lag_{lag}p'] = group[col].shift(lag)
        for col in ['AT', 'RH', 'WS']:
            group[f'{col}_roll_7d'] = group[col].rolling(window=rolling_window).mean()
        city_dfs.append(group)
    return pd.concat(city_dfs).dropna().reset_index(drop=True)

def run_comprehensive_benchmark(df):
    results = []
    cities = df['City'].unique()
    targets = ['PM2.5', 'PM10']
    models = {
        'LinearReg': LinearRegression(),
        'KNN': KNeighborsRegressor(),
        'DecTree': DecisionTreeRegressor(),
        'RandomForest': RandomForestRegressor(n_estimators=50, random_state=42),
        'XGBoost': XGBRegressor(n_estimators=50, random_state=42)
    }
    drop_cols = ['City', 'Timestamp', 'PM2.5', 'PM10']
    for city in cities:
        print(f"Benchmarking {city}...")
        city_data = df[df['City'] == city].sort_values('Timestamp')
        X = city_data.drop(columns=drop_cols)
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X)
        for target in targets:
            y = city_data[target]
            for name, model in models.items():
                model.fit(X_scaled, y)
                r2 = r2_score(y, model.predict(X_scaled))
                results.append({'City': city, 'Target': target, 'Algorithm': name, 'R2_Score': r2})
    return pd.DataFrame(results)

def generate_performance_table(results_df):
    print("\n--- GENERATING PERFORMANCE TABLE ---")
    # Separate into PM2.5 and PM10 tables
    for target in ['PM2.5', 'PM10']:
        print(f"\nTarget: {target}")
        tgt_df = results_df[results_df['Target'] == target]
        pivot_df = tgt_df.pivot(index='City', columns='Algorithm', values='R2_Score')
        print(pivot_df.round(4).to_string())
        
        # Save to CSV
        os.makedirs('plots', exist_ok=True)
        pivot_df.to_csv(f'plots/Benchmark_Table_{target.replace(".", "")}.csv')
    
    print("\nTables saved to plots/ folder as CSV files.")

def plot_comparison_detailed(results_df):
    plt.figure(figsize=(18, 12))
    sns.set_theme(style="whitegrid")
    palette = sns.color_palette("husl", 5)
    for i, target in enumerate(['PM2.5', 'PM10']):
        ax = plt.subplot(2, 1, i+1)
        target_df = results_df[results_df['Target'] == target]
        bars = sns.barplot(data=target_df, x='City', y='R2_Score', hue='Algorithm', palette=palette, edgecolor='black', alpha=0.9)
        for container in bars.containers:
            bars.bar_label(container, fmt='%.2f', fontsize=9, padding=3, rotation=45)
        plt.title(f'Comprehensive Algorithm Performance: {target}', fontsize=16, fontweight='bold', pad=20)
        plt.ylim(0, 1.15)
        plt.ylabel('R² Score')
        plt.legend(title='Models', bbox_to_anchor=(1.02, 1), loc='upper left')
        plt.axhline(0.90, ls='--', color='gray', alpha=0.5)

    plt.tight_layout()
    plt.savefig('plots/Detailed_Algorithmic_Benchmark.png', dpi=300, bbox_inches='tight')

if __name__ == "__main__":
    raw = load_and_preprocess('Dataset')
    eng = engineer_features(raw)
    data = run_comprehensive_benchmark(eng)
    generate_performance_table(data)
    plot_comparison_detailed(data)
