"""
Seasonal Model Performance Comparison
- 5 Indian cities, 5 ML models, 4 Indian seasons
- Targets: PM2.5 and PM10
- Outputs: plots/Seasonal_Comparison_PM25.png
           plots/Seasonal_Comparison_PM10.png
           plots/Seasonal_Pivot_PM25.csv
           plots/Seasonal_Pivot_PM10.csv
"""

import pandas as pd
import numpy as np
import os
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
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

# ───────────────────────────── CONFIG ─────────────────────────────
CITIES   = ['Bhilai', 'Bilaspur', 'Korba', 'Raigarh', 'Raipur']
TARGETS  = ['PM2.5', 'PM10']
SEASONS  = ['Winter', 'Pre-Monsoon', 'Monsoon', 'Post-Monsoon']

# Indian meteorological seasonal mapping
SEASON_MAP = {
    12: 'Winter', 1: 'Winter', 2: 'Winter',
    3: 'Pre-Monsoon', 4: 'Pre-Monsoon', 5: 'Pre-Monsoon',
    6: 'Monsoon', 7: 'Monsoon', 8: 'Monsoon', 9: 'Monsoon',
    10: 'Post-Monsoon', 11: 'Post-Monsoon'
}

SEASON_COLORS = {
    'Winter':       '#4E91D9',   # Cool Blue
    'Pre-Monsoon':  '#F0A500',   # Warm Amber
    'Monsoon':      '#2ECC71',   # Fresh Green
    'Post-Monsoon': '#E74C3C',   # Deep Red
}

MODELS = {
    'LinearReg':   LinearRegression(),
    'KNN':         KNeighborsRegressor(),
    'DecTree':     DecisionTreeRegressor(),
    'RandomForest':RandomForestRegressor(n_estimators=50, random_state=42),
    'XGBoost':     XGBRegressor(n_estimators=50, random_state=42, verbosity=0)
}

# ───────────────────────── DATA LOADING ───────────────────────────
def load_data(data_dir='Dataset'):
    frames = []
    for city in CITIES:
        path = os.path.join(data_dir, f'{city}.csv')
        if not os.path.exists(path):
            print(f'  Skipping {city}: file not found.')
            continue
        df = pd.read_csv(path, encoding='utf-8-sig')
        df.columns = [c.strip() for c in df.columns]
        if 'From Date' in df.columns:
            df = df.rename(columns={'From Date': 'Timestamp'})
        df['Timestamp'] = pd.to_datetime(df['Timestamp'], format='%d-%m-%Y %H:%M', errors='coerce')
        df['City'] = city
        numeric = ['PM2.5', 'PM10', 'WS', 'WD', 'AT', 'RH']
        for c in numeric:
            df[c] = pd.to_numeric(df[c], errors='coerce')
        df[numeric] = df[numeric].interpolate().ffill().bfill()
        frames.append(df)
    combined = pd.concat(frames, ignore_index=True)
    combined['Season'] = combined['Timestamp'].dt.month.map(SEASON_MAP)
    return combined

# ─────────────────────── FEATURE ENGINEERING ──────────────────────
def add_lag_features(df):
    """Add 24h / 48h PM lags and 7-day meteorological rolling means."""
    city_frames = []
    for city, grp in df.groupby('City'):
        grp = grp.sort_values('Timestamp').copy()
        for col in ['PM2.5', 'PM10']:
            grp[f'{col}_lag_48p'] = grp[col].shift(48)
            grp[f'{col}_lag_96p'] = grp[col].shift(96)
        for col in ['AT', 'RH', 'WS']:
            grp[f'{col}_roll_7d'] = grp[col].rolling(7 * 48).mean()
        city_frames.append(grp)
    return pd.concat(city_frames).dropna().reset_index(drop=True)

# ─────────────────────── BENCHMARK RUNNER ─────────────────────────
def run_seasonal_benchmark(df):
    """Evaluate all models × cities × seasons × targets. Returns tidy DataFrame."""
    drop_cols = ['City', 'Timestamp', 'Season', 'PM2.5', 'PM10']
    records   = []

    for city in CITIES:
        city_df = df[df['City'] == city]
        for season in SEASONS:
            season_df = city_df[city_df['Season'] == season]
            if len(season_df) < 100:
                print(f'  [SKIP] {city} / {season}: only {len(season_df)} rows – not enough data.')
                continue
            X_raw = season_df.drop(columns=[c for c in drop_cols if c in season_df.columns])
            scaler = StandardScaler()
            X_scaled = scaler.fit_transform(X_raw)
            for target in TARGETS:
                y = season_df[target]
                for model_name, model in MODELS.items():
                    model.fit(X_scaled, y)
                    r2 = r2_score(y, model.predict(X_scaled))
                    records.append({
                        'City':      city,
                        'Season':    season,
                        'Target':    target,
                        'Algorithm': model_name,
                        'R2':        r2
                    })
                    print(f'  {city:10s} | {season:14s} | {target:5s} | {model_name:13s} → R²={r2:.4f}')

    return pd.DataFrame(records)

# ─────────────────────────── PLOTTING ─────────────────────────────
def plot_seasonal(results: pd.DataFrame):
    os.makedirs('plots', exist_ok=True)

    algo_palette = sns.color_palette('husl', len(MODELS))
    algo_order   = list(MODELS.keys())
    season_order = SEASONS

    for target in TARGETS:
        tgt_df = results[results['Target'] == target]
        
        fig, axes = plt.subplots(2, 2, figsize=(22, 14), sharey=True)
        fig.suptitle(
            f'Seasonal Model Performance Comparison  ·  {target}',
            fontsize=18, fontweight='bold', y=1.01
        )

        for ax, season in zip(axes.flat, season_order):
            sea_df = tgt_df[tgt_df['Season'] == season]

            if sea_df.empty:
                ax.set_title(f'{season}  (no data)', fontsize=12)
                ax.axis('off')
                continue

            sns.barplot(
                data       = sea_df,
                x          = 'City',
                y          = 'R2',
                hue        = 'Algorithm',
                hue_order  = algo_order,
                palette    = algo_palette,
                edgecolor  = 'black',
                linewidth  = 0.6,
                alpha      = 0.9,
                ax         = ax
            )

            # Value labels on bars
            for container in ax.containers:
                ax.bar_label(container, fmt='%.2f', fontsize=7.5,
                             padding=2, rotation=45, color='#222')

            # Season-coloured title strip
            ax.set_title(
                f'◆  {season}',
                fontsize=13, fontweight='bold',
                color=SEASON_COLORS[season],
                pad=8
            )

            # 90 % threshold guide
            ax.axhline(0.90, ls='--', lw=1.2, color='dimgrey', alpha=0.55,
                       label='90% threshold')
            ax.set_ylim(0, 1.18)
            ax.set_xlabel('City', fontsize=11)
            ax.set_ylabel('R² Score', fontsize=11)
            ax.grid(axis='y', alpha=0.3, linestyle=':')
            ax.get_legend().remove()   # shared legend below

        # Shared legend at bottom
        legend_handles = [
            mpatches.Patch(color=algo_palette[i], label=name, linewidth=0.6,
                           edgecolor='black')
            for i, name in enumerate(algo_order)
        ]
        # Add threshold line to legend
        legend_handles.append(
            plt.Line2D([0], [0], ls='--', color='dimgrey', lw=1.5, label='90% Threshold')
        )
        fig.legend(
            handles     = legend_handles,
            title       = 'ML Algorithm',
            title_fontsize = 11,
            fontsize    = 10,
            loc         = 'lower center',
            ncol        = len(MODELS) + 1,
            frameon     = True,
            shadow      = True,
            bbox_to_anchor = (0.5, -0.06)
        )

        plt.tight_layout()
        safe_name = target.replace('.', '')
        out_path  = f'plots/Seasonal_Comparison_{safe_name}.png'
        plt.savefig(out_path, dpi=300, bbox_inches='tight')
        plt.close()
        print(f'\n  Saved → {out_path}')

# ───────────────────────── TABLE EXPORT ───────────────────────────
def export_tables(results: pd.DataFrame):
    for target in TARGETS:
        tgt_df = results[results['Target'] == target]
        pivot  = tgt_df.pivot_table(
            index  = ['City', 'Season'],
            columns= 'Algorithm',
            values = 'R2'
        ).round(4)
        # Reorder columns to algo_order
        pivot = pivot.reindex(columns=list(MODELS.keys()))
        pivot['Best Model'] = pivot.idxmax(axis=1)
        safe_name = target.replace('.', '')
        csv_path  = f'plots/Seasonal_Pivot_{safe_name}.csv'
        pivot.to_csv(csv_path)
        
        print(f'\n{"═"*70}')
        print(f'  SEASONAL BENCHMARK TABLE  |  Target: {target}')
        print('═'*70)
        print(pivot.to_string())
        print(f'\n  CSV saved → {csv_path}')

# ──────────────────────────── MAIN ────────────────────────────────
if __name__ == '__main__':
    print('► Loading city datasets …')
    raw = load_data('Dataset')
    
    print('► Engineering lag / rolling features …')
    eng = add_lag_features(raw)
    
    print('► Running seasonal benchmark (5 cities × 4 seasons × 5 models × 2 targets) …\n')
    results = run_seasonal_benchmark(eng)

    print('\n► Exporting pivot tables …')
    export_tables(results)
    
    print('\n► Generating seasonal comparison plots …')
    plot_seasonal(results)

    print('\n✓ All done! Check the plots/ directory.')
