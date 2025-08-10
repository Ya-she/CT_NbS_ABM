import matplotlib
import pandas as pd
import geopandas as gpd
import seaborn as sns
import matplotlib.pyplot as plt
import numpy as np
from data_processing import prepare_capetown_grid

matplotlib.use('Agg')

# File paths\
LONG_CSV = 'results_long.csv'
GLOBAL_CSV = 'results_global.csv'
DISP_LOG_CSV = 'displacement_log.csv'
GRID_PATH = '../data/grid_capetown.csv'
CTDATA_PATH = '../data/ctdata.csv'

# Mapping from metric names to axis labels (with units per month)
UNIT_MAP = {
    'Average_Rent':      'Average Rent (ZAR)',
    'Liveability_Score':  'Liveability Score (index)',
    'Vacancy_Count':     'Vacancy Count (households)',
    'Move_Out_Count':    'Move-Out Events (per month)',
    'Move_In_Count':     'Move-In Events (per month)',
    'Move_Out_Income':   'Mover Income at Move-Out (ZAR)',
    'Move_In_Income':    'Mover Income at Move-In (ZAR)',
    'Avg_Mover_Income':  'Average Mover Income (ZAR)'
}

# plot a metric over time for each ward + overall

def plot_time_series(df, wards, metric, overall_col=None):
    plt.figure()
    if overall_col and overall_col in df.columns:
        plt.plot(df.index, df[overall_col], 'k-', lw=2, label='Overall')
    for w in wards:
        col = f"{metric}_Ward_{w}"
        if col in df.columns:
            plt.plot(df.index, df[col], label=f"Ward {w}")
    plt.title(f"{metric.replace('_',' ').title()} Over Time")
    plt.xlabel("Month")
    ylabel = UNIT_MAP.get(metric, metric.replace('_',' ').title())
    plt.ylabel(ylabel)
    plt.legend()
    plt.tight_layout()
    plt.savefig(f"{metric}_by_ward.png")
    plt.close()

# 1) Ward-Level Time Series

df_long = pd.read_csv(LONG_CSV)

df_long['ward'] = df_long['ward'].astype(int)

# pivot so each (metric, ward) becomes its own column
dfw = df_long.pivot(
    index='tick',
    columns='ward',
    values=[
        'Average_Rent',
        'Liveability_Score',
        'Vacancy_Count',
        'Move_Out_Count',
        'Move_In_Count'
    ]
)
# flatten the MultiIndex into names like "Average_Rent_Ward_57"
dfw.columns = [f"{metric}_Ward_{int(ward)}" for metric, ward in dfw.columns]

# compute the overall mean across wards for each metric
metrics = ["Average_Rent", "Liveability_Score", "Vacancy_Count", "Move_Out_Count", "Move_In_Count"]
wards = sorted({int(col.split('_')[-1]) for col in dfw.columns if col.startswith("Average_Rent_Ward_")})

for metric in metrics:
    ward_cols = [f"{metric}_Ward_{w}" for w in wards if f"{metric}_Ward_{w}" in dfw.columns]
    dfw[metric] = dfw[ward_cols].mean(axis=1)

for metric in metrics:
    plot_time_series(dfw, wards, metric, overall_col=metric)

# 2) Race × Ward Bar Charts

log = pd.read_csv(DISP_LOG_CSV)
log['ward'] = log['ward'].astype(int)
log['race'] = log['race'].replace({'Black': 'Black African'})

for event in ["move_out", "move_in"]:
    pivot = \
        log[log.event == event] \
           .pivot_table(index="ward", columns="race", aggfunc="size", fill_value=0)
    ax = pivot.plot(
        kind="bar",
        figsize=(8, 4),
        rot=0,
        title=f"{event.replace('_', ' ').title()} by Race & Ward"
    )
    ax.set_xlabel("Ward")
    ax.set_ylabel("Count")
    plt.tight_layout()
    plt.savefig(f"{event}_by_race_ward.png")
    plt.close()

# 3) Mover Income Visualizations

for event in ['move_out', 'move_in']:
    df_ev = log[log['event'] == event]
    plt.figure(figsize=(8,6))
    sns.boxplot(x='ward', y='income', data=df_ev)
    plt.xlabel('Ward')
    plt.ylabel('Mover Income (ZAR)')
    plt.title(f"{event.replace('_',' ').title()} Income by Ward")
    plt.tight_layout()
    plt.savefig(f"{event}_income_by_ward.png")
    plt.close()

mean_inc = log.groupby(['step','ward'])['income'].mean().reset_index()
plt.figure(figsize=(10,6))
for w in sorted(mean_inc['ward'].unique()):
    sub = mean_inc[mean_inc['ward'] == w]
    plt.plot(sub['step'], sub['income'], label=f"Ward {w}")
plt.xlabel('Month')
plt.ylabel('Average Mover Income (ZAR)')
plt.title('Average Mover Income Over Time by Ward')
plt.legend()
plt.tight_layout()
plt.savefig('avg_mover_income_by_ward.png')
plt.close()

# 4) Ward-Level Vacancy Choropleth

WARD_SHP = '../data/electoral wards for cpt.shp'
wards_gdf = gpd.read_file(WARD_SHP)
wards_gdf['ward'] = wards_gdf['ward'].astype(int)
wards_gdf['race'] = wards_gdf['race'].replace({'Black': 'Black African'})
# final vacancy counts per ward from dfw
last = dfw.iloc[-1]
vac_counts = [
    {'ward_id': int(col.split('_')[-1]), 'vacancy_count': last[col]}
    for col in dfw.columns if col.startswith('Vacancy_Count_Ward_')
]
vc = pd.DataFrame(vac_counts)
wg = wards_gdf.merge(vc, on='ward_id', how='left').fillna({'vacancy_count':0})
ax = wg.plot(
    column='vacancy_count', cmap='viridis', legend=True,
    legend_kwds={'label':'Vacancy Count (households)'}, edgecolor='black', linewidth=0.2
)
ax.set_axis_off()
plt.title('Ward-Level Vacancy Choropleth (Final Month)')
plt.tight_layout()
plt.savefig('vacancy_choropleth_ward.png')
plt.close()

# 5) Ward-Level Move-Out Choropleth

mo = log[log['event']=='move_out'].groupby('ward').size().reset_index(name='move_out_count')
wg2 = wards_gdf.merge(mo, left_on='ward_id', right_on='ward', how='left').fillna({'move_out_count':0})
ax2 = wg2.plot(
    column='move_out_count', cmap='hot', legend=True,
    legend_kwds={'label':'Move-Out Events (per month)'}, edgecolor='black', linewidth=0.2
)
ax2.set_axis_off()
plt.title('Ward-Level Move-Out Choropleth')
plt.tight_layout()
plt.savefig('move_out_choropleth_ward.png')
plt.close()
