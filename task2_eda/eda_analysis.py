"""
Week 2: Exploratory Data Analysis and Visualization of Logistics Data
Dataset : DataCo Smart Supply Chain (cleaned)
Author  : Sanket Kumar
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
import warnings
warnings.filterwarnings('ignore')

# -------------------------------------------------
# 1. Setup
# -------------------------------------------------
plt.style.use('seaborn-v0_8-whitegrid')
sns.set_palette('husl')

# Create plots folder
Path("task2_eda/plots").mkdir(parents=True, exist_ok=True)

# -------------------------------------------------
# 2. Load cleaned data
# -------------------------------------------------
df = pd.read_csv("data/dataco_cleaned.csv")   # change path if needed

print("Shape:", df.shape)
print("Columns:", list(df.columns))

# Convert dates
df['order_date'] = pd.to_datetime(df['order_date_dateorders'])
df['shipping_date'] = pd.to_datetime(df['shipping_date_dateorders'])
df['order_month'] = df['order_date'].dt.to_period('M').astype(str)

# -------------------------------------------------
# 3. Basic Exploration
# -------------------------------------------------
print("\n===== Delivery Status =====")
print(df['delivery_status'].value_counts())

print("\n===== Late Delivery Risk % =====")
print(round(df['late_delivery_risk'].mean() * 100, 1), "%")

print("\n===== Shipping Mode =====")
print(df['shipping_mode'].value_counts())

print("\n===== Avg Shipping Days =====")
print("Real     :", round(df['days_for_shipping_real'].mean(), 2))
print("Scheduled:", round(df['days_for_shipment_scheduled'].mean(), 2))

print("\n===== Late Rate by Shipping Mode =====")
print(df.groupby('shipping_mode')['late_delivery_risk'].mean().round(3))

print("\n===== Late Rate by Market =====")
print(df.groupby('market')['late_delivery_risk'].mean().round(3))

# -------------------------------------------------
# 4. Visualizations
# -------------------------------------------------

# 1. Delivery Status
plt.figure(figsize=(9, 5))
order = df['delivery_status'].value_counts().index
sns.countplot(data=df, x='delivery_status', order=order, palette='Set2')
plt.title('Delivery Status Distribution', fontsize=14, fontweight='bold')
plt.xlabel('')
plt.xticks(rotation=15)
plt.tight_layout()
plt.savefig('task2_eda/plots/01_delivery_status.png', dpi=140)
plt.close()

# 2. Late Delivery Risk Pie
plt.figure(figsize=(7, 5))
counts = df['late_delivery_risk'].value_counts()
plt.pie(counts, labels=['On Time (0)', 'Late Risk (1)'],
        autopct='%1.1f%%', colors=['#2ecc71', '#e74c3c'],
        startangle=90, explode=(0, 0.05))
plt.title('Late Delivery Risk Proportion', fontsize=14, fontweight='bold')
plt.tight_layout()
plt.savefig('task2_eda/plots/02_late_risk_pie.png', dpi=140)
plt.close()

# 3. Days for shipping real distribution
plt.figure(figsize=(9, 5))
sns.histplot(df['days_for_shipping_real'], bins=15, kde=True, color='steelblue')
plt.title('Distribution of Actual Shipping Days', fontsize=14, fontweight='bold')
plt.xlabel('Days for Shipping (Real)')
plt.tight_layout()
plt.savefig('task2_eda/plots/03_shipping_days_dist.png', dpi=140)
plt.close()

# 4. Boxplot - Days by Shipping Mode
plt.figure(figsize=(9, 5))
sns.boxplot(data=df, x='shipping_mode', y='days_for_shipping_real', palette='Set3')
plt.title('Actual Shipping Days by Shipping Mode', fontsize=14, fontweight='bold')
plt.xlabel('Shipping Mode')
plt.ylabel('Days for Shipping (Real)')
plt.tight_layout()
plt.savefig('task2_eda/plots/04_days_by_mode.png', dpi=140)
plt.close()

# 5. Late rate by Shipping Mode
late_by_mode = df.groupby('shipping_mode')['late_delivery_risk'].mean().sort_values(ascending=False)
plt.figure(figsize=(9, 5))
sns.barplot(x=late_by_mode.index, y=late_by_mode.values, palette='YlOrRd')
plt.title('Late Delivery Rate by Shipping Mode', fontsize=14, fontweight='bold')
plt.ylabel('Late Delivery Rate')
plt.ylim(0, 1)
for i, v in enumerate(late_by_mode.values):
    plt.text(i, v + 0.02, f'{v*100:.1f}%', ha='center', fontsize=10)
plt.tight_layout()
plt.savefig('task2_eda/plots/05_late_by_mode.png', dpi=140)
plt.close()

# 6. Late rate by Market
late_by_market = df.groupby('market')['late_delivery_risk'].mean().sort_values(ascending=False)
plt.figure(figsize=(9, 5))
sns.barplot(x=late_by_market.index, y=late_by_market.values, palette='viridis')
plt.title('Late Delivery Rate by Market', fontsize=14, fontweight='bold')
plt.ylabel('Late Delivery Rate')
plt.ylim(0, 1)
plt.xticks(rotation=20)
plt.tight_layout()
plt.savefig('task2_eda/plots/06_late_by_market.png', dpi=140)
plt.close()

# 7. Correlation Heatmap
num_cols = ['days_for_shipping_real', 'days_for_shipment_scheduled',
            'benefit_per_order', 'sales_per_customer', 'late_delivery_risk',
            'order_item_quantity', 'sales', 'order_item_discount',
            'order_item_profit_ratio']
plt.figure(figsize=(10, 8))
corr = df[num_cols].corr()
sns.heatmap(corr, annot=True, cmap='coolwarm', center=0, fmt='.2f', square=True)
plt.title('Correlation Heatmap of Key Numerical Features', fontsize=14, fontweight='bold')
plt.tight_layout()
plt.savefig('task2_eda/plots/07_correlation.png', dpi=140)
plt.close()

# 8. Monthly Order Volume
monthly = df.groupby('order_month').size()
plt.figure(figsize=(12, 5))
monthly.plot(kind='line', marker='o', color='teal')
plt.title('Monthly Order Volume Trend', fontsize=14, fontweight='bold')
plt.xlabel('Month')
plt.ylabel('Number of Orders')
plt.xticks(rotation=45)
plt.tight_layout()
plt.savefig('task2_eda/plots/08_monthly_volume.png', dpi=140)
plt.close()

# 9. Scheduled vs Actual (sample for speed)
sample = df.sample(3000, random_state=42)
plt.figure(figsize=(8, 6))
sns.scatterplot(data=sample, x='days_for_shipment_scheduled',
                y='days_for_shipping_real', hue='late_delivery_risk',
                alpha=0.5, palette={0: 'green', 1: 'red'})
plt.plot([0, 10], [0, 10], 'k--', alpha=0.5, label='Perfect Schedule')
plt.title('Scheduled vs Actual Shipping Days', fontsize=14, fontweight='bold')
plt.xlabel('Days Scheduled')
plt.ylabel('Days Real')
plt.tight_layout()
plt.savefig('task2_eda/plots/09_scheduled_vs_real.png', dpi=140)
plt.close()

# 10. Late rate by Customer Segment
late_seg = df.groupby('customer_segment')['late_delivery_risk'].mean().sort_values(ascending=False)
plt.figure(figsize=(8, 5))
sns.barplot(x=late_seg.index, y=late_seg.values, palette='muted')
plt.title('Late Delivery Rate by Customer Segment', fontsize=14, fontweight='bold')
plt.ylabel('Late Delivery Rate')
plt.ylim(0, 1)
plt.tight_layout()
plt.savefig('task2_eda/plots/10_late_by_segment.png', dpi=140)
plt.close()

print("\nAll 10 plots saved in task2_eda/plots/")
print("EDA completed successfully!")