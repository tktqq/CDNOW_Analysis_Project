# -*- coding: utf-8 -*-
"""
CDNOW Deep Analysis Step 6: Survival Analysis + LTV Prediction
"""
import sys, io
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')
import pandas as pd, numpy as np, warnings
warnings.filterwarnings('ignore')
from scipy import stats

cols = ['user_id','date','quantity','price']
df = pd.read_csv(r'D:\temp\CDNOW_master.txt', sep='\s+', names=cols, dtype={'user_id':str})
df['date'] = pd.to_datetime(df['date'], format='%Y%m%d')
df['amount'] = df['quantity'] * df['price']
df['month'] = df['date'].dt.to_period('M')

max_date = df['date'].max()
min_date = df['date'].min()
total_months = 18

print('='*100)
print('Step 6: Survival Analysis + LTV Prediction')
print('='*100)

# ============================================================
# 6A. Survival Analysis (Kaplan-Meier style)
# ============================================================
print('\n--- 6A. Survival Analysis ---')
print('(Based on monthly retention rates)')

# Build monthly survival table
fp = df.groupby('user_id')['month'].min().reset_index()
fp.columns = ['user_id','first_month']
df2 = df.merge(fp, on='user_id')
df2['month_offset'] = ((df2['month'].dt.year - df2['first_month'].dt.year)*12 +
                        (df2['month'].dt.month - df2['first_month'].dt.month))

# For each cohort, track survival
all_survival = []
for cohort_name in ['1997-01','1997-02','1997-03']:
    cohort_users = set(fp[fp['first_month']==cohort_name]['user_id'])
    if len(cohort_users) == 0: continue

    surviving = set(cohort_users)
    survival_rates = [100.0]  # month 0

    for offset in range(1, total_months+1):
        # Users who purchased in this month
        buyers = set(df2[(df2['user_id'].isin(cohort_users)) & (df2['month_offset']==offset)]['user_id'])
        # A user "survives" if they made at least one purchase in this or any previous month
        # "Survival" in retention = still active = purchased in this specific month
        # We track: how many of the original cohort are still buying each month
        surviving_this = set(df2[(df2['user_id'].isin(cohort_users)) & (df2['month_offset']==offset)]['user_id'])
        rate = len(surviving_this) / len(cohort_users) * 100
        survival_rates.append(rate)

    for m in [0, 1, 2, 3, 6, 12]:
        print(f'  {cohort_name}: month {m} = {survival_rates[m]:.2f}%' if m < len(survival_rates) else '')

# Kaplan-Meier for ALL users combined (using first-purchase month as start)
print('\n--- Kaplan-Meier: Overall Survival Curve ---')
# "Death" event = no purchase for 90 consecutive days AND never purchased again
# This is tricky because we have right-censored data (observations end at month 18)

# Simplified: define "survival time" as the month of their LAST purchase
last_purchase_month = df.groupby('user_id')['month'].max().reset_index()
last_purchase_month.columns = ['user_id','last_month']
fp2 = fp.merge(last_purchase_month, on='user_id')
fp2['survival_months'] = (fp2['last_month'].dt.year - fp2['first_month'].dt.year) * 12 + \
                          (fp2['last_month'].dt.month - fp2['first_month'].dt.month)

print(f'\nSurvival time (months from first to last purchase):')
print(f'  Mean: {fp2["survival_months"].mean():.1f} months')
print(f'  Median: {fp2["survival_months"].median():.1f} months')
print(f'  P25: {fp2["survival_months"].quantile(0.25):.1f}, P75: {fp2["survival_months"].quantile(0.75):.1f}')

# Survival distribution
print(f'\nSurvival time distribution:')
for m in range(0, 19, 3):
    pct = (fp2['survival_months'] >= m).mean() * 100
    print(f'  Survived >= {m:2d} months: {pct:.1f}%')

# Median survival time
print(f'\nMedian survival time: {fp2["survival_months"].median():.0f} months')
print(f'(50% of users make their last purchase within {fp2["survival_months"].median():.0f} months of their first)')

# ============================================================
# 6B. LTV Prediction (Early behavior → total value)
# ============================================================
print('\n' + '='*100)
print('6B. LTV Prediction: Using first 3 months to predict lifetime value')
print('='*100)

# Use first 3 months of data (1997 Q1) to predict total 18-month spend
cutoff_3mo = pd.Timestamp('1997-04-01')
early_3mo = df[df['date'] < cutoff_3mo]
late_data = df[df['date'] >= cutoff_3mo]

# User features from first 3 months
early_feats = early_3mo.groupby('user_id').agg(
    early_orders=('date','count'),
    early_spend=('amount','sum'),
    early_avg_order=('amount','mean'),
    early_max_order=('amount','max'),
    early_quantity=('quantity','sum'),
    early_first_date=('date','min'),
    early_last_date=('date','max'),
).reset_index()

# Target: total spend in remaining 15 months
late_spend = late_data.groupby('user_id')['amount'].sum().reset_index()
late_spend.columns = ['user_id','late_spend']

# Also get the total 18-month spend
total_spend = df.groupby('user_id')['amount'].sum().reset_index()
total_spend.columns = ['user_id','total_spend']

early_feats = early_feats.merge(late_spend, on='user_id', how='left').fillna(0)
early_feats = early_feats.merge(total_spend, on='user_id', how='left')
early_feats['late_spend_pct'] = early_feats['late_spend'] / early_feats['total_spend'] * 100

print(f'Users with early (3mo) data: {len(early_feats)}')

# Simple predictive model: which early features best predict total spend?
print(f'\n--- Correlation: Early features vs Total Lifetime Value ---')
for col in ['early_orders','early_spend','early_avg_order','early_max_order','early_quantity']:
    r_val, p_val = stats.pearsonr(early_feats[col], early_feats['total_spend'])
    print(f'  {col:25s} vs Total LTV: R={r_val:.4f}, p={p_val:.6f}, R2={r_val**2:.4f}')

# Key insight: what % of users who made a 2nd purchase in first 3 months are high-value?
early_feats['had_repeat_early'] = (early_feats['early_orders'] >= 2).astype(int)
early_feats['high_value'] = (early_feats['total_spend'] >= early_feats['total_spend'].quantile(0.8)).astype(int)

print(f'\n--- Early Repeat as LTV Predictor ---')
had_repeat = early_feats[early_feats['had_repeat_early']==1]
no_repeat = early_feats[early_feats['had_repeat_early']==0]
print(f'Users who repeated within 3 months: {len(had_repeat)} ({len(had_repeat)/len(early_feats)*100:.1f}%)')
print(f'  -> High-value (top 20%): {had_repeat["high_value"].sum()} ({had_repeat["high_value"].sum()/len(had_repeat)*100:.1f}%)')
print(f'  -> Avg total LTV: ${had_repeat["total_spend"].mean():.0f}')
print(f'Users who did NOT repeat within 3 months: {len(no_repeat)} ({len(no_repeat)/len(early_feats)*100:.1f}%)')
print(f'  -> High-value (top 20%): {no_repeat["high_value"].sum()} ({no_repeat["high_value"].sum()/len(no_repeat)*100:.1f}%)')
print(f'  -> Avg total LTV: ${no_repeat["total_spend"].mean():.0f}')

# Early spend decile -> LTV
early_feats['early_spend_decile'] = pd.qcut(early_feats['early_spend'].rank(method='first'), 10, labels=False)
print(f'\n--- Early Spend Decile vs Actual LTV ---')
for d in range(10):
    sub = early_feats[early_feats['early_spend_decile']==d]
    avg_early = sub['early_spend'].mean()
    avg_total = sub['total_spend'].mean()
    avg_late = sub['late_spend'].mean()
    multiplier = avg_total / avg_early if avg_early > 0 else 0
    print(f'  Decile {d+1}: early_avg=${avg_early:>7.0f}, total_avg=${avg_total:>8.0f}, late_avg=${avg_late:>8.0f}, multiplier={multiplier:.1f}x')

# ============================================================
# 6C. Multiplier: how much does early spend predict total?
# ============================================================
print(f'\n--- LTV Prediction Formula ---')
early_spend = early_feats['early_spend']
total_ltv = early_feats['total_spend']
slope, intercept, r_val, p_val, std_err = stats.linregress(early_spend, total_ltv)
print(f'Linear regression: LTV = {slope:.4f} × Early_Spend + {intercept:.2f}')
print(f'R² = {r_val**2:.4f}')
print(f'Interpretation: Every $1 of early spend predicts ${slope:.2f} of lifetime value')

# For one-time buyers in first 3 months
single_buyers = early_feats[early_feats['early_orders']==1]
multi_buyers = early_feats[early_feats['early_orders']>=2]
print(f'\n--- One-time vs Repeat in First 3 Months ---')
print(f'Single purchase in Q1: {len(single_buyers)} users, avg LTV=${single_buyers["total_spend"].mean():.0f}')
print(f'Repeat (2+) in Q1: {len(multi_buyers)} users, avg LTV=${multi_buyers["total_spend"].mean():.0f}')
ratio = multi_buyers['total_spend'].mean() / single_buyers['total_spend'].mean()
print(f'Ratio: {ratio:.1f}x higher LTV for early repeaters')

# T-test
t_stat, p_ttest = stats.ttest_ind(multi_buyers['total_spend'], single_buyers['total_spend'], alternative='greater')
print(f'T-test: t={t_stat:.2f}, p={p_ttest:.6f} -> {"SIGNIFICANT" if p_ttest<0.05 else "NOT significant"}')

print('\n' + '='*100)
print('Step 6 complete: Survival analysis + LTV prediction')
print('='*100)