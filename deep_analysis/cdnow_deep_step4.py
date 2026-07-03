# -*- coding: utf-8 -*-
"""
CDNOW Deep Analysis Step 4: Purchase Sequence + High vs Regular User Separation
"""
import sys, io
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')
import pandas as pd, numpy as np, warnings
warnings.filterwarnings('ignore')

cols = ['user_id','date','quantity','price']
df = pd.read_csv(r'D:\temp\CDNOW_master.txt', sep='\s+', names=cols, dtype={'user_id':str})
df['date'] = pd.to_datetime(df['date'], format='%Y%m%d')
df['amount'] = df['quantity'] * df['price']

max_date = df['date'].max()
freq = df.groupby('user_id').agg(
    orders=('date','count'), total_spent=('amount','sum'),
    first_date=('date','min'), last_date=('date','max'),
    avg_order=('amount','mean'), max_order=('amount','max')
).reset_index()
freq['recency'] = (max_date - freq['last_date']).dt.days
freq['lifetime'] = (freq['last_date'] - freq['first_date']).dt.days

# Sort users by purchase sequence
df_sorted = df.sort_values(['user_id','date']).copy()
df_sorted['purchase_num'] = df_sorted.groupby('user_id').cumcount() + 1

print('='*100)
print('4A. Purchase Sequence Analysis (N-th order patterns)')
print('='*100)

# ============================================================
# 4A. Price trend by purchase sequence
# ============================================================
print('\n--- Price Trend: First 10 Orders by User ---')
seq_stats = df_sorted[df_sorted['purchase_num'] <= 10].groupby('purchase_num')['amount'].agg(['mean','median','std','count'])
for pn, row in seq_stats.iterrows():
    print(f'  Order #{pn:2d}: mean=${row["mean"]:>7.2f}, median=${row["median"]:>7.2f}, std=${row["std"]:>7.2f}, n={int(row["count"]):>6d}')

# ============================================================
# 4B. Price trend classification for each user (first 5 orders)
# ============================================================
print('\n--- Price Trend Classification (first 5 orders) ---')

def classify_price_trend(group):
    orders = group.sort_values('date')
    if len(orders) < 3:
        return 'Insufficient orders'
    amounts = orders['amount'].values[:5]  # first 5 orders
    if len(amounts) < 3:
        return 'Insufficient orders'

    # Trend: compare first 2 vs last 2
    first_half = np.mean(amounts[:2])
    second_half = np.mean(amounts[-2:])
    ratio = second_half / first_half if first_half > 0 else 1

    if ratio > 1.2:
        return 'Up-trend (spending more)'
    elif ratio < 0.8:
        return 'Down-trend (spending less)'
    else:
        return 'Stable'

price_trends = df_sorted.groupby('user_id').apply(classify_price_trend).reset_index()
price_trends.columns = ['user_id','price_trend']
trend_dist = price_trends['price_trend'].value_counts()
print(f'{"Trend":35s} {"Users":>8s} {"%":>7s}')
print('-'*50)
for trend, cnt in trend_dist.items():
    sub_users = freq[freq['user_id'].isin(price_trends[price_trends['price_trend']==trend]['user_id'])]
    rev = sub_users['total_spent'].sum()
    print(f'{trend:35s} {cnt:>8d} {cnt/len(price_trends)*100:>6.1f}%')

# Cross-tab: price trend vs total spend
print('\n--- Price Trend vs User Value ---')
for trend in ['Up-trend (spending more)', 'Down-trend (spending less)', 'Stable']:
    sub_ids = set(price_trends[price_trends['price_trend']==trend]['user_id'])
    sub = freq[freq['user_id'].isin(sub_ids)]
    if len(sub) == 0: continue
    print(f'  {trend:30s}: n={len(sub):>5d}, avg_orders={sub["orders"].mean():.1f}, avg_spend=${sub["total_spent"].mean():.0f}, avg_AOV=${sub["avg_order"].mean():.0f}')

# ============================================================
# 4C. High-Value vs Regular User Separation
# ============================================================
print('\n' + '='*100)
print('4C. High-Value vs Regular User Separation')
print('='*100)

# Define segments based on total spend
freq_sorted = freq.sort_values('total_spent', ascending=False)
n = len(freq_sorted)

freq_sorted['value_segment'] = 'Regular'
freq_sorted['value_segment'].iloc[:int(n*0.01)] = 'Premium (Top 1%)'
freq_sorted['value_segment'].iloc[int(n*0.01):int(n*0.10)] = 'High-Value (Top 1-10%)'
freq_sorted['value_segment'].iloc[int(n*0.10):int(n*0.50)] = 'Mid-Value (Top 10-50%)'

total_rev = freq_sorted['total_spent'].sum()
print(f'\n{"Segment":25s} {"Users":>8s} {"%Users":>7s} {"Revenue":>12s} {"%Rev":>7s} {"AvgOrders":>9s} {"AvgAOV":>8s} {"AvgLifetime":>11s}')
print('-'*85)
for seg in ['Premium (Top 1%)', 'High-Value (Top 1-10%)', 'Mid-Value (Top 10-50%)', 'Regular']:
    sub = freq_sorted[freq_sorted['value_segment']==seg]
    if len(sub)==0: continue
    avg_aov = sub['total_spent'].sum() / sub['orders'].sum()
    print(f'{seg:25s} {len(sub):>8d} {len(sub)/n*100:>6.1f}% ${sub["total_spent"].sum():>9,.0f} {sub["total_spent"].sum()/total_rev*100:>6.1f}% {sub["orders"].mean():>8.1f} ${avg_aov:>6.0f} {sub["lifetime"].mean():>8.0f}d')

# ============================================================
# 4D. Premium User Profile
# ============================================================
print('\n--- Premium User Profile (Top 1%) ---')
premium = freq_sorted[freq_sorted['value_segment']=='Premium (Top 1%)']
regular = freq_sorted[freq_sorted['value_segment']=='Regular']
high = freq_sorted[freq_sorted['value_segment']=='High-Value (Top 1-10%)']

print(f'Premium users count: {len(premium)}')
print(f'Avg orders: {premium["orders"].mean():.1f} (vs High-Value: {high["orders"].mean():.1f}, Regular: {regular["orders"].mean():.1f})')
print(f'Avg total spend: ${premium["total_spent"].mean():.0f} (vs High-Value: ${high["total_spent"].mean():.0f}, Regular: ${regular["total_spent"].mean():.0f})')
print(f'Avg AOV: ${premium["total_spent"].sum()/premium["orders"].sum():.0f} (vs High-Value: ${high["total_spent"].sum()/high["orders"].sum():.0f}, Regular: ${regular["total_spent"].sum()/regular["orders"].sum():.0f})')
print(f'Avg lifetime: {premium["lifetime"].mean():.0f}d (vs High-Value: {high["lifetime"].mean():.0f}d, Regular: {regular["lifetime"].mean():.0f}d)')
print(f'Avg recency: {premium["recency"].mean():.0f}d (vs High-Value: {high["recency"].mean():.0f}d, Regular: {regular["recency"].mean():.0f}d)')

# Check for B2B-like behavior
print(f'\nUsers with max single order > $5,000: {(df_sorted.groupby("user_id")["amount"].max() > 5000).sum()}')
print(f'Users with max single order > $10,000: {(df_sorted.groupby("user_id")["amount"].max() > 10000).sum()}')
print(f'Users with max single order > $20,000: {(df_sorted.groupby("user_id")["amount"].max() > 20000).sum()}')

# Split B2C vs B2B-like (if any order > $5,000)
big_spenders = set(df_sorted[df_sorted['amount'] > 5000]['user_id'])
print(f'\n--- B2C vs B2B-like Separation ---')
print(f'Users with any order > $5,000: {len(big_spenders)} ({len(big_spenders)/n*100:.2f}%)')
b2b = freq[freq['user_id'].isin(big_spenders)]
b2c = freq[~freq['user_id'].isin(big_spenders)]
print(f'B2B-like (>$5K order): {len(b2b)} users, avg_orders={b2b["orders"].mean():.1f}, avg_spend=${b2b["total_spent"].mean():.0f}, revenue=${b2b["total_spent"].sum():,.0f} ({b2b["total_spent"].sum()/total_rev*100:.1f}%)')
print(f'B2C (all orders <=$5K): {len(b2c)} users, avg_orders={b2c["orders"].mean():.1f}, avg_spend=${b2c["total_spent"].mean():.0f}, revenue=${b2c["total_spent"].sum():,.0f} ({b2c["total_spent"].sum()/total_rev*100:.1f}%)')

# ============================================================
# 4E. Revenue Concentration by order value
# ============================================================
print('\n--- Revenue Concentration by Order Value Segments ---')
df_sorted['order_tier'] = pd.cut(df_sorted['amount'],
    bins=[0, 20, 50, 100, 200, 500, 1000, 5000, 100000],
    labels=['<$20','$20-50','$50-100','$100-200','$200-500','$500-1K','$1K-5K','>$5K'])
tier_stats = df_sorted.groupby('order_tier', observed=True).agg(orders=('amount','count'), revenue=('amount','sum')).reset_index()
tier_stats['order_pct'] = tier_stats['orders'] / tier_stats['orders'].sum() * 100
tier_stats['rev_pct'] = tier_stats['revenue'] / tier_stats['revenue'].sum() * 100
print(f'{"Tier":12s} {"Orders":>8s} {"Ord%":>7s} {"Revenue":>12s} {"Rev%":>7s} {"AOV":>8s}')
print('-'*55)
for _, r in tier_stats.iterrows():
    aov = r['revenue']/r['orders']
    print(f'{r["order_tier"]:12s} {r["orders"]:>8d} {r["order_pct"]:>6.1f}% ${r["revenue"]:>9,.0f} {r["rev_pct"]:>6.1f}% ${aov:>7.0f}')

print('\n' + '='*100)
print('Step 4 complete: Purchase sequence + High/Regular separation')
print('='*100)