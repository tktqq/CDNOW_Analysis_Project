# -*- coding: utf-8 -*-
"""
CDNOW Deep Analysis Step 2: Purchase Interval + Time Granularity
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
df['dow'] = df['date'].dt.dayofweek  # 0=Mon
df['hour'] = 12  # no hour data, placeholder
df['week_num'] = df['date'].dt.isocalendar().week.astype(int)
df['year'] = df['date'].dt.year
df['month'] = df['date'].dt.to_period('M')
df['ym'] = df['year'].astype(str) + '-' + df['month'].dt.month.astype(str).str.zfill(2)

print('='*100)
print('Step 2: Purchase Interval Analysis + Time Granularity')
print('='*100)

# ========== 2A. Day-of-week effect ==========
print('\n--- 2A. Day-of-week Purchase Distribution ---')
dow_names = ['Monday','Tuesday','Wednesday','Thursday','Friday','Saturday','Sunday']
dow_counts = df.groupby('dow').size()
dow_revenue = df.groupby('dow')['amount'].sum()
dow_aov = df.groupby('dow')['amount'].mean()
print(f'{"Day":12s} {"Orders":>8s} {"%":>7s} {"Revenue":>12s} {"Rev%":>7s} {"AOV":>8s}')
print('-'*55)
for d in range(7):
    print(f'{dow_names[d]:12s} {dow_counts[d]:>8d} {dow_counts[d]/len(df)*100:>6.1f}% ${dow_revenue[d]:>9,.0f} {dow_revenue[d]/df["amount"].sum()*100:>6.1f}% ${dow_aov[d]:>7.2f}')

# Chi-square: are orders uniformly distributed across days?
chi2_dow, p_dow = stats.chisquare(dow_counts.values)
print(f'  Chi-square test for uniform distribution: chi2={chi2_dow:.2f}, p={p_dow:.6f} -> {"NOT uniform (weekend effect exists)" if p_dow<0.05 else "Uniform distribution"}')

# ========== 2B. Purchase interval analysis ==========
print('\n--- 2B. Purchase Interval between consecutive purchases ---')
user_orders = df.sort_values(['user_id','date']).groupby('user_id')['date'].apply(list).reset_index()
all_intervals = []
for _, row in user_orders.iterrows():
    dates = row['date']
    for i in range(1, len(dates)):
        all_intervals.append((dates[i] - dates[i-1]).days)

intervals = pd.Series(all_intervals)
print(f'Total intervals: {len(intervals)}')
print(f'Mean: {intervals.mean():.1f} days')
print(f'Median: {intervals.median():.1f} days')
print(f'Std: {intervals.std():.1f} days')
print(f'P25: {intervals.quantile(0.25):.1f} days')
print(f'P75: {intervals.quantile(0.75):.1f} days')
print(f'P90: {intervals.quantile(0.90):.1f} days')
print(f'Min: {intervals.min()} days, Max: {intervals.max()} days')

# Interval distribution buckets
print(f'\nInterval distribution:')
buckets = [(0,7,'Within 1 week'), (8,14,'1-2 weeks'), (15,30,'2-4 weeks'),
           (31,60,'1-2 months'), (61,90,'2-3 months'), (91,180,'3-6 months'),
           (181,365,'6-12 months'), (366,9999,'Over 1 year')]
for lo, hi, label in buckets:
    cnt = ((intervals >= lo) & (intervals <= hi)).sum()
    print(f'  {label:20s}: {cnt:>6d} ({cnt/len(intervals)*100:>5.1f}%)')

# ========== 2C. Time to 2nd purchase (detailed) ==========
print('\n--- 2C. Time from 1st to 2nd Purchase (detailed) ---')
user_orders2 = df.sort_values(['user_id','date']).groupby('user_id')['date'].apply(list).reset_index()
second_times = []
for _, row in user_orders2.iterrows():
    dates = row['date']
    if len(dates) >= 2:
        second_times.append((dates[1] - dates[0]).days)
st = pd.Series(second_times)
print(f'Users with 2+ purchases: {len(st)}')
print(f'Mean: {st.mean():.1f} days, Median: {st.median():.1f} days')
print(f'P25: {st.quantile(0.25):.1f}, P75: {st.quantile(0.75):.1f}')
print(f'Within 3 days: {(st<=3).sum()} ({(st<=3).sum()/len(st)*100:.1f}%)')
print(f'Within 7 days: {(st<=7).sum()} ({(st<=7).sum()/len(st)*100:.1f}%)')
print(f'Within 14 days: {(st<=14).sum()} ({(st<=14).sum()/len(st)*100:.1f}%)')
print(f'Within 30 days: {(st<=30).sum()} ({(st<=30).sum()/len(st)*100:.1f}%)')
print(f'Within 60 days: {(st<=60).sum()} ({(st<=60).sum()/len(st)*100:.1f}%)')
print(f'Within 90 days: {(st<=90).sum()} ({(st<=90).sum()/len(st)*100:.1f}%)')

# ========== 2D. "Churn threshold" analysis ==========
print('\n--- 2D. Churn Threshold Analysis ---')
# What's the gap after which a user is unlikely to return?
# For each user, look at the max gap between consecutive purchases
max_gaps = []
for _, row in user_orders.iterrows():
    dates = row['date']
    if len(dates) >= 2:
        gaps = [(dates[i] - dates[i-1]).days for i in range(1, len(dates))]
        max_gaps.append(max(gaps))
mg = pd.Series(max_gaps)
print(f'Users with 2+ purchases: {len(mg)}')
print(f'Max gap: Mean={mg.mean():.1f}d, Median={mg.median():.1f}d, P90={mg.quantile(0.90):.1f}d')
# If a user's max gap exceeds 180 days, what % of them eventually return?
returned_after_180 = 0
total_with_180_gap = 0
for _, row in user_orders.iterrows():
    dates = row['date']
    if len(dates) >= 2:
        gaps = [(dates[i] - dates[i-1]).days for i in range(1, len(dates))]
        if max(gaps) > 180:
            total_with_180_gap += 1
            # If they had a purchase after the 180-day gap, they "returned"
            if len([g for g in gaps if g > 180]) > 0:
                # Check if there's a purchase after the gap
                # The last purchase date is after the gap, so they returned
                returned_after_180 += 1
print(f'Users with a >180d gap: {total_with_180_gap}')
print(f'Returned after >180d gap: {returned_after_180} ({returned_after_180/total_with_180_gap*100:.1f}% if any)')

# Better approach: what % of users who have a gap > X days ever purchase again?
print('\nGap threshold analysis (what gap predicts churn?):')
for threshold in [30, 60, 90, 120, 150, 180, 270, 365]:
    ever_returned = 0
    at_risk = 0
    for _, row in user_orders.iterrows():
        dates = row['date']
        if len(dates) < 2: continue
        gaps = [(dates[i] - dates[i-1]).days for i in range(1, len(dates))]
        # Find the first gap > threshold
        found_gap = False
        for i, g in enumerate(gaps):
            if g > threshold:
                found_gap = True
                at_risk += 1
                # Did they purchase after this gap?
                if i + 1 < len(dates):  # There's a purchase after this gap
                    ever_returned += 1
                break
    if at_risk > 0:
        print(f'  Gap > {threshold:3d}d: {at_risk:>5d} users at risk, {ever_returned:>5d} returned ({ever_returned/at_risk*100:.1f}%)')

# ========== 2E. Monthly active user breakdown ==========
print('\n--- 2E. Monthly Active User Breakdown ---')
# For each month, what % of active users are new vs returning
fp = df.groupby('user_id')['month'].min().reset_index()
fp.columns = ['user_id','first_month']
df2 = df.merge(fp, on='user_id')
df2['is_new'] = df2['month'] == df2['first_month']

for m in sorted(df2['month'].unique()):
    sub = df2[df2['month']==m]
    total = sub['user_id'].nunique()
    new = sub[sub['is_new']]['user_id'].nunique()
    repeat = total - new
    new_rev = sub[sub['is_new']]['amount'].sum()
    rep_rev = sub[~sub['is_new']]['amount'].sum()
    print(f'  {m}: active={total:>5d}, new={new:>5d}({new/total*100:>5.1f}% if new>0 else 0%), repeat={repeat:>5d}({repeat/total*100:>5.1f}%), new_rev=${new_rev:>8,.0f}, rep_rev=${rep_rev:>8,.0f}')

print('\n' + '='*100)
print('Step 2 complete: Purchase interval + time granularity')
print('='*100)