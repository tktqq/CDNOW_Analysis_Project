# -*- coding: utf-8 -*-
"""
CDNOW Deep Analysis Step 3: User Lifecycle Stages + Silent-Return Pattern
"""
import sys, io
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')
import pandas as pd, numpy as np, warnings
warnings.filterwarnings('ignore')

cols = ['user_id','date','quantity','price']
df = pd.read_csv(r'D:\temp\CDNOW_master.txt', sep='\s+', names=cols, dtype={'user_id':str})
df['date'] = pd.to_datetime(df['date'], format='%Y%m%d')
df['amount'] = df['quantity'] * df['price']
df['month'] = df['date'].dt.to_period('M')

max_date = df['date'].max()
min_date = df['date'].min()

# User-level features
freq = df.groupby('user_id').agg(
    orders=('date','count'), total_spent=('amount','sum'),
    first_date=('date','min'), last_date=('date','max')
).reset_index()
freq['lifetime'] = (freq['last_date'] - freq['first_date']).dt.days
freq['recency'] = (max_date - freq['last_date']).dt.days

# ============================================================
# 3A. User Lifecycle Stage Classification
# ============================================================
print('='*100)
print('3A. User Lifecycle Stage Classification')
print('='*100)

# Calculate purchase intervals for each user
user_orders = df.sort_values(['user_id','date']).groupby('user_id')['date'].apply(list).reset_index()

def classify_lifecycle(row):
    orders = row['orders']
    lifetime = row['lifetime']
    recency = row['recency']

    if orders == 1:
        return '1-Single Purchase (One-hit)'
    if orders == 2:
        # Two purchases: check if they came back quickly or had a long gap
        return '2-Early Repeat (2 purchases)'

    # 3+ purchases: examine the interval trend
    return '3-Repeat Buyer (3+)'

freq['lifecycle_stage'] = freq.apply(classify_lifecycle, axis=1)

# More detailed classification based on interval patterns
def detailed_lifecycle(row):
    uid = row['user_id']
    orders = row['orders']
    lifetime = row['lifetime']

    if orders == 1:
        return 'One-time Buyer'

    # Get the user's purchase dates
    dates = user_orders[user_orders['user_id']==uid]['date'].values
    if len(dates) == 0: return 'Unknown'
    dates = dates[0]

    if len(dates) == 1:
        return 'One-time Buyer'

    # Calculate intervals
    intervals = [(dates[i] - dates[i-1]).days for i in range(1, len(dates))]
    avg_interval = np.mean(intervals) if intervals else 0
    last_interval = intervals[-1] if intervals else 0

    # Check if intervals are shrinking (engaged) or expanding (disengaging)
    if len(intervals) >= 3:
        first_half = np.mean(intervals[:len(intervals)//2])
        second_half = np.mean(intervals[len(intervals)//2:])
        if second_half < first_half * 0.8:
            return 'Engaging (intervals shrinking)'
        elif second_half > first_half * 1.2:
            return 'Disengaging (intervals expanding)'
        else:
            return 'Stable (consistent intervals)'
    elif len(intervals) == 2:
        if intervals[1] <= intervals[0] * 0.8:
            return 'Engaging Early'
        elif intervals[1] >= intervals[0] * 1.2:
            return 'Disengaging Early'
        else:
            return 'Stable Early'
    else:  # 1 interval
        return 'Early Repeat'

freq['lifecycle_detail'] = freq.apply(detailed_lifecycle, axis=1)

# Report lifecycle distribution
print('\nLifecycle Stage Distribution:')
lc_dist = freq['lifecycle_detail'].value_counts()
for stage, cnt in lc_dist.items():
    rev = freq[freq['lifecycle_detail']==stage]['total_spent'].sum()
    print(f'  {stage:40s}: {cnt:>6d} users ({cnt/len(freq)*100:>5.1f}%), rev=${rev:>9,.0f} ({rev/freq["total_spent"].sum()*100:>5.1f}%)')

# Engaging vs Disengaging analysis
print('\nEngaging vs Disengaging Users (3+ purchases):')
engaging = freq[freq['lifecycle_detail']=='Engaging (intervals shrinking)']
disengaging = freq[freq['lifecycle_detail']=='Disengaging (intervals expanding)']
stable = freq[freq['lifecycle_detail']=='Stable (consistent intervals)']
print(f'  Engaging:    {len(engaging):>5d} users, avg_orders={engaging["orders"].mean():.1f}, avg_spend=${engaging["total_spent"].mean():.0f}')
print(f'  Disengaging: {len(disengaging):>5d} users, avg_orders={disengaging["orders"].mean():.1f}, avg_spend=${disengaging["total_spent"].mean():.0f}')
print(f'  Stable:      {len(stable):>5d} users, avg_orders={stable["orders"].mean():.1f}, avg_spend=${stable["total_spent"].mean():.0f}')

# ============================================================
# 3B. Silent-Return Pattern Analysis
# ============================================================
print('\n' + '='*100)
print('3B. Silent-Return Pattern Analysis')
print('='*100)

# Who are the "silent" users (went >90 days without buying)?
# Did they return? If yes, what triggered it?

# Define "silent": a gap > 90 days between two consecutive purchases
silent_return_info = []
for _, row in user_orders.iterrows():
    uid = row['user_id']
    dates = row['date']
    if len(dates) < 2: continue
    intervals = [(dates[i] - dates[i-1]).days for i in range(1, len(dates))]
    # Find all silent gaps
    for i, gap in enumerate(intervals):
        if gap > 90:
            gap_start = dates[i]     # The purchase before the gap
            gap_end = dates[i+1]     # The purchase after the gap (if any)
            silent_return_info.append({
                'user_id': uid,
                'gap_days': gap,
                'gap_start': gap_start,
                'gap_end': gap_end,
                'purchase_before_gap': i+1,  # Which purchase number
                'purchase_after_gap': i+2,
                'amount_before': df[(df['user_id']==uid) & (df['date']==gap_start)]['amount'].sum(),
                'amount_after': df[(df['user_id']==uid) & (df['date']==gap_end)]['amount'].sum(),
            })

silret = pd.DataFrame(silent_return_info)
print(f'Total silent gaps (>90 days): {len(silret)}')
print(f'Users with silent gaps: {silret["user_id"].nunique()}')

# Did users spend more or less after returning?
avg_before = silret['amount_before'].mean()
avg_after = silret['amount_after'].mean()
print(f'\nAvg order amount BEFORE gap: ${avg_before:.2f}')
print(f'Avg order amount AFTER return: ${avg_after:.2f}')
print(f'Change: {((avg_after/avg_before)-1)*100:+.1f}%')

# How long is the typical silent gap?
print(f'\nSilent gap distribution:')
print(f'  Mean: {silret["gap_days"].mean():.1f} days')
print(f'  Median: {silret["gap_days"].median():.1f} days')
print(f'  P25: {silret["gap_days"].quantile(0.25):.1f}, P75: {silret["gap_days"].quantile(0.75):.1f}')
print(f'  91-120d: {((silret["gap_days"]>90)&(silret["gap_days"]<=120)).sum()} ({((silret["gap_days"]>90)&(silret["gap_days"]<=120)).sum()/len(silret)*100:.1f}%)')
print(f'  121-180d: {((silret["gap_days"]>120)&(silret["gap_days"]<=180)).sum()} ({((silret["gap_days"]>120)&(silret["gap_days"]<=180)).sum()/len(silret)*100:.1f}%)')
print(f'  181-365d: {((silret["gap_days"]>180)&(silret["gap_days"]<=365)).sum()} ({((silret["gap_days"]>180)&(silret["gap_days"]<=365)).sum()/len(silret)*100:.1f}%)')
print(f'  >365d: {(silret["gap_days"]>365).sum()} ({(silret["gap_days"]>365).sum()/len(silret)*100:.1f}%)')

# By which purchase number do users typically go silent?
print(f'\nSilent gap by purchase number:')
for pn in sorted(silret['purchase_before_gap'].unique()):
    sub = silret[silret['purchase_before_gap']==pn]
    print(f'  After purchase #{pn}: {len(sub)} gaps, median gap={sub["gap_days"].median():.0f}d, return_AOV=${sub["amount_after"].mean():.0f}')

# Seasons of return: what months do silent users return?
silret['return_month'] = silret['gap_end'].dt.month
print(f'\nReturn month distribution (when silent users come back):')
for m in range(1, 13):
    cnt = (silret['return_month']==m).sum()
    print(f'  Month {m}: {cnt} returns ({cnt/len(silret)*100:.1f}%)')

# ============================================================
# 3C. Recency as Churn Predictor
# ============================================================
print('\n' + '='*100)
print('3C. Recency Analysis: What gap means "churned"?')
print('='*100)

# For each user, the time since their LAST purchase
# We know who never came back (because their last date is before max_date)
# The question: what recency threshold best separates "will return" from "churned"?

# Since we have complete data (we know who bought in the last month),
# users whose last purchase was near the end might not be churned yet.
# Let's look at the relationship between recency and return rate.

# Actually, for a proper churn analysis, we need a "holdout period".
# Let's use the first 12 months as training and see who returns in months 13-18.

cutoff = pd.Timestamp('1998-01-01')
early_data = df[df['date'] < cutoff]
late_data = df[(df['date'] >= cutoff) & (df['date'] <= max_date)]

# Users who bought in early period
early_users = set(early_data['user_id'])
# Their last purchase date in early period
early_last = early_data.groupby('user_id')['date'].max().reset_index()
early_last.columns = ['user_id','last_early_date']
early_last['recency_days'] = (cutoff - early_last['last_early_date']).dt.days

# Did they return in the late period?
returned_in_late = set(late_data['user_id'])
early_last['returned'] = early_last['user_id'].isin(returned_in_late)

print(f'\nHoldout analysis (train: 1997, test: 1998 Jan-Jun):')
print(f'Early-period buyers: {len(early_last)}')
print(f'Returned in late period: {early_last["returned"].sum()} ({early_last["returned"].sum()/len(early_last)*100:.1f}%)')

# What recency predicts churn?
print(f'\nReturn rate by recency bucket (as of 1998-01-01):')
for lo, hi, label in [(0,30,'0-30d'), (31,60,'31-60d'), (61,90,'61-90d'),
                        (91,120,'91-120d'), (121,150,'121-150d'), (151,180,'151-180d'),
                        (181,270,'181-270d'), (271,365,'271-365d'), (366,9999,'366d+')]:
    sub = early_last[(early_last['recency_days']>=lo) & (early_last['recency_days']<=hi)]
    if len(sub) == 0: continue
    ret = sub['returned'].sum()
    print(f'  Recency {label:10s}: {len(sub):>5d} users, {ret:>4d} returned ({ret/len(sub)*100:>5.1f}%)')

# Best churn threshold: find the point where return rate drops below 10%
print(f'\nOptimal churn threshold (return rate < 10%):')
for threshold in [60, 90, 120, 150, 180, 210, 240, 270, 300, 360]:
    sub = early_last[early_last['recency_days'] > threshold]
    ret = sub['returned'].sum()
    rate = ret/len(sub)*100
    if rate < 10:
        print(f'  Recency > {threshold:3d}d: {len(sub):>5d} users, {ret:>4d} returned ({rate:.1f}%) -> CHURN THRESHOLD')
        break
    else:
        print(f'  Recency > {threshold:3d}d: {len(sub):>5d} users, {ret:>4d} returned ({rate:.1f}%)')

print('\n' + '='*100)
print('Step 3 complete: Lifecycle stages + Silent-return + Churn threshold')
print('='*100)