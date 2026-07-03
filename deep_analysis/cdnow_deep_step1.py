# -*- coding: utf-8 -*-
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
freq = df.groupby('user_id').agg(
    orders=('date','count'), total_spent=('amount','sum'),
    first_date=('date','min'), last_date=('date','max')
).reset_index()
freq['recency'] = (max_date - freq['last_date']).dt.days
total_rev = freq['total_spent'].sum()
total_users = len(freq)

# ========== RFM 8类分层 ==========
r_labels = ['4-low','3-midlow','2-midhigh','1-high']
f_labels = ['1-low','2-midlow','3-midhigh','4-high']
m_labels = ['1-low','2-midlow','3-midhigh','4-high']

freq['R'] = pd.qcut(freq['recency'], 4, labels=r_labels)
freq['F'] = pd.qcut(freq['orders'].rank(method='first'), 4, labels=f_labels)
freq['M'] = pd.qcut(freq['total_spent'].rank(method='first'), 4, labels=m_labels)

def rfm_classify(row):
    r = str(row['R'])[0]; f = str(row['F'])[0]; m = str(row['M'])[0]
    if r in ['1','2'] and f in ['3','4'] and m in ['3','4']: return 'HighValue'
    if r in ['1','2'] and f in ['3','4'] and m in ['1','2']: return 'HighFreq_LowSpend'
    if r in ['3','4'] and m in ['3','4'] and f in ['1','2']: return 'HighSpend_LowFreq'
    if r in ['1','2'] and f in ['1','2'] and m in ['3','4']: return 'Potential_Value'
    if r in ['1','2'] and f in ['1','2'] and m in ['1','2']: return 'New_LowValue'
    if r in ['3','4'] and f in ['3','4'] and m in ['1','2']: return 'Freq_LowSpend'
    if r in ['3','4'] and f in ['1','2'] and m in ['1','2']: return 'Churned_LowValue'
    return 'Churned_HighValue'

freq['segment'] = freq.apply(rfm_classify, axis=1)

seg_order = ['HighValue','HighFreq_LowSpend','HighSpend_LowFreq','Churned_HighValue',
             'Potential_Value','New_LowValue','Freq_LowSpend','Churned_LowValue']

print('='*100)
print('RFM 8-Segment Classification')
print('='*100)
print(f'{"Segment":25s} {"Users":>8s} {"%":>7s} {"Revenue":>12s} {"Rev%":>8s} {"Avg$":>8s} {"AvgOrd":>7s} {"R_med":>6s} {"F_med":>5s} {"M_med":>8s}')
print('-'*100)
for seg in seg_order:
    sub = freq[freq['segment']==seg]
    if len(sub)==0: continue
    n = len(sub); rev = sub['total_spent'].sum()
    print(f'{seg:25s} {n:>8d} {n/total_users*100:>6.1f}% ${rev:>9,.0f} {rev/total_rev*100:>7.1f}% ${sub["total_spent"].mean():>7.0f} {sub["orders"].mean():>6.1f} {sub["recency"].median():>5.0f} {sub["orders"].median():>5.0f} ${sub["total_spent"].median():>7.0f}')

print('='*100)

# ========== Statistical Tests ==========
print('\n' + '='*100)
print('Statistical Significance Tests')
print('='*100)

fp = df.groupby('user_id')['month'].min().reset_index()
fp.columns = ['user_id','first_month']
df2 = df.merge(fp, on='user_id')
df2['month_offset'] = ((df2['month'].dt.year - df2['first_month'].dt.year)*12 + (df2['month'].dt.month - df2['first_month'].dt.month))

# 1. Chi-square: 12-month retention, Cohort 1 vs 3
print('\n[Chi-square] 12mo retention: Cohort 1997-01 vs 1997-03')
c1 = set(fp[fp['first_month']=='1997-01']['user_id'])
c3 = set(fp[fp['first_month']=='1997-03']['user_id'])
c1r = len(set(df2[(df2['user_id'].isin(c1)) & (df2['month_offset']==12)]['user_id']))
c3r = len(set(df2[(df2['user_id'].isin(c3)) & (df2['month_offset']==12)]['user_id']))
print(f'  Cohort 01: {c1r}/{len(c1)} = {c1r/len(c1)*100:.2f}%')
print(f'  Cohort 03: {c3r}/{len(c3)} = {c3r/len(c3)*100:.2f}%')
ct = [[c1r, len(c1)-c1r], [c3r, len(c3)-c3r]]
chi2, p, dof, _ = stats.chi2_contingency(ct)
print(f'  chi2={chi2:.4f}, p={p:.4f} -> {"SIGNIFICANT (p<0.05)" if p<0.05 else "NOT significant (p>=0.05)"}')

# 2. Chi-square: 3 cohorts, 1st month retention
print('\n[Chi-square] 1mo retention across 3 cohorts')
rows = []
for cname in ['1997-01','1997-02','1997-03']:
    cu = set(fp[fp['first_month']==cname]['user_id'])
    r1 = len(set(df2[(df2['user_id'].isin(cu)) & (df2['month_offset']==1)]['user_id']))
    rows.append([r1, len(cu)-r1])
    print(f'  {cname}: {r1}/{len(cu)} = {r1/len(cu)*100:.2f}%')
chi2_3, p_3, _, _ = stats.chi2_contingency(rows)
print(f'  chi2={chi2_3:.4f}, p={p_3:.4f} -> {"SIGNIFICANT (p<0.05)" if p_3<0.05 else "NOT significant (p>=0.05)"}')

# 3. Mann-Whitney: High freq vs low freq AOV
print('\n[Mann-Whitney U] AOV: High-freq(>5) vs Low-freq(2-5)')
hf = freq[freq['orders']>5]; lf = freq[(freq['orders']>=2)&(freq['orders']<=5)]
hf_aov = hf['total_spent']/hf['orders']; lf_aov = lf['total_spent']/lf['orders']
u_s, p_u = stats.mannwhitneyu(hf_aov, lf_aov, alternative='two-sided')
print(f'  High-freq(>5): n={len(hf)}, mean=${hf_aov.mean():.2f}, med=${hf_aov.median():.2f}')
print(f'  Low-freq(2-5): n={len(lf)}, mean=${lf_aov.mean():.2f}, med=${lf_aov.median():.2f}')
print(f'  U={u_s:.0f}, p={p_u:.6f} -> {"SIGNIFICANT (p<0.05)" if p_u<0.05 else "NOT significant (p>=0.05)"}')

# 4. Pearson correlation
print('\n[Pearson] Orders vs Total Spend')
r_p, p_p = stats.pearsonr(freq['orders'], freq['total_spent'])
rho, p_rho = stats.spearmanr(freq['orders'], freq['total_spent'])
print(f'  Pearson R={r_p:.4f}, p={p_p:.6f}, R2={r_p**2:.4f}')
print(f'  Spearman rho={rho:.4f}, p={p_rho:.6f}')

# 5. Kruskal-Wallis: AOV across RFM segments
print('\n[Kruskal-Wallis] AOV across RFM segments')
groups = [freq[freq['segment']==s]['total_spent']/freq[freq['segment']==s]['orders'] for s in seg_order if len(freq[freq['segment']==s])>0]
h_stat, p_kw = stats.kruskal(*groups)
print(f'  H={h_stat:.4f}, p={p_kw:.6f} -> {"SIGNIFICANT (p<0.05)" if p_kw<0.05 else "NOT significant"}')

print('\n' + '='*100)
print('Step 1 complete: RFM segmentation + significance tests')
print('='*100)