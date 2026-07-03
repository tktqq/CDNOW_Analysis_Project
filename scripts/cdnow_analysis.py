import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import warnings
warnings.filterwarnings('ignore')
import os

# ========== DATA LOAD ==========
cols = ['user_id','date','quantity','price']
df = pd.read_csv(r'D:\temp\CDNOW_master.txt', sep='\s+', names=cols, dtype={'user_id':str})
df['date'] = pd.to_datetime(df['date'], format='%Y%m%d')
df['amount'] = df['quantity'] * df['price']
df['month'] = df['date'].dt.to_period('M')

# ========== STYLE ==========
plt.rcParams.update({
    'font.family': 'Microsoft YaHei', 'font.size': 11,
    'axes.unicode_minus': False, 'figure.facecolor': '#FAFAFA',
    'axes.facecolor': '#FFFFFF', 'axes.edgecolor': '#D9D9D9',
    'axes.grid': True, 'grid.alpha': 0.3,
    'axes.titleweight': 'bold', 'axes.titlesize': 14,
})
BLUE, ORANGE, GREEN, RED, PURPLE, CYAN = '#1890FF','#FA8C16','#52C41A','#F5222D','#722ED1','#13C2C2'

outdir = r'D:\temp\cdnow_charts'
os.makedirs(outdir, exist_ok=True)

monthly = df.groupby('month').agg(
    orders=('user_id','count'), buyers=('user_id','nunique'),
    revenue=('amount','sum'), aov=('amount','mean')
).reset_index()
monthly['m'] = monthly['month'].astype(str)
mlist = monthly['m'].tolist()

# ========== CHART 1: Monthly Revenue ==========
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
ax1.bar(mlist, monthly['revenue']/1000, color=BLUE, width=0.6, edgecolor='white')
ax1.set_title('Monthly GMV', fontsize=14, fontweight='bold')
ax1.set_xlabel('Month'); ax1.set_ylabel('GMV ($1,000)')
ax1.tick_params(axis='x', rotation=45)

ax2.plot(mlist, monthly['orders'], color=ORANGE, marker='o', linewidth=2.5, markersize=6)
ax2.fill_between(range(len(mlist)), monthly['orders'], alpha=0.15, color=ORANGE)
ax2.set_title('Monthly Order Count', fontsize=14, fontweight='bold')
ax2.set_xlabel('Month'); ax2.set_ylabel('Orders')
ax2.tick_params(axis='x', rotation=45)
plt.tight_layout()
plt.savefig(f'{outdir}/01_monthly_gmv_orders.png', dpi=150, bbox_inches='tight')
plt.close()

# ========== CHART 2: AOV ==========
fig, ax = plt.subplots(figsize=(12, 4.5))
ax.plot(mlist, monthly['aov'], color=PURPLE, marker='s', linewidth=2.5, markersize=6)
ax.axhline(y=monthly['aov'].mean(), color='#8C8C8C', linestyle='--', linewidth=1, label=f'Avg ${monthly["aov"].mean():.0f}')
above = monthly['aov'] >= monthly['aov'].mean()
below = monthly['aov'] < monthly['aov'].mean()
ax.fill_between(range(len(mlist)), monthly['aov'], monthly['aov'].mean(), where=above, alpha=0.15, color=GREEN)
ax.fill_between(range(len(mlist)), monthly['aov'], monthly['aov'].mean(), where=below, alpha=0.15, color=RED)
ax.set_title('Monthly AOV Trend', fontsize=14, fontweight='bold')
ax.set_xlabel('Month'); ax.set_ylabel('AOV ($)')
ax.tick_params(axis='x', rotation=45)
ax.legend(fontsize=10)
plt.tight_layout()
plt.savefig(f'{outdir}/02_aov_trend.png', dpi=150, bbox_inches='tight')
plt.close()

# ========== CHART 3: New vs Repeat ==========
fp = df.groupby('user_id')['month'].min().reset_index()
fp.columns = ['user_id','fm']
df2 = df.merge(fp, on='user_id')
df2['is_new'] = df2['month'] == df2['fm']
monthly_type = df2.groupby(['month','is_new']).agg(buyers=('user_id','nunique')).reset_index()
monthly_type['m'] = monthly_type['month'].astype(str)
pivot = monthly_type.pivot_table(index='m', columns='is_new', values='buyers', aggfunc='sum').fillna(0)
pivot.columns = ['New','Repeat']
pivot = pivot.reindex(mlist).fillna(0)

fig, ax = plt.subplots(figsize=(12, 5))
pivot.plot(kind='bar', stacked=True, ax=ax, color=[BLUE, ORANGE], width=0.7)
ax.set_title('New vs Repeat Buyers by Month', fontsize=14, fontweight='bold')
ax.set_xlabel('Month'); ax.set_ylabel('Users')
ax.tick_params(axis='x', rotation=45)
ax.legend(fontsize=10)
ax2 = ax.twinx()
rep_rate = (pivot['Repeat'] / (pivot['New'] + pivot['Repeat']) * 100).fillna(0)
ax2.plot(range(len(rep_rate)), rep_rate.values, color=GREEN, marker='D', linewidth=2, markersize=5)
ax2.set_ylabel('Repeat %', color=GREEN)
ax2.tick_params(colors=GREEN)
plt.tight_layout()
plt.savefig(f'{outdir}/03_new_repeat.png', dpi=150, bbox_inches='tight')
plt.close()

# ========== CHART 4: Purchase Frequency ==========
freq = df.groupby('user_id').agg(orders=('date','count'), total_spent=('amount','sum')).reset_index()
freq_dist = freq['orders'].value_counts().sort_index()
freq_display = freq_dist[freq_dist.index <= 15]
others_val = freq_dist[freq_dist.index > 15].sum()

fig, ax = plt.subplots(figsize=(12, 5))
x_labels = [str(i) for i in freq_display.index] + ['16+']
x_vals = list(freq_display.values) + [others_val]
colors = [BLUE]*len(x_vals)
colors[-1] = RED
ax.bar(range(len(x_vals)), x_vals, color=colors, width=0.6, edgecolor='white')
for i, v in enumerate(x_vals):
    ax.text(i, v+100, f'{v/len(freq)*100:.1f}%', ha='center', fontsize=9, color='#595959')
ax.set_title('Purchase Frequency Distribution', fontsize=14, fontweight='bold')
ax.set_xlabel('Number of Purchases'); ax.set_ylabel('Users')
ax.set_xticks(range(len(x_labels))); ax.set_xticklabels(x_labels)
plt.tight_layout()
plt.savefig(f'{outdir}/04_freq_dist.png', dpi=150, bbox_inches='tight')
plt.close()

# ========== CHART 5: Lorenz Curve ==========
freq_sorted = freq.sort_values('total_spent')
n_users = len(freq_sorted)
freq_sorted['cum_pct_users'] = np.arange(1, n_users+1) / n_users * 100
freq_sorted['cum_pct_rev'] = freq_sorted['total_spent'].cumsum() / freq_sorted['total_spent'].sum() * 100

fig, ax = plt.subplots(figsize=(8, 7))
ax.plot(freq_sorted['cum_pct_users'], freq_sorted['cum_pct_rev'], color=BLUE, linewidth=2.5, label='Actual')
ax.plot([0,100], [0,100], color='#8C8C8C', linestyle='--', linewidth=1.5, label='Perfect Equality')
ax.fill_between(freq_sorted['cum_pct_users'], freq_sorted['cum_pct_rev'], alpha=0.15, color=BLUE)
for pct, clr in [(10, ORANGE), (20, PURPLE)]:
    idx = int(n_users * pct / 100) - 1
    val = freq_sorted['cum_pct_rev'].iloc[idx]
    ax.plot(pct, val, 'o', color=clr, markersize=8)
    ax.annotate(f'Top {pct}%: {val:.1f}%', (pct+1, val-5), fontsize=10, color=clr, fontweight='bold')
ax.set_title('Revenue Concentration (Lorenz Curve)', fontsize=14, fontweight='bold')
ax.set_xlabel('Cumulative Users (%)'); ax.set_ylabel('Cumulative Revenue (%)')
ax.legend(fontsize=10); ax.set_xlim(0,100); ax.set_ylim(0,100)
plt.tight_layout()
plt.savefig(f'{outdir}/05_lorenz_curve.png', dpi=150, bbox_inches='tight')
plt.close()

# ========== CHART 6: Order Amount Distribution ==========
fig, ax = plt.subplots(figsize=(12, 5))
amounts = df['amount'].values[df['amount'].values < 500]
ax.hist(amounts, bins=50, color=BLUE, alpha=0.7, edgecolor='white', linewidth=0.5)
med = df['amount'].median(); mu = df['amount'].mean()
ax.axvline(x=med, color=RED, linestyle='--', linewidth=2, label=f'Median ${med:.0f}')
ax.axvline(x=mu, color=ORANGE, linestyle='--', linewidth=2, label=f'Mean ${mu:.0f}')
ax.set_title('Order Amount Distribution (<$500)', fontsize=14, fontweight='bold')
ax.set_xlabel('Order Amount ($)'); ax.set_ylabel('Orders')
ax.legend(fontsize=10)
plt.tight_layout()
plt.savefig(f'{outdir}/06_amount_dist.png', dpi=150, bbox_inches='tight')
plt.close()

# ========== CHART 7: Cohort Retention Heatmap ==========
fp3 = df.groupby('user_id')['month'].min().reset_index()
fp3.columns = ['user_id','cohort_month']
df3 = df.merge(fp3, on='user_id')
df3['cohort_idx'] = (df3['month'].dt.year - df3['cohort_month'].dt.year)*12 + (df3['month'].dt.month - df3['cohort_month'].dt.month)
df3['cohort_str'] = df3['cohort_month'].astype(str)
cohort_size = df3.groupby('cohort_str')['user_id'].nunique()
cohort_ret = df3.groupby(['cohort_str','cohort_idx'])['user_id'].nunique().reset_index()
cohort_ret['rate'] = cohort_ret.apply(lambda r: r['user_id']/cohort_size[r['cohort_str']]*100, axis=1)
cohort_pivot = cohort_ret.pivot_table(index='cohort_str', columns='cohort_idx', values='rate', aggfunc='mean').fillna(0)
cohort_pivot = cohort_pivot.loc[['1997-01','1997-02','1997-03']]

fig, ax = plt.subplots(figsize=(12, 4))
im = ax.imshow(cohort_pivot.values, cmap='YlOrRd', aspect='auto', vmin=0, vmax=20)
ax.set_xticks(range(len(cohort_pivot.columns)))
ax.set_xticklabels([f'm{i}' for i in cohort_pivot.columns], fontsize=9)
ax.set_yticks(range(len(cohort_pivot.index)))
ax.set_yticklabels(cohort_pivot.index, fontsize=10)
for i in range(len(cohort_pivot.index)):
    for j in range(len(cohort_pivot.columns)):
        v = cohort_pivot.values[i, j]
        if v > 0:
            ax.text(j, i, f'{v:.1f}%', ha='center', va='center', fontsize=8,
                    color='white' if v > 10 else '#595959')
ax.set_title('Monthly Cohort Retention', fontsize=14, fontweight='bold')
ax.set_xlabel('Month Offset (m0=first month)')
ax.set_ylabel('Cohort')
plt.colorbar(im, ax=ax, shrink=0.8, label='Retention %')
plt.tight_layout()
plt.savefig(f'{outdir}/07_cohort_retention.png', dpi=150, bbox_inches='tight')
plt.close()

# ========== CHART 8: User Spend Distribution ==========
fig, ax = plt.subplots(figsize=(12, 5))
spends = freq['total_spent'].values[freq['total_spent'].values < 2000]
ax.hist(spends, bins=60, color=PURPLE, alpha=0.7, edgecolor='white', linewidth=0.5)
med_s = freq['total_spent'].median(); mu_s = freq['total_spent'].mean()
ax.axvline(x=med_s, color=RED, linestyle='--', linewidth=2, label=f'Median ${med_s:.0f}')
ax.axvline(x=mu_s, color=ORANGE, linestyle='--', linewidth=2, label=f'Mean ${mu_s:.0f}')
ax.set_title('Total Spend per User Distribution (<$2,000)', fontsize=14, fontweight='bold')
ax.set_xlabel('Total Spend ($)'); ax.set_ylabel('Users')
ax.legend(fontsize=10)
plt.tight_layout()
plt.savefig(f'{outdir}/08_user_spend_dist.png', dpi=150, bbox_inches='tight')
plt.close()

# ========== CHART 9: RFM Scatter ==========
max_date = df['date'].max()
rfm = df.groupby('user_id').agg(
    recency=('date', lambda x: (max_date - x.max()).days),
    frequency=('date', 'count'),
    monetary=('amount', 'sum')
).reset_index()

fig, ax = plt.subplots(figsize=(10, 6))
sc = ax.scatter(rfm['recency'], rfm['monetary'], c=rfm['frequency'], cmap='YlOrRd', alpha=0.5, s=15)
ax.set_title('RFM: Recency vs Monetary (color=Freq)', fontsize=14, fontweight='bold')
ax.set_xlabel('Days Since Last Purchase (Recency)')
ax.set_ylabel('Total Spend ($)')
cbar = plt.colorbar(sc, ax=ax, label='Frequency')
ax.axvline(x=rfm['recency'].median(), color='#8C8C8C', linestyle='--', alpha=0.5)
ax.axhline(y=rfm['monetary'].median(), color='#8C8C8C', linestyle='--', alpha=0.5)
ax.text(rfm['recency'].max()*0.6, rfm['monetary'].max()*0.9, 'High Value', fontsize=12, color=ORANGE, fontweight='bold')
ax.text(rfm['recency'].max()*0.05, rfm['monetary'].max()*0.05, 'Low Value / Churned', fontsize=12, color='#8C8C8C')
plt.tight_layout()
plt.savefig(f'{outdir}/09_rfm_scatter.png', dpi=150, bbox_inches='tight')
plt.close()

# ========== CHART 10: Top10 Contribution ==========
freq_sorted2 = freq.sort_values('total_spent', ascending=False)
top10 = freq_sorted2.head(int(n_users*0.1))
rest = freq_sorted2.tail(int(n_users*0.9))

fig, ax = plt.subplots(figsize=(8, 5))
vals = [top10['total_spent'].sum(), rest['total_spent'].sum()]
bars = ax.bar(['Top 10% Users', 'Bottom 90%'], vals, color=[ORANGE, BLUE], width=0.4, edgecolor='white')
for bar, val in zip(bars, vals):
    ax.text(bar.get_x()+bar.get_width()/2, bar.get_height()+5000,
            f'${val:,.0f}\n({val/vals[0]*100:.1f}%)', ha='center', fontsize=11, fontweight='bold')
ax.set_title('Top 10% High-Value Users Contribution', fontsize=14, fontweight='bold')
ax.set_ylabel('Total Revenue ($)')
plt.tight_layout()
plt.savefig(f'{outdir}/10_top10_contribution.png', dpi=150, bbox_inches='tight')
plt.close()

# ========== CHART 11: Monthly Buyers ==========
fig, ax = plt.subplots(figsize=(12, 4.5))
ax.plot(mlist, monthly['buyers'], color=BLUE, marker='o', linewidth=2.5, markersize=6)
ax.fill_between(range(len(mlist)), monthly['buyers'], alpha=0.15, color=BLUE)
ax.set_title('Monthly Active Buyers', fontsize=14, fontweight='bold')
ax.set_xlabel('Month'); ax.set_ylabel('Buyers')
ax.tick_params(axis='x', rotation=45)
plt.tight_layout()
plt.savefig(f'{outdir}/11_monthly_buyers.png', dpi=150, bbox_inches='tight')
plt.close()

# ========== CHART 12: Cohort Retention Lines ==========
fig, ax = plt.subplots(figsize=(12, 5))
for i, cohort_name in enumerate(cohort_pivot.index[:3]):
    row = cohort_pivot.loc[cohort_name]
    row = row[row > 0]
    ax.plot(range(len(row)), row.values, marker='o', linewidth=2, markersize=5, label=f'{cohort_name} Cohort')
ax.set_title('Cohort Retention Curves (First 3 Cohorts)', fontsize=14, fontweight='bold')
ax.set_xlabel('Month Offset'); ax.set_ylabel('Retention Rate (%)')
ax.legend(fontsize=10); ax.set_ylim(0, 25)
plt.tight_layout()
plt.savefig(f'{outdir}/12_cohort_lines.png', dpi=150, bbox_inches='tight')
plt.close()

print('All 12 charts generated successfully!')
print(f'Output directory: {outdir}')