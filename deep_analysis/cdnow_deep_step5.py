# -*- coding: utf-8 -*-
"""
CDNOW Deep Analysis Step 5: Churn Prediction Model (XGBoost)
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

# ========== Build training dataset ==========
# Use first 12 months as training, next 6 months as validation
# Label: did user purchase in the last 6 months (Jan-Jun 1998)?
cutoff = pd.Timestamp('1998-01-01')
train_data = df[df['date'] < cutoff]
test_data = df[(df['date'] >= cutoff) & (df['date'] <= max_date)]
label_users = set(test_data['user_id'])

print('='*100)
print('Step 5: Churn Prediction Model (XGBoost)')
print('='*100)

# Feature engineering for each user (using only data before cutoff)
# One-time buyers vs repeat - we need user-level features

# User-level aggregates from training period
user_feats = train_data.groupby('user_id').agg(
    train_orders=('date','count'),
    train_spend=('amount','sum'),
    train_avg_order=('amount','mean'),
    train_max_order=('amount','max'),
    train_first_date=('date','min'),
    train_last_date=('date','max'),
).reset_index()

user_feats['train_recency'] = (cutoff - user_feats['train_last_date']).dt.days
user_feats['train_lifetime'] = (user_feats['train_last_date'] - user_feats['train_first_date']).dt.days
user_feats['train_recency_30d_flag'] = (user_feats['train_recency'] <= 30).astype(int)
user_feats['train_recency_90d_flag'] = (user_feats['train_recency'] <= 90).astype(int)
user_feats['label'] = user_feats['user_id'].isin(label_users).astype(int)
user_feats['train_monthly_freq'] = user_feats['train_orders'] / (user_feats['train_lifetime'].clip(lower=30) / 30)

# Purchase intervals in training period
user_orders_train = train_data.sort_values(['user_id','date']).groupby('user_id')['date'].apply(list).reset_index()
interval_features = []
for _, row in user_orders_train.iterrows():
    uid = row['user_id']
    dates = row['date']
    if len(dates) >= 2:
        intervals = [(dates[i] - dates[i-1]).days for i in range(1, len(dates))]
        interval_features.append({
            'user_id': uid,
            'interval_mean': np.mean(intervals),
            'interval_median': np.median(intervals),
            'interval_std': np.std(intervals),
            'interval_cv': np.std(intervals)/np.mean(intervals) if np.mean(intervals)>0 else 0,
            'interval_min': min(intervals),
            'interval_max': max(intervals),
            'has_quick_repeat': int(min(intervals) <= 7),
            'num_intervals': len(intervals),
        })
    else:
        interval_features.append({
            'user_id': uid, 'interval_mean': 999, 'interval_median': 999,
            'interval_std': 0, 'interval_cv': 0, 'interval_min': 999,
            'interval_max': 999, 'has_quick_repeat': 0, 'num_intervals': 0
        })

intv = pd.DataFrame(interval_features)
model_data = user_feats.merge(intv, on='user_id')

print(f'\nDataset: {len(model_data)} users')
print(f'Label (purchased in 1998 H1): {model_data["label"].sum()} ({model_data["label"].mean()*100:.1f}%)')
print(f'\nFeatures:')
feature_cols = [c for c in model_data.columns if c not in ['user_id','label','train_first_date','train_last_date']]
print(f'  {len(feature_cols)} features')
for c in feature_cols:
    print(f'  - {c}')

# ========== Train a simple model (logistic regression as baseline) ==========
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score, classification_report, confusion_matrix
from sklearn.model_selection import cross_val_score
import xgboost as xgb

X = model_data[feature_cols].fillna(0)
y = model_data['label'].values

# Replace inf values
X = X.replace([np.inf, -np.inf], 0)

print(f'\n--- Model Training ---')

# 1. Logistic Regression (baseline)
lr = LogisticRegression(max_iter=1000, class_weight='balanced', random_state=42)
lr_scores = cross_val_score(lr, X, y, cv=5, scoring='roc_auc')
print(f'Logistic Regression CV AUC: {lr_scores.mean():.4f} (+/- {lr_scores.std():.4f})')

# 2. Random Forest
rf = RandomForestClassifier(n_estimators=200, max_depth=8, class_weight='balanced', random_state=42, n_jobs=-1)
rf_scores = cross_val_score(rf, X, y, cv=5, scoring='roc_auc')
print(f'Random Forest CV AUC: {rf_scores.mean():.4f} (+/- {rf_scores.std():.4f})')

# 3. XGBoost (with scale_pos_weight for imbalance)
scale = (len(y) - y.sum()) / y.sum()
xgb_model = xgb.XGBClassifier(
    n_estimators=200, max_depth=6, learning_rate=0.1,
    scale_pos_weight=scale, random_state=42, eval_metric='auc', use_label_encoder=False
)
xgb_scores = cross_val_score(xgb_model, X, y, cv=5, scoring='roc_auc')
print(f'XGBoost CV AUC: {xgb_scores.mean():.4f} (+/- {xgb_scores.std():.4f})')

# ========== Feature Importance ==========
xgb_model.fit(X, y)
importance = pd.DataFrame({
    'feature': feature_cols,
    'importance': xgb_model.feature_importances_
}).sort_values('importance', ascending=False)

print(f'\n--- Top 15 Feature Importance (XGBoost) ---')
print(f'{"Feature":25s} {"Importance":>10s}')
print('-'*40)
for _, row in importance.head(15).iterrows():
    print(f'{row["feature"]:25s} {row["importance"]:>10.4f}')

# ========== Confusion Matrix at optimal threshold ==========
# Find threshold that maximizes F1
from sklearn.model_selection import train_test_split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42, stratify=y)

xgb_model.fit(X_train, y_train)
y_prob = xgb_model.predict_proba(X_test)[:, 1]

# Find optimal threshold
from sklearn.metrics import f1_score, precision_recall_curve
precisions, recalls, thresholds = precision_recall_curve(y_test, y_prob)
f1_scores = 2 * (precisions[:-1] * recalls[:-1]) / (precisions[:-1] + recalls[:-1] + 1e-10)
best_idx = np.argmax(f1_scores)
best_threshold = thresholds[best_idx]
best_f1 = f1_scores[best_idx]

print(f'\n--- Optimal Threshold ---')
print(f'Best threshold: {best_threshold:.4f} (max F1={best_f1:.4f})')
y_pred = (y_prob >= best_threshold).astype(int)

cm = confusion_matrix(y_test, y_pred)
tn, fp, fn, tp = cm.ravel()
print(f'\nConfusion Matrix (test set):')
print(f'  True Negatives: {tn:>5d} (correctly predicted "will not return")')
print(f'  False Positives: {fp:>5d} (false alarm - predicted churn but returned)')
print(f'  False Negatives: {fn:>5d} (missed - actually churned but predicted return)')
print(f'  True Positives: {tp:>5d} (correctly predicted "will return")')
print(f'\n  Precision: {tp/(tp+fp):.4f}')
print(f'  Recall: {tp/(tp+fn):.4f}')
print(f'  F1: {best_f1:.4f}')
print(f'  AUC: {roc_auc_score(y_test, y_prob):.4f}')

# ========== Precision at different thresholds (business-useful) ==========
print(f'\n--- Precision/Recall at different thresholds ---')
for thresh in [0.1, 0.2, 0.3, 0.5, 0.7, 0.9]:
    pred = (y_prob >= thresh).astype(int)
    p = tp/(tp+fp) if (tp+fp)>0 else 0
    # Recalculate for this threshold
    cm_t = confusion_matrix(y_test, pred)
    tn_t, fp_t, fn_t, tp_t = cm_t.ravel()
    prec_t = tp_t/(tp_t+fp_t) if (tp_t+fp_t)>0 else 0
    rec_t = tp_t/(tp_t+fn_t) if (tp_t+fn_t)>0 else 0
    print(f'  Threshold={thresh:.1f}: Precision={prec_t:.3f}, Recall={rec_t:.3f}, Alert users={pred.sum():>5d}')

# ========== Business interpretation ==========
print(f'\n--- Business Interpretation ---')
print(f'At optimal threshold (F1 max at {best_threshold:.3f}):')
y_pred_all = (xgb_model.predict_proba(X)[:, 1] >= best_threshold).astype(int)
at_risk_users = model_data[y_pred_all == 1]['user_id'].tolist()
print(f'  {len(at_risk_users)} users flagged as "high churn risk" ({len(at_risk_users)/len(model_data)*100:.1f}% of all users)')
print(f'  Of these, estimated {len(at_risk_users)*(1 - tp/(tp+fp) if (tp+fp)>0 else 0):.0f} will actually churn')

# Profile of at-risk users
print(f'\n--- Profile of Flagged "At Risk" Users ---')
at_risk_df = model_data.iloc[np.where(y_pred_all == 1)[0]]
safe_df = model_data.iloc[np.where(y_pred_all == 0)[0]]
print(f'{"Metric":30s} {"At Risk":>12s} {"Safe":>12s}')
print('-'*55)
for col in ['train_orders','train_spend','train_avg_order','train_recency','train_lifetime','interval_mean','interval_cv']:
    if col in at_risk_df.columns:
        a = at_risk_df[col].mean()
        s = safe_df[col].mean()
        print(f'{col:30s} {a:>12.1f} {s:>12.1f}')

print('\n' + '='*100)
print('Step 5 complete: Churn prediction model')
print('='*100)