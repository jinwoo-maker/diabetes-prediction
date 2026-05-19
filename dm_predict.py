import pyreadstat
import pandas as pd

# 데이터 로드
df, meta = pyreadstat.read_sav('data/HN24_ALL.sav')

# 필요한 변수만 선택
cols = [
    'age', 'sex', 'HE_BMI', 'HE_wc', 'HE_glu', 'HE_HbA1c',
    'HE_sbp', 'HE_dbp', 'HE_chol', 'HE_TG', 'HE_HDL_st2',
    'BS1_1', 'BE3_31', 'incm5', 'HE_DM_HbA1c'
]

df_dm = df[cols].copy()

print(df_dm.shape)
print(df_dm['HE_DM_HbA1c'].value_counts())

import pyreadstat
import pandas as pd
import numpy as np

# 데이터 로드
df, meta = pyreadstat.read_sav('data/HN24_ALL.sav')

# 필요한 변수만 선택
cols = [
    'age', 'sex', 'HE_BMI', 'HE_wc', 'HE_glu', 'HE_HbA1c',
    'HE_sbp', 'HE_dbp', 'HE_chol', 'HE_TG', 'HE_HDL_st2',
    'BS1_1', 'BE3_31', 'incm5', 'HE_DM_HbA1c'
]

df_dm = df[cols].copy()

# 결측치 제거
df_dm = df_dm.dropna(subset=['HE_DM_HbA1c'])

# 타겟 변수 생성 (1=정상, 3=당뇨만 사용 / 전단계 제외)
df_dm = df_dm[df_dm['HE_DM_HbA1c'].isin([1.0, 3.0])]
df_dm['target'] = (df_dm['HE_DM_HbA1c'] == 3.0).astype(int)

print("정상:", (df_dm['target'] == 0).sum())
print("당뇨:", (df_dm['target'] == 1).sum())
print("\n결측치 현황:")
print(df_dm.isnull().sum())
import pyreadstat
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, accuracy_score
from sklearn.preprocessing import StandardScaler

# 데이터 로드
df, meta = pyreadstat.read_sav('data/HN24_ALL.sav')

# 필요한 변수만 선택
cols = [
    'age', 'sex', 'HE_BMI', 'HE_wc', 'HE_glu', 'HE_HbA1c',
    'HE_sbp', 'HE_dbp', 'HE_chol', 'HE_TG', 'HE_HDL_st2',
    'BS1_1', 'BE3_31', 'incm5', 'HE_DM_HbA1c'
]
df_dm = df[cols].copy()

# 정상 vs 당뇨만 사용
df_dm = df_dm[df_dm['HE_DM_HbA1c'].isin([1.0, 3.0])]
df_dm['target'] = (df_dm['HE_DM_HbA1c'] == 3.0).astype(int)

# 결측치 제거
df_dm = df_dm.dropna()
print(f"최종 데이터: {len(df_dm)}명")

# X, y 분리
X = df_dm.drop(columns=['HE_DM_HbA1c', 'target'])
y = df_dm['target']

# 학습/테스트 분리 (80:20)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# 스케일링
scaler = StandardScaler()
X_train_sc = scaler.fit_transform(X_train)
X_test_sc = scaler.transform(X_test)

# 로지스틱 회귀
lr = LogisticRegression(random_state=42, max_iter=1000)
lr.fit(X_train_sc, y_train)
lr_pred = lr.predict(X_test_sc)
print("\n[로지스틱 회귀]")
print(f"정확도: {accuracy_score(y_test, lr_pred):.4f}")
print(classification_report(y_test, lr_pred, target_names=['정상', '당뇨']))

# 랜덤포레스트
rf = RandomForestClassifier(n_estimators=100, random_state=42)
rf.fit(X_train, y_train)
rf_pred = rf.predict(X_test)
print("\n[랜덤포레스트]")
print(f"정확도: {accuracy_score(y_test, rf_pred):.4f}")
print(classification_report(y_test, rf_pred, target_names=['정상', '당뇨']))

# 중요 변수 시각화
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm

# 한글 폰트 설정
plt.rcParams['font.family'] = 'Malgun Gothic'
plt.rcParams['axes.unicode_minus'] = False

feature_names = X.columns.tolist()
importances = rf.feature_importances_
indices = np.argsort(importances)[::-1]

plt.figure(figsize=(10, 6))
plt.bar(range(len(feature_names)), importances[indices])
plt.xticks(range(len(feature_names)), [feature_names[i] for i in indices], rotation=45)
plt.title('당뇨 예측 - 변수 중요도 (랜덤포레스트)')
plt.tight_layout()
plt.savefig('feature_importance.png', dpi=150)
print("\n변수 중요도 그래프 저장 완료!")