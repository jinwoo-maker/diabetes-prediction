import pyreadstat #SPSS(.sav)파일 읽기
import pandas as pd #데이터를 표 형태로 다루기
import numpy as np # 숫자계산
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, accuracy_score
from sklearn.preprocessing import StandardScaler
import matplotlib.pyplot as plt

# 데이터 로드
df, meta = pyreadstat.read_sav('data/HN24_ALL.sav')
# pyreadstat는 함수 결과값을 두 개로 준다. df=data frame, meta = 데이터 설명

# 필요한 변수만 선택
cols = [
    'age', 'sex', 'HE_BMI', 'HE_wc', 'HE_glu', 'HE_HbA1c',
    'HE_sbp', 'HE_dbp', 'HE_chol', 'HE_TG', 'HE_HDL_st2',
    'BS1_1', 'BE3_31', 'incm5', 'HE_DM_HbA1c'
]
df_dm = df[cols].copy() # df(전체데이터) 중 cols로 정의된 목록만 복사.

# EDA (탐색적 데이터 분석)
# 데이터를 분석할 때는 데이터 확인 필수!
# EDA를 하지 않으면 클래스 불균형이 생겨, 좋은 값을 챙기지 못한다.
print(df_dm.shape) # 데이터의 크기(행,열)을 알려준다.
print(df_dm['HE_DM_HbA1c'].value_counts()) # 각 값이 몇 번 나왔는지 세어준다.

# 타겟 변수 생성 (1=정상, 3=당뇨만 사용 / 전단계 제외)
df_dm = df_dm[df_dm['HE_DM_HbA1c'].isin([1.0, 3.0])]
df_dm['target'] = (df_dm['HE_DM_HbA1c'] == 3.0).astype(int)

print("정상:", (df_dm['target'] == 0).sum())
print("당뇨:", (df_dm['target'] == 1).sum())

# 결측치 제거
df_dm = df_dm.dropna()
print(f"최종 데이터: {len(df_dm)}명")
print("\n결측치 현황:")
print(df_dm.isnull().sum())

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

# 변수 중요도 시각화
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