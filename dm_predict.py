import pyreadstat #SPSS(.sav)파일 읽기
import pandas as pd #데이터를 표 형태로 다루기
import numpy as np # 숫자계산
from sklearn.model_selection import train_test_split # 데이터를 학습/테스트로 나누는 함수
from sklearn.ensemble import RandomForestClassifier # 랜덤포레스트 모델 (나무 여러개 다수결)
from sklearn.linear_model import LogisticRegression # 로지스틱 회귀 모델 (당뇨일 확률 계산)
from sklearn.metrics import classification_report, accuracy_score # 모델 성능 평가 함수
from sklearn.preprocessing import StandardScaler # 데이터 정규화 도구
import matplotlib.pyplot as plt # 그래프 그리기

# 데이터 로드
print("데이터 로딩 중...")
df, meta = pyreadstat.read_sav('data/HN24_ALL.sav')
# read_sav()는 결과를 두 개 돌려줌
# df = 실제 데이터 (본문), meta = 데이터 설명 (목차)
print("데이터 로딩 완료!")

# 필요한 변수만 선택
# 798개 컬럼 중 당뇨 예측에 필요한 15개만 고름
cols = [
    'age',        # 나이
    'sex',        # 성별
    'HE_BMI',     # BMI (체질량지수)
    'HE_wc',      # 허리둘레
    'HE_glu',     # 혈당
    'HE_sbp',     # 수축기 혈압
    'HE_dbp',     # 이완기 혈압
    'HE_chol',    # 총콜레스테롤
    'HE_TG',      # 중성지방
    'HE_HDL_st2', # HDL 콜레스테롤
    'BS1_1',      # 흡연 여부
    'BE3_31',     # 신체활동
    'incm5',      # 소득분위
    'HE_DM_HbA1c' # 당뇨 여부 (타겟)
]
df_dm = df[cols].copy()
# df[cols] → 전체 데이터에서 cols 목록에 있는 컬럼만 선택
# .copy() → 원본 df를 건드리지 않도록 복사본 생성

# EDA (탐색적 데이터 분석) - 데이터 확인 필수!
print(df_dm.shape) # (행 수, 열 수) 출력
print(df_dm['HE_DM_HbA1c'].value_counts())
# 각 값이 몇 번 나왔는지 세어줌
# 1.0 = 정상, 2.0 = 당뇨 전단계, 3.0 = 당뇨
# → 클래스 불균형 확인용 (불균형 심하면 모델이 한쪽으로만 치우침)

# 타겟 변수 생성
# 정상(1.0)과 당뇨(3.0)만 사용, 전단계(2.0)는 제외
df_dm = df_dm[df_dm['HE_DM_HbA1c'].isin([1.0, 3.0])]
# isin([1.0, 3.0]) → 값이 1.0 이거나 3.0인 행만 남겨줘

df_dm['target'] = (df_dm['HE_DM_HbA1c'] == 3.0).astype(int)
# (df_dm['HE_DM_HbA1c'] == 3.0) → 안쪽 괄호 먼저 계산, True/False 반환
# .astype(int) → True=1(당뇨), False=0(정상) 으로 변환
# 머신러닝 모델은 0과 1로 된 숫자를 받아야 하기 때문

print("정상:", (df_dm['target'] == 0).sum()) # 정상 인원 수
print("당뇨:", (df_dm['target'] == 1).sum()) # 당뇨 인원 수

# 결측치 제거 (결측치 = 빈칸, NaN으로 표시됨)
df_dm = df_dm.dropna() # drop = 제거하다 na = Not Available = 결측치
# dropna() → 결측치가 하나라도 있는 행을 통째로 제거
print(f"최종 데이터: {len(df_dm)}명")
# len() → 행이 몇 개인지 세어줌
# f"..." → 문자열 안에 변수를 넣는 f-string 방식

print("\n결측치 현황:")
print(df_dm.isnull().sum()) # 컬럼별 결측치 개수 확인, 다 0이면 정상

# X, y 분리
# X = 입력값(문제), y = 정답(정답지)
X = df_dm.drop(columns=['HE_DM_HbA1c', 'target'])
# drop() → 정답 관련 컬럼 제거 (정답 보고 푸는 건 반칙!)
y = df_dm['target'] # 정답값만 따로 저장 (0=정상, 1=당뇨)

# 학습/테스트 분리 (80:20)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)
# test_size=0.2 → 20%는 테스트용, 80%는 학습용
# random_state=42 → 매번 같은 방식으로 나누기 위한 고정값
# stratify=y → 정상/당뇨 비율을 학습/테스트에 동일하게 유지

# 스케일링 (변수들의 단위를 통일시켜줌)
# 예: 나이(20~80)와 혈당(70~200)의 단위가 달라서 정규화 필요
scaler = StandardScaler()
X_train_sc = scaler.fit_transform(X_train) # 학습데이터로 기준 잡고 변환
X_test_sc = scaler.transform(X_test) # 같은 기준으로 테스트데이터 변환

# 로지스틱 회귀 모델
lr = LogisticRegression(random_state=42, max_iter=1000)
# max_iter=1000 → 최대 1000번 반복해서 최적값 찾기
lr.fit(X_train_sc, y_train) # 학습
lr_pred = lr.predict(X_test_sc) # 예측
print("\n[로지스틱 회귀]")
print(f"정확도: {accuracy_score(y_test, lr_pred):.4f}")
# :.4f → 소수점 4자리까지 출력
print(classification_report(y_test, lr_pred, target_names=['정상', '당뇨']))

# 랜덤포레스트 모델
rf = RandomForestClassifier(n_estimators=100, random_state=42)
# n_estimators=100 → 나무 100개로 다수결
rf.fit(X_train, y_train) # 학습 (스케일링 불필요)
rf_pred = rf.predict(X_test) # 예측
print("\n[랜덤포레스트]")
print(f"정확도: {accuracy_score(y_test, rf_pred):.4f}")
print(classification_report(y_test, rf_pred, target_names=['정상', '당뇨']))

# 변수 중요도 시각화
plt.rcParams['font.family'] = 'Malgun Gothic' # 한글 폰트 설정
plt.rcParams['axes.unicode_minus'] = False # 마이너스 기호 깨짐 방지

feature_names = X.columns.tolist() # 변수 이름 목록
importances = rf.feature_importances_ # 각 변수의 중요도 점수
indices = np.argsort(importances)[::-1]
# argsort() → 중요도 낮은 순서로 인덱스 반환
# [::-1] → 뒤집어서 높은 순서로 정렬

plt.figure(figsize=(10, 6)) # 그래프 크기 설정
plt.bar(range(len(feature_names)), importances[indices]) # 막대그래프
plt.xticks(range(len(feature_names)), [feature_names[i] for i in indices], rotation=45)
# rotation=45 → x축 글자 45도 기울이기
plt.title('당뇨 예측 - 변수 중요도 (랜덤포레스트)')
plt.tight_layout() # 그래프 여백 자동 조정
plt.savefig('feature_importance.png', dpi=150)
# dpi=150 → 해상도 설정
print("\n변수 중요도 그래프 저장 완료!")