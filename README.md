# 📊 Customer Churn Prediction App

고객 정보를 기반으로 **이탈(Churn) 여부를 예측**하는 머신러닝 웹 애플리케이션입니다.
AutoML을 활용해 모델을 자동 학습하고, Streamlit으로 웹 인터페이스를 구현했습니다.

---

## 🚀 주요 기능

* 🔮 고객 이탈 여부 예측 (Yes / No)
* 📈 이탈 확률 시각화
* 🧠 AutoML 기반 모델 학습 (AutoGluon)
* 📊 데이터 분석 (EDA)

---

## 🛠️ 기술 스택

* Python
* AutoGluon (AutoML)
* Streamlit (Web App)
* pandas
* ydata-profiling

---

## 📂 프로젝트 구조

```
project/
├── data/
│   └── churn.csv
├── model/
├── train.py
├── app.py
└── requirements.txt
```

---

## 📊 데이터 다운로드

이 프로젝트는 Kaggle의 **Telco Customer Churn Dataset**을 사용합니다.

👉 데이터는 아래 링크에서 다운로드하세요:
https://www.kaggle.com/datasets/blastchar/telco-customer-churn

### 다운로드 방법

1. Kaggle에서 데이터 다운로드
2. 압축 해제
3. `WA_Fn-UseC_-Telco-Customer-Churn.csv` 파일을
   아래 경로에 저장

```
data/churn.csv
```

---

## ⚠️ 데이터 포함 관련 안내

해당 데이터는 라이선스 문제로 저장소에 포함되어 있지 않습니다.
반드시 직접 다운로드 후 사용해주세요.

---

## ▶️ 실행 방법

### 1. 패키지 설치

```
pip install -r requirements.txt
```

---

### 2. 모델 학습

```
python train.py
```

---

### 3. 웹 앱 실행

```
streamlit run app.py
```

---

## 📈 예측 예시

* 입력: 가입 기간, 요금, 계약 유형 등
* 출력:

  * 이탈 여부 (Yes / No)
  * 이탈 확률 (%)

---

## 💡 프로젝트 목적

* AutoML을 활용한 빠른 모델 구축 경험
* 데이터 분석 및 시각화 경험
* 머신러닝 모델을 웹 서비스 형태로 구현

---

## 📌 참고

* Dataset: Telco Customer Churn (Kaggle)
* 본 프로젝트는 학습 목적으로 제작되었습니다.
