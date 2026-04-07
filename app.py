import streamlit as st
import pandas as pd
from autogluon.tabular import TabularPredictor
import webbrowser
import os

# ---------------------------
# 페이지 설정
# ---------------------------
st.set_page_config(page_title="고객 이탈 예측", layout="wide")

# ---------------------------
# 상태 관리
# ---------------------------
if "menu" not in st.session_state:
    st.session_state.menu = "예측"

menu = st.sidebar.radio(
    "📌 메뉴",
    ["예측", "EDA", "모델 분석"],
    index=0 if st.session_state.menu == "예측" else
           1 if st.session_state.menu == "EDA" else 2
)

st.session_state.menu = menu

# ---------------------------
# 모델 로드
# ---------------------------
@st.cache_resource
def load_model():
    return TabularPredictor.load("model/churn_model")

predictor = load_model()
columns = predictor.feature_metadata_in.get_features()

# ===========================
# 예측 페이지
# ===========================
if menu == "예측":

    st.title("📊 고객 이탈 예측")
    st.markdown("고객 정보를 입력하면 이탈 가능성을 예측합니다.")

    col1, col2 = st.columns(2)

    # 입력 UI
    with col1:
        tenure = st.slider("가입 기간 (개월)", 0, 72, 12)
        monthly = st.number_input("월 요금", 0.0, 200.0, 50.0)
        contract = st.selectbox("계약 유형", ["Month-to-month", "One year", "Two year"])

    with col2:
        internet = st.selectbox("인터넷 서비스", ["DSL", "Fiber optic", "No"])
        payment = st.selectbox(
            "결제 방식",
            ["Electronic check", "Mailed check", "Bank transfer", "Credit card"]
        )

    # 예측 버튼
    if st.button("🚀 예측하기"):

        # 전체 컬럼 생성
        input_dict = {col: [0] for col in columns}

        # 사용자 입력 반영
        input_dict["tenure"] = [tenure]
        input_dict["MonthlyCharges"] = [monthly]
        input_dict["Contract"] = [contract]
        input_dict["InternetService"] = [internet]
        input_dict["PaymentMethod"] = [payment]

        # 기본값
        input_dict["gender"] = ["Male"]
        input_dict["SeniorCitizen"] = [0]
        input_dict["Partner"] = ["No"]
        input_dict["Dependents"] = ["No"]
        input_dict["PhoneService"] = ["Yes"]
        input_dict["MultipleLines"] = ["No"]
        input_dict["OnlineSecurity"] = ["No"]
        input_dict["OnlineBackup"] = ["No"]
        input_dict["DeviceProtection"] = ["No"]
        input_dict["TechSupport"] = ["No"]
        input_dict["StreamingTV"] = ["No"]
        input_dict["StreamingMovies"] = ["No"]
        input_dict["PaperlessBilling"] = ["Yes"]

        # 계산 컬럼
        input_dict["TotalCharges"] = [monthly * tenure]

        input_df = pd.DataFrame(input_dict)

        # 예측
        pred = predictor.predict(input_df)
        prob = predictor.predict_proba(input_df)

        churn_prob = prob.iloc[0]["Yes"] * 100
        stay_prob = 100 - churn_prob

        # 결과 출력
        st.subheader("📈 예측 결과")

        if churn_prob > 70:
            st.error(f"⚠️ 이탈 가능성 높음 ({round(churn_prob, 2)}%)")
        elif churn_prob > 40:
            st.warning(f"⚠️ 주의 필요 ({round(churn_prob, 2)}%)")
        else:
            st.success(f"✅ 유지 가능성 높음 ({round(stay_prob, 2)}%)")

        st.write("모델 판단:", "이탈" if pred[0] == "Yes" else "유지")

        # 그래프
        chart_df = pd.DataFrame({
            "확률": [churn_prob, stay_prob]
        }, index=["이탈", "유지"])

        st.bar_chart(chart_df)

# ===========================
# EDA 페이지
# ===========================
elif menu == "EDA":

    st.title("🔍 데이터 분석 (EDA)")
    st.markdown("EDA 리포트는 별도 창에서 확인하세요")

    report_path = os.path.abspath("report.html")

    if os.path.exists(report_path):

        st.info("📊 버튼을 클릭하면 EDA 리포트가 새 창에서 열립니다.")

        if st.button("📄 EDA 리포트 열기"):
            webbrowser.open(f"file://{report_path}")

    else:
        st.error("⚠️ report.html 파일이 없습니다. train.py를 먼저 실행하세요.")

# ===========================
# 모델 분석 페이지
# ===========================
elif menu == "모델 분석":

    st.title("🤖 모델 분석")

    # ---------------------------
    # 데이터 로드 (feature importance용)
    # ---------------------------
    df = pd.read_csv("data/churn.csv")
    df = df.drop(columns=["customerID"])

    # ---------------------------
    # 1. Leaderboard
    # ---------------------------
    st.subheader("📊 모델 성능 비교")

    leaderboard = predictor.leaderboard(silent=True)
    st.dataframe(leaderboard)

    # 그래프
    st.subheader("📈 모델 성능 그래프")

    chart_df = leaderboard.set_index("model")["score_val"]
    st.bar_chart(chart_df)

    # ---------------------------
    # 2. Best Model
    # ---------------------------
    st.subheader("🏆 최종 선택 모델")

    best_model = predictor.model_best
    st.success(f"최종 모델: {best_model}")

    # ---------------------------
    # 3. Ensemble 구성 모델
    # ---------------------------
    if "WeightedEnsemble" in best_model:

        st.subheader("⚙️ 앙상블 구성")

        try:
            model = predictor._trainer.load_model(best_model)
            base_models = model.base_model_names

            st.write("앙상블에 사용된 모델:")
            st.write(base_models)

        except Exception as e:
            st.warning("앙상블 내부 구조를 불러올 수 없습니다.")

    # ---------------------------
    # 4. Feature Importance
    # ---------------------------
    st.subheader("📊 변수 중요도")

    try:
        fi = predictor.feature_importance(df)

        st.dataframe(fi)

        # 그래프 (상위 10개만)
        top_fi = fi.head(10)

        st.subheader("🔝 주요 변수 (Top 10)")
        st.bar_chart(top_fi["importance"])

    except Exception as e:
        st.error("Feature Importance 계산 중 오류 발생")

    # ---------------------------
    # 5. 설명 (UX 강화)
    # ---------------------------
    st.markdown("---")

    st.markdown("### 💡 해석 가이드")

    st.write("""
    - **Leaderboard**: 여러 모델 성능 비교
    - **Best Model**: 가장 성능이 좋은 모델
    - **앙상블 모델**: 여러 모델을 결합하여 성능 향상
    - **Feature Importance**: 예측에 가장 큰 영향을 준 변수
    """)