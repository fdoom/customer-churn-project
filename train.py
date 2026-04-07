import pandas as pd
from autogluon.tabular import TabularPredictor

# 데이터 로드
df = pd.read_csv("data/churn.csv")

# 전처리 [아무 의미없는 customerID 값은 제거]
df = df.drop(columns=["customerID"])

# 모델 학습
predictor = TabularPredictor(
    label="Churn",
    path="model/churn_model"
).fit(df, presets="best_quality", time_limit=300)


from ydata_profiling import ProfileReport

profile = ProfileReport(df)
profile.to_file("report.html")