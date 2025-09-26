import pandas as pd
from prophet import Prophet
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import numpy as np

import matplotlib.pyplot as plt
import platform

# 운영 체제에 따라 한글 폰트 설정
if platform.system() == 'Darwin': # MacOS
    plt.rc('font', family='AppleGothic')
elif platform.system() == 'Windows': # Windows
    plt.rc('font', family='Malgun Gothic')
elif platform.system() == 'Linux': # Linux
    plt.rc('font', family='NanumGothic')

# 마이너스 기호 깨짐 방지
plt.rcParams['axes.unicode_minus'] = False

# ----------------------------------------------------
# 1단계: 데이터 로드 및 전처리
# ----------------------------------------------------

file_name = '2408_M_7_01.csv'
TIME_COL = 'Local Time'
ENERGY_COL = 'Real Energy Into the Load'
TARGET_DAY = '2025-08-15'

try:
    df = pd.read_csv(file_name)
except Exception as e:
    df = pd.read_csv(file_name, encoding='cp949')

df[TIME_COL] = pd.to_datetime(df[TIME_COL])
df = df.set_index(TIME_COL)

df['Energy_Used_kWh'] = df[ENERGY_COL].diff()
df = df.dropna()

prophet_df = df[['Energy_Used_kWh']].reset_index()
prophet_df.columns = ['ds', 'y']

# ----------------------------------------------------
# 2단계: Prophet 모델 학습 및 하루만 예측
# ----------------------------------------------------

m = Prophet(
    weekly_seasonality=True,
    daily_seasonality=True,
    yearly_seasonality=True,
    seasonality_mode='multiplicative'
)
m.fit(prophet_df)

# 예측할 미래 데이터프레임 생성 (하루치만)
# periods=96은 15분 간격으로 하루(24시간)를 의미합니다 (24 * 4 = 96)
future = m.make_future_dataframe(periods=96, freq='15T')

# 예측 수행
forecast = m.predict(future)

# ----------------------------------------------------
# 3단계: 예측 결과 시각화
# ----------------------------------------------------

# 예측 결과를 시각화할 날짜 범위 설정 (타겟 날짜의 전후 1일)
start_date_plot = pd.to_datetime(TARGET_DAY) - pd.Timedelta(days=0.5)
end_date_plot = pd.to_datetime(TARGET_DAY) + pd.Timedelta(days=0.5)

# 예측 결과 중 타겟 날짜 주변 하루치만 선택
forecast_plot = forecast[(forecast['ds'] >= start_date_plot) & (forecast['ds'] <= end_date_plot)]

# 그래프 생성
plt.figure(figsize=(15, 7))

# 예측 불확실성 구간
plt.fill_between(
    forecast_plot['ds'],
    forecast_plot['yhat_lower'],
    forecast_plot['yhat_upper'],
    color='grey',
    alpha=0.3,
    label='예측 불확실성 구간 (80%)'
)

# 예측값
plt.plot(forecast_plot['ds'], forecast_plot['yhat'], color='red', label='예측값 (yhat)')

# 1년 전 실제 데이터(2024년 8월 15일)를 예측값과 비교
actual_2024_08_15 = prophet_df[
    (prophet_df['ds'] >= pd.to_datetime('2024-08-15')) & 
    (prophet_df['ds'] < pd.to_datetime('2024-08-16'))
]
actual_2024_08_15['ds_shifted'] = actual_2024_08_15['ds'] + pd.DateOffset(years=1)
plt.plot(
    actual_2024_08_15['ds_shifted'], 
    actual_2024_08_15['y'], 
    color='blue', 
    linestyle='--', 
    label='1년 전 실제값 (2024-08-15)'
)

# 그래프 제목과 레이블 설정
plt.title(f'{TARGET_DAY} 15분 단위 전력 사용량 예측', fontsize=16)
plt.xlabel("시간", fontsize=12)
plt.ylabel("전력 사용량 (kWh)", fontsize=12)
plt.legend()
plt.grid(True)
plt.gca().xaxis.set_major_formatter(mdates.DateFormatter('%m-%d %H:%M'))
plt.xticks(rotation=45, ha='right')
plt.tight_layout()

plt.savefig('prophet_one_day_forecast.png')
plt.show()