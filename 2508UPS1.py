import pandas as pd
import matplotlib.pyplot as plt
import numpy as np

# 1. CSV 불러오기
df = pd.read_csv("2508_ACB_4_02.csv")

# 2. 시간 변환
df['Local Time'] = pd.to_datetime(df['Local Time'])
df = df.set_index('Local Time')

# 3. 누적값 → 구간 사용량 (차분)
df['Energy_Used'] = df['Real Energy Into the Load'].diff()

# 4. 음수/결측치 제거
df = df.dropna()
df = df[df['Energy_Used'] >= 0]

# 5. 일 단위 합계
daily_usage = df['Energy_Used'].resample('D').sum()

# 6. 이상치 탐지 (IQR 방법)
Q1 = daily_usage.quantile(0.25)
Q3 = daily_usage.quantile(0.75)
IQR = Q3 - Q1
lower_bound = Q1 - 1.5 * IQR
upper_bound = Q3 + 1.5 * IQR

outliers = daily_usage[(daily_usage < lower_bound) | (daily_usage > upper_bound)]

print("✅ 이상치 데이터:")
print(outliers)

# 7. 시각화
plt.figure(figsize=(12,6))
plt.plot(daily_usage.index, daily_usage.values, marker='o', label="Daily Usage")
plt.scatter(outliers.index, outliers.values, color='red', s=100, label="Outliers")  # 빨간 점으로 표시
plt.title("Daily Energy Usage with Outliers Highlighted")
plt.xlabel("Date")
plt.ylabel("Energy Used (kWh?)")
plt.legend()
plt.grid(True)
plt.show()
