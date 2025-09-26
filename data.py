import pandas as pd
import matplotlib.pyplot as plt


# CSV 불러오기
df = pd.read_csv("2508_M_7_01.csv")

# 시간 변환
df['Local Time'] = pd.to_datetime(df['Local Time'])
df = df.set_index('Local Time')

# 누적값 → 구간 사용량 (차분)
df['Energy_Used'] = df['Real Energy Into the Load'].diff()

# 음수/결측치 제거
df = df.dropna()
df = df[df['Energy_Used'] >= 0]

# 일 단위 합계
daily_usage = df['Energy_Used'].resample('D').sum()

print("✅ 일별 전력 사용량")
print(daily_usage.head())

# 시각화
plt.figure(figsize=(10,5))
plt.plot(daily_usage.index, daily_usage.values, marker='o')
plt.title("UPS1 Daily Energy Usage")
plt.xlabel("Date")
plt.ylabel("Energy Used (kWh?)")
plt.grid(True)
plt.show()
