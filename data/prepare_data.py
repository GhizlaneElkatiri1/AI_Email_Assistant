import pandas as pd
import os 
from sklearn.preprocessing import StandardScaler

csv_path = os.path.join("data", "campaigns.csv")

df = pd.read_csv(csv_path)
print("Dataset loaded successfully.")

df.columns = [col.strip().lower().replace('-', '_') for col in df.columns]

df['send_time'] = pd.to_datetime(df['send_time'].str.strip().str.replace('"', ''), format="%Y-%m-%d %H:%M")

df["hour_sent"] =  df['send_time'].dt.hour
df["day_of_week"] = df['send_time'].dt.dayofweek
df["is_weekend"] = df['day_of_week'].apply(lambda x: 1 if x >= 5 else 0)
df['subject_length'] = df['subject'].apply(len)
df["content_length"] = df['content'].apply(len)

scaler = StandardScaler()
df[["open_rate_scaled", "click_rate_scaled"]] = scaler.fit_transform(df[["open_rate", "click_rate"]])

processed_path = os.path.join("data", "processed_campaigns.csv")
df.to_csv(processed_path, index=False)
print("Data preprocessing complete. Processed data saved to 'data/processed_campaigns.csv'.")