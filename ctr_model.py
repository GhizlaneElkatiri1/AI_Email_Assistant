# import pandas as pd
# from sklearn.model_selection import train_test_split
# from sklearn.ensemble import RandomForestRegressor
# from sklearn.metrics import mean_squared_error, r2_score
# import joblib


# df = pd.read_csv("email_campaign_ctr.csv")

# print("✅ Dataset loaded, shape:", df.shape)
# print(df.head())

# # 2. Features و Target
# X = df.drop("ClickRate", axis=1)
# y = df["ClickRate"]

# # 3. Train/Test split
# X_train, X_test, y_train, y_test = train_test_split(
#     X, y, test_size=0.2, random_state=42
# )

# # training model 
# model = RandomForestRegressor(
#     n_estimators=200,
#     random_state=42,
#     max_depth=10
# )
# model.fit(X_train, y_train)


# y_pred = model.predict(X_test)
# print("📊 MSE:", mean_squared_error(y_test, y_pred))
# print("📊 R² Score:", r2_score(y_test, y_pred))


# joblib.dump(model, "ctr_model.pkl")
# print("✅ Model saved as ctr_model.pkl")

# new_email = pd.DataFrame([{
#     "SubjectLength": 45,
#     "BodyLength": 120,
#     "DayOfWeek": 2,
#     "NumLinks": 2,
#     "Hour": 10,
#     "SpamScore": 0.15
# }])

# prediction = model.predict(new_email)
# print("✅ Predicted CTR:", round(prediction[0], 4))

# ctr_model.py
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
import joblib

features = [
    "SubjectLength",
    "NumLinks",
    "Hour",
    "DayOfWeek",
    "IsWeekend",
    "ContentLength",
    "SpamScore",
    "AnotherFeature"
]

import numpy as np
np.random.seed(42)


data = pd.DataFrame({
    "SubjectLength": np.random.randint(5, 100, 500),
    "NumLinks": np.random.randint(0, 10, 500),
    "Hour": np.random.randint(0, 24, 500),
    "DayOfWeek": np.random.randint(0, 7, 500),
    "IsWeekend": np.random.randint(0, 2, 500),
    "ContentLength": np.random.randint(50, 1000, 500),
    "SpamScore": np.random.rand(500),
    "AnotherFeature": np.random.randint(0, 5, 500),
    "CTR": np.random.rand(500)  # target
})

X = data[features]
y = data["CTR"]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)


model = RandomForestRegressor(n_estimators=100, random_state=42)
model.fit(X_train, y_train)


joblib.dump(model, "ctr_model.pkl")

print("✅ Model trained and saved as ctr_model.pkl with features:", features)
