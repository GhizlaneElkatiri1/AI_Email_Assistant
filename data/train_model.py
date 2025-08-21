import pandas as pd
import xgboost as xgb
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, r2_score
import os
import joblib

df = pd.read_csv("data/processed_campaigns.csv")
print("Dataset loaded successfully.")

X = df.drop(columns=["click_rate", "subject", "content", "send_time"])
y = df['click_rate']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)
print(f"📏 Taille test set: {len(X_test)}")

model = xgb.XGBRegressor(n_estimators=100, learning_rate=0.1, max_depth=4, random_state=42)
model.fit(X_train, y_train)
print("Model training complete.")

y_pred = model.predict(X_test)
mse = mean_squared_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)

print(f"📊 Model Evaluation:")
print(f"• Mean Squared Error (MSE): {mse:.4f}")
print(f"• R2 Score: {r2:.4f}")

os.makedirs("models", exist_ok=True)
joblib.dump(model, "models/click_rate_model.pkl")
print("💾 Model saved to 'models/click_rate_model.pkl'")