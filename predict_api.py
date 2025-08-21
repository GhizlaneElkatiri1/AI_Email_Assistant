from fastapi import FastAPI
from pydantic import BaseModel
import pickle 
import numpy as np

with open("models/click_rate_model.pkl", "rb") as f:
    model = pickle.load(f)

app = FastAPI()

class CampaignData(BaseModel):
    subject_length: float
    num_link: float
    hour_sent: int
    day_of_week: int
    is_weekend: int
    content_length: float
    spam_score: float
    another_feature: float

@app.post("/predict")
def predict(data: CampaignData):
    features = np.array([[
        data.subject_length,
        data.num_link,
        data.hour_sent,
        data.day_of_week,
        data.is_weekend,
        data.content_length,
        data.spam_score,
        data.another_feature
    ]])
    prediction = model.predict(features)[0]
    return {"predicted_click_rate": round(float(prediction), 4)}
