from fastapi import FastAPI
from pydantic import BaseModel
import joblib
import numpy as np

app = FastAPI()

model = joblib.load("app/model.pkl")

class Input(BaseModel):
    features: list[float]

@app.get("/")
def home():
    return {"message": "ML Model is running!"}

@app.post("/predict")
def predict(data: Input):
    X = np.array(data.features).reshape(1, -1)
    pred = model.predict(X)
    return {"prediction": int(pred[0])}
