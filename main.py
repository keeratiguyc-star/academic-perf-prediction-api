from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
import joblib
import numpy as np
from schemas import StudentInput
import os

app = FastAPI()

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
model = joblib.load(os.path.join(BASE_DIR, "model.pkl"))

# CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

model, encoder = joblib.load("model.pkl")

@app.post("/predict")
def predict(data: StudentInput):
    input_list = [[
        data.attendance,
        data.attitude,
        data.homework,
        data.exam,
        data.extra
    ]]

    encoded = encoder.transform(input_list)

    prediction = model.predict(encoded)[0]
    probabilities = model.predict_proba(encoded)[0]

    classes = model.classes_

    prob_dict = {
        classes[i]: float(probabilities[i])
        for i in range(len(classes))
    }

    return {
        "prediction": prediction,
        "probabilities": prob_dict
    }

port = int(os.environ.get("PORT", 8000))

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=port)