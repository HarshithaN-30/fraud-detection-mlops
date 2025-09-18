import pickle
import pandas as pd
from fastapi import FastAPI
from pydantic import BaseModel
import uvicorn
import csv, time, os

# Load model + scaler
model = pickle.load(open("model.pkl", "rb"))
scaler = pickle.load(open("scaler.pkl", "rb"))

app = FastAPI()
LOG_FILE = "predictions_log.csv"

class Transaction(BaseModel):
    features: list

@app.post("/predict")
def predict(transaction: Transaction):
    df = pd.DataFrame([transaction.features])
    df_scaled = scaler.transform(df)
    pred = model.predict(df_scaled)[0]

    # log prediction
    log_exists = os.path.isfile(LOG_FILE)
    with open(LOG_FILE, "a", newline="") as f:
        writer = csv.writer(f)
        if not log_exists:
            writer.writerow(["timestamp"] + [f"f{i}" for i in range(len(transaction.features))] + ["prediction"])
        writer.writerow([time.time()] + transaction.features + [int(pred)])

    return {"prediction": int(pred)}

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)
