from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import joblib
import pandas as pd
import os

app = FastAPI(title="Titanic Survival Prediction API")

# Load the model at startup
MODEL_PATH = "models/trained_RF_titanic_model.joblib"
if os.path.exists(MODEL_PATH):
    model = joblib.load(MODEL_PATH)
else:
    model = None

# Define the expected input data format
class PassengerData(BaseModel):
    Pclass: int
    Age: float
    SibSp: int
    Parch: int
    Fare: float
    Sex_male: int
    # Add any other features your specific model requires!

@app.get("/")
def health_check():
    """Endpoint 1: Check if the API is running and model is loaded."""
    if model is None:
        raise HTTPException(status_code=500, detail="Model not found!")
    return {"status": "healthy", "message": "Titanic API is running."}

@app.post("/predict")
def predict_survival(passenger: PassengerData):
    """Endpoint 2: Make a prediction."""
    if model is None:
        raise HTTPException(status_code=500, detail="Model not found!")
    
    # Convert input data to a DataFrame
    input_df = pd.DataFrame([passenger.dict()])
    
    # Make prediction
    prediction = model.predict(input_df)
    
    # Return result (0 = Did not survive, 1 = Survived)
    result = "Survived" if prediction[0] == 1 else "Did not survive"
    return {"prediction": int(prediction[0]), "result": result}
