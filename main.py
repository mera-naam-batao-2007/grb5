import joblib
import pandas as pd
import json
from fastapi import FastAPI, Header, HTTPException
from pydantic import BaseModel
from fastapi.middleware.cors import CORSMiddleware # <-- ADD THIS IMPORT
import os

# Initialize the FastAPI app
app = FastAPI(title="Crop Yield Prediction API")

# --- ADD THE CORS MIDDLEWARE ---
# This is required to allow your website to communicate with your API
origins = ["*"] 

app.add_middleware(
    CORSMiddleware,
    allow_origins=origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# --- The rest of your code is perfect ---

# --- Loading necessary files ---
model = joblib.load('xgboost_crop_yield_final_model.pkl')
with open('model_columns.json', 'r') as f:
    model_columns = json.load(f)

# --- Pydantic Model for Input Validation ---
class Features(BaseModel):
    Location_State: str
    Crop_Type: str
    Soil_Type: str
    Soil_pH_pH: float
    Farm_Size_Hectares: float
    Temperature_C: float
    Humidity_Percent: float
    Rainfall_mm: float
    Nitrogen_mg_kg: float
    Phosphorus_mg_kg: float
    Potassium_mg_kg: float
    Planting_Date_dd_mm_yyyy: str

# --- API Endpoint ---
@app.get("/")
def read_root():
    return {"message": "Welcome to the Crop Yield Prediction API"}

@app.post("/predict")
def predict_yield(payload: Features, x_api_key: str = Header(None)):
    if x_api_key != "your-secret-key":
        raise HTTPException(status_code=401, detail="Unauthorized")

    input_df = pd.DataFrame([payload.dict()])
    
    input_df.columns = [
        'Location (State)', 'Crop Type', 'Soil Type', 'Soil pH (pH)', 
        'Farm Size (Hectares)', 'Temperature (°C)', 'Humidity (%)', 
        'Rainfall (mm)', 'Nitrogen (mg/kg)', 'Phosphorus (mg/kg)', 
        'Potassium (mg/kg)', 'Planting Date (dd/mm/yyyy)'
    ]

    date_column = 'Planting Date (dd/mm/yyyy)'
    input_df[date_column] = pd.to_datetime(input_df[date_column], format='%d/%m/%Y')
    input_df['Planting_Month'] = input_df[date_column].dt.month
    input_df = input_df.drop(columns=[date_column])

    categorical_cols = ['Location (State)', 'Crop Type', 'Soil Type']
    input_df = pd.get_dummies(input_df, columns=categorical_cols)

    input_df = input_df.reindex(columns=model_columns, fill_value=0)

    prediction = model.predict(input_df)

    return {"predicted_yield_kg_per_hectare": float(prediction[0])}
