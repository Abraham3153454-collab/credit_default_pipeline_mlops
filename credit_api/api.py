# CI/CD test - actualización para disparar el workflow V4
from fastapi import FastAPI
from pydantic import BaseModel
import pickle
import pandas as pd
import numpy as np

app = FastAPI(title = 'Credit Default Predict API')

with open('credit_model.pkl', 'rb') as f:
    data = pickle.load(f)
    model = data['model']
    scaler = data['scaler']

class CustomerData(BaseModel):
    limit_bal: float
    sex: int
    education: int
    marriage: int
    age: int
    pay_0: int
    pay_2: int
    pay_3: int
    pay_4: int
    pay_5: int
    pay_6: int
    bill_amt1: float
    bill_amt2: float
    bill_amt3: float
    bill_amt4: float
    bill_amt5: float
    bill_amt6: float
    pay_amt1: float
    pay_amt2: float
    pay_amt3: float
    pay_amt4: float
    pay_amt5: float
    pay_amt6: float
@app.post('/predict')
def predcit_customer_defalut(data: CustomerData):
    input_data = pd.DataFrame([data.model_dump()])
    expected_columns = ['limit_bal',
                        'sex',
                        'education',
                        'marriage',
                        'age',
                        'pay_0',
                        'pay_2',
                        'pay_3',
                        'pay_4',
                        'pay_5',
                        'pay_6',
                        'bill_amt1',
                        'bill_amt2',
                        'bill_amt3',
                        'bill_amt4',
                        'bill_amt5',
                        'bill_amt6',
                        'pay_amt1',
                        'pay_amt2',
                        'pay_amt3',
                        'pay_amt4',
                        'pay_amt5',
                        'pay_amt6']
    
    input_data = input_data[expected_columns]
    input_scaled = scaler.transform(input_data)
    prediction = model.predict(input_scaled)[0]
    probability = model.predict_proba(input_scaled)[0][1]

    return {
        "prediction": int(prediction),
        "probability_default" : float(probability),
        "message": "El cliente caerá en mora." if prediction == 1 else "El cliente no caerá en mora."
    }

