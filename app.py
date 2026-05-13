import streamlit as st
import pandas as pd
import numpy as np
import joblib
import os

from sklearn.ensemble import RandomForestRegressor

st.title("War Impact Analysis & Prediction System")

MODEL_PATH = "war_model.pkl"

# Create model automatically
if not os.path.exists(MODEL_PATH):

    data = pd.DataFrame({
        'war_level': [1,2,3,4,5],
        'oil_price': [70,80,95,110,130],
        'market_drop': [2,5,10,18,25],
        'inflation': [4,5,7,9,12],
        'company_loss': [5,10,20,35,50],
        'gdp_impact': [-0.5,-1.2,-2.5,-4.0,-6.5]
    })

    X = data[['war_level', 'oil_price', 'market_drop', 'inflation', 'company_loss']]
    y = data['gdp_impact']

    model = RandomForestRegressor()
    model.fit(X, y)

    joblib.dump(model, MODEL_PATH)

# Load model
model = joblib.load(MODEL_PATH)

# Inputs
war_level = st.slider("War Level", 1, 5)
oil_price = st.number_input("Oil Price")
market_drop = st.number_input("Market Drop %")
inflation = st.number_input("Inflation %")
company_loss = st.number_input("Company Loss %")

# Prediction
if st.button("Predict Impact"):

    features = np.array([[
        war_level,
        oil_price,
        market_drop,
        inflation,
        company_loss
    ]])

    prediction = model.predict(features)[0]

    st.success(f"Predicted GDP Impact: {round(prediction, 2)}%")
