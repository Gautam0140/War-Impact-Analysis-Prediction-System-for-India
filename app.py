from flask import Flask, request, jsonify
from flask_cors import CORS
import joblib
import numpy as np
from utils import get_risk_label

app = Flask(__name__)
CORS(app)

import os
import pandas as pd
from sklearn.ensemble import RandomForestRegressor

MODEL_PATH = "war_model.pkl"

if not os.path.exists(MODEL_PATH):

    data = pd.read_csv("dataset.csv")

    X = data[['war_level', 'oil_price', 'market_drop', 'inflation', 'company_loss']]
    y = data['gdp_impact']

    model = RandomForestRegressor()
    model.fit(X, y)

    joblib.dump(model, MODEL_PATH)

model = joblib.load(MODEL_PATH)

@app.route('/')
def home():
    return jsonify({
        'message': 'War Impact Analysis API Running'
    })

@app.route('/predict', methods=['POST'])
def predict():
    data = request.json

    features = np.array([[
        data['war_level'],
        data['oil_price'],
        data['market_drop'],
        data['inflation'],
        data['company_loss']
    ]])

    prediction = model.predict(features)[0]

    response = {
        'predicted_gdp_impact': round(prediction, 2),
        'risk_level': get_risk_label(data['war_level'])
    }

    return jsonify(response)

if __name__ == '__main__':
    app.run(debug=True)
