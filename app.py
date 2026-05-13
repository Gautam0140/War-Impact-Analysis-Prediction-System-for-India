from flask import Flask, request, jsonify
from flask_cors import CORS
import joblib
import numpy as np
from utils import get_risk_label

app = Flask(__name__)
CORS(app)

model = joblib.load('war_model.pkl')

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
