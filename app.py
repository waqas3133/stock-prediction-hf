from flask import Flask, request, jsonify
from flask_cors import CORS
import joblib
import numpy as np
import pandas as pd
import yfinance as yf

app = Flask(__name__)
CORS(app)  # Enable CORS for frontend
model = joblib.load('stock_model.joblib')
scaler = joblib.load('scaler.joblib')

def compute_features(ticker='AAPL', days=30):
    stock = yf.download(ticker, period=f'{days}d')
    if stock.empty:
        return {}
    df = stock[['Open', 'High', 'Low', 'Close', 'Volume']].iloc[-1:].copy()
    df['Daily_Return'] = stock['Close'].pct_change().iloc[-1]
    df['MA_5'] = stock['Close'].rolling(5).mean().iloc[-1]
    df['MA_10'] = stock['Close'].rolling(10).mean().iloc[-1]
    df['Volatility'] = stock['Close'].pct_change().rolling(10).std().iloc[-1]
    delta = stock['Close'].diff()
    gain = delta.where(delta > 0, 0).rolling(14).mean()
    loss = -delta.where(delta < 0, 0).rolling(14).mean()
    rs = gain / loss
    df['RSI'] = (100 - (100 / (1 + rs))).iloc[-1]
    return df.iloc[0].to_dict()

@app.route('/predict', methods=['POST'])
def predict():
    data = request.json or compute_features()
    if not data:
        return jsonify({'error': 'No data available'}), 400
    features_list = ['Open', 'High', 'Low', 'Close', 'Volume', 'Daily_Return', 'MA_5', 'MA_10', 'Volatility', 'RSI']
    features = [data.get(f, 0) for f in features_list]
    scaled = scaler.transform([features])
    proba = model.predict_proba(scaled)[0]
    return jsonify({'down': proba[0], 'up': proba[1]})

if __name__ == '__main__':
    app.run(host='0.0.0.0', port=7860)