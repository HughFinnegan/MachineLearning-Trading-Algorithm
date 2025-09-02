from flask import Flask, render_template, jsonify, redirect
from flask_socketio import SocketIO, emit
from threading import Thread
import sys
import io
import time
import pandas as pd
from datetime import datetime
from intraday_prediction import IntraDayPredictor
from utils.technical import generate_technical_features
import os
from dotenv import load_dotenv

load_dotenv(override=True)  # Load environment variables

# Configure API key
ALPHA_VANTAGE_API_KEY = os.getenv('ALPHA_VANTAGE_API_KEY')
if not ALPHA_VANTAGE_API_KEY:
    raise ValueError("ALPHA_VANTAGE_API_KEY not found in environment variables")

app = Flask(__name__)
socketio = SocketIO(app, cors_allowed_origins="*")

# Cache for storing prediction results
prediction_cache = {}

# Capture print output for terminal display
class OutputCapture:
    def __init__(self, socket):
        self.socket = socket
        self.original_stdout = sys.stdout
        self.buffer = io.StringIO()

    def write(self, text):
        self.buffer.write(text)
        if '\n' in text:
            self.flush()
        self.original_stdout.write(text)

    def flush(self):
        text = self.buffer.getvalue()
        if text.strip():  # Only emit non-empty lines
            socketio.emit('terminal_output', {'type': 'terminal', 'message': text.strip()})
        self.buffer.truncate(0)
        self.buffer.seek(0)

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/loading/<symbol>')
def loading(symbol):
    return render_template('loading.html')

@app.route('/result/<symbol>')
def result(symbol):
    if symbol not in prediction_cache:
        return redirect('/')
    return render_template('result.html')

@app.route('/api/result/<symbol>')
def get_result(symbol):
    if symbol not in prediction_cache:
        return jsonify({'error': 'No prediction found'}), 404
    return jsonify(prediction_cache[symbol])

@app.route('/api/predict/<symbol>')
def predict(symbol):
    try:
        api_key = os.getenv('ALPHA_VANTAGE_API_KEY')
        if not api_key:
            return jsonify({'error': 'API key not configured'}), 500

        # Capture print output
        sys.stdout = OutputCapture(socketio)

        # Create predictor and emit status
        socketio.emit('status_update', {'status': 'Initializing model...', 'progress': 10})
        predictor = IntraDayPredictor(symbol, api_key)

        try:
            # Get market data
            socketio.emit('status_update', {'status': 'Getting market data...', 'progress': 20})
            market_data, status = predictor.loader.get_latest_data(240)  # Get enough data for training and prediction
            if market_data.empty:
                raise ValueError("Could not retrieve market data. Please check if the market is open and data is available.")
                
            print(f"Data status: {status}")
            print(f"Data points available: {len(market_data)}")
            print(f"Time range: {market_data.index.min()} to {market_data.index.max()}")
            print(f"Last data point age: {(datetime.now() - market_data.index[-1]).total_seconds() / 60:.1f} minutes old")
            
            # Train model with the data
            socketio.emit('status_update', {'status': 'Training model with latest data...', 'progress': 40})
            predictor.train_model(market_data)
            
            # Make prediction with same data
            socketio.emit('status_update', {'status': 'Making prediction...', 'progress': 60})
            predictor.predict_next_15min(market_data)
                
            # Calculate metrics from data
            price = market_data['Close'].iloc[-1]
            price_change = market_data['Close'].pct_change().iloc[-1] * 100
            rsi = predictor.loader.calculate_rsi(market_data).iloc[-1]
            macd = predictor.loader.calculate_macd(market_data).iloc[-1]
            
            # Get prediction probabilities using prepared features
            prob = predictor.model.predict_proba(predictor.get_latest_features())[0]
            prediction = 'UP' if prob[1] >= 0.55 else 'DOWN'
            confidence = prob[1] if prediction == 'UP' else prob[0]
            
            # Get importance scores using stored feature columns
            importance = list(zip(predictor.feature_columns, predictor.model.feature_importances_))
            importance.sort(key=lambda x: x[1], reverse=True)
            top_factors = importance[:5]
            
            socketio.emit('status_update', {'status': 'Prediction complete!', 'progress': 100})
        finally:
            # Reset stdout
            sys.stdout = sys.stdout.original_stdout

        # Format and cache response
        response = {
            'prediction': prediction,
            'confidence': confidence,
            'current_price': float(price),
            'price_change': float(price_change),
            'factors': [
                {'name': 'RSI', 'value': f'{rsi:.2f}'},
                {'name': 'MACD', 'value': f'{macd:.2f}'},
                *[{'name': factor[0], 'value': f'{factor[1]:.3f}'} for factor in top_factors]
            ]
        }
        
        # Store in cache
        prediction_cache[symbol] = response

        # Clean old cache entries
        for key in list(prediction_cache.keys()):
            if key != symbol:
                prediction_cache.pop(key, None)

        # Clean up prediction files now that results are cached
        predictor.cleanup()

        return jsonify(response)

    except Exception as e:
        return jsonify({'error': str(e)}), 500

@socketio.on('connect')
def handle_connect():
    emit('terminal_output', {'type': 'terminal', 'message': 'Connected to server'})

@socketio.on('disconnect')
def handle_disconnect():
    emit('terminal_output', {'type': 'terminal', 'message': 'Disconnected from server'})

@socketio.on('terminal_output')
def handle_terminal_output(message):
    emit('terminal_output', {'type': 'terminal', 'message': message}, broadcast=True)

if __name__ == '__main__':
    socketio.run(app, debug=True)
