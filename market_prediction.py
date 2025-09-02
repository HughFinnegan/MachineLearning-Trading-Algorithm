import argparse
import joblib
import pandas as pd
import os
from datetime import datetime
import matplotlib.pyplot as plt
from utils.data_loader import DataLoader
from utils.technical import generate_technical_features
from utils.validation import evaluate_predictions
from model_creation import create_and_save_features_and_model

class MarketPredictor:
    def __init__(self, symbol="^GSPC"):
        self.symbol = symbol
        self.model = None
        self.data = None
        self.features = None
        self.feature_columns = None
        
    def _get_model_paths(self):
        """Get symbol-specific paths for model files."""
        symbol_name = self.symbol.replace('^', '').replace('.', '_')
        return {
            'model': f"{symbol_name}_rf_model.joblib",
            'features': f"{symbol_name}_features.joblib",
            'predictors': f"{symbol_name}_predictors.joblib"
        }
        
    def load_or_create_model(self):
        """Load existing model or create new one."""
        paths = self._get_model_paths()
        model_path = paths['model']
        features_path = paths['features']
        predictors_path = paths['predictors']
        
        if not all(os.path.exists(f) for f in [model_path, features_path, predictors_path]):
            print(f"Creating new model for {self.symbol}...")
            self.model, self.data, self.feature_columns = create_and_save_features_and_model(
                self.symbol, features_path, model_path, predictors_path
            )
        else:
            print("Loading existing model and features...")
            self.model = joblib.load(model_path)
            self.data = joblib.load(features_path)
            self.feature_columns = joblib.load(predictors_path)
    
    def predict_next_day(self):
        """Predict market movement for the next day."""
        if self.model is None:
            self.load_or_create_model()
            
        self.strength = None  # Initialize prediction strength
            
        # Get latest data
        loader = DataLoader(self.symbol)
        latest_data = loader.get_latest_data(days=100)
        
        # Generate features
        features = generate_technical_features(latest_data)
        latest_features = features.iloc[-1:]
        
        # Make prediction with adjusted thresholds for individual stocks
        prob = self.model.predict_proba(latest_features[self.feature_columns])[0]
        # Use a lower threshold for high-volatility stocks
        threshold = 0.52 if self.symbol != "^GSPC" else 0.54
        prediction = 1 if prob[1] >= threshold else 0
        confidence = prob[1] if prediction == 1 else prob[0]
        
        # Prediction strength classification
        if confidence > 0.6:
            self.strength = "Strong"
        elif confidence > 0.52:
            self.strength = "Moderate"
        else:
            self.strength = "Weak"
        
        # Calculate risk metrics
        volatility = latest_data['Close'].pct_change().std() * 100
        rsi = features['RSI_14'].iloc[-1]
        
        self._print_prediction_report(prediction, confidence, volatility, rsi, latest_data)
        
    def _print_prediction_report(self, prediction, confidence, volatility, rsi, latest_data, strength=None):
        """Print formatted prediction report."""
        current_price = latest_data['Close'].iloc[-1]
        
        print("\n=== Market Prediction Report ===")
        print(f"Asset: {self.symbol}")
        print(f"Date: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        print("\nPREDICTION")
        print("-----------------")
        print(f"Direction: {'UP' if prediction == 1 else 'DOWN'}")
        print(f"Confidence: {confidence:.1%}")
        print(f"Signal Strength: {self.strength}")
        
        print("\nMETRICS")
        print("-----------------")
        print(f"Current Price: ${current_price:.2f}")
        print(f"RSI (14-day): {rsi:.1f}")
        print(f"Volatility (Daily): {volatility:.1f}%")
        
        print("\nRISK ASSESSMENT")
        print("-----------------")
        risk_level = "HIGH" if volatility > 2 else "MEDIUM" if volatility > 1 else "LOW"
        print(f"Risk Level: {risk_level}")
        
        if rsi > 70:
            print("WARNING: Overbought conditions")
        elif rsi < 30:
            print("WARNING: Oversold conditions")
            
        
def main():
    parser = argparse.ArgumentParser(description="Market Prediction Tool")
    parser.add_argument("--symbol", default="^GSPC", help="Trading symbol (default: ^GSPC)")
    args = parser.parse_args()
    
    predictor = MarketPredictor(args.symbol)
    predictor.predict_next_day()

if __name__ == "__main__":
    main()
