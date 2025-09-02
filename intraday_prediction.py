import argparse
import joblib
import pandas as pd
import os
from datetime import datetime
from typing import Tuple
from utils.alpha_vantage_loader import AlphaVantageLoader
from utils.technical import generate_technical_features
from utils.validation import tune_random_forest, calculate_feature_importance
from sklearn.model_selection import train_test_split
import time

class IntraDayPredictor:
    def __init__(self, symbol: str, api_key: str):
        """Initialize predictor with symbol and API key."""
        self.symbol = symbol
        self.loader = AlphaVantageLoader(api_key, symbol)
        self.cache_dir = "data_cache"  # Match loader's default cache directory
        self.model = None
        self.feature_columns = None
        self.data_status = None  # Track data freshness status
        self.latest_features = None  # Store latest features for prediction
        self.cached_data = None  # Cache for storing fetched data
        self.last_fetch_time = None  # Timestamp of last data fetch
        
    def _get_latest_data(self, data: pd.DataFrame, lookback_minutes: int = 30) -> pd.DataFrame:
        """Get latest data from passed DataFrame."""
        return data.tail(lookback_minutes)
        
    def _get_model_paths(self):
        """Get symbol-specific paths for model files."""
        symbol_name = self.symbol.replace('^', '').replace('.', '_')
        return {
            'model': f"{symbol_name}_intraday_model.joblib",
            'features': f"{symbol_name}_intraday_features.joblib"
        }
        
    def train_model(self, data: pd.DataFrame, lookback_minutes: int = 240):
        """Train model on recent intraday data."""
        # Get historical data from passed DataFrame
        training_data = self._get_latest_data(data, lookback_minutes)
        if training_data.empty:
            raise ValueError("No data available for training")
            
        print("\n=== Model Training ===")
        
        # Prepare features and target
        features_df = self.loader.prepare_prediction_data(training_data)
        technical_features = generate_technical_features(features_df)
        
        # Combine all features
        time_columns = ['Hour', 'Minute', 'Is_Morning']
        feature_columns = technical_features.columns.tolist() + time_columns
        
        # Ensure consistent column order
        X = pd.concat([
            technical_features,
            features_df[time_columns]
        ], axis=1)[feature_columns]  # Explicitly specify column order
        
        # Handle missing values
        X = X.fillna(method='ffill').fillna(method='bfill').fillna(0)
        self.latest_features = X.iloc[-1:]  # Store latest features
        y = features_df['Target']
        
        # Train model
        print("• Training model...")
        model, best_params, best_score = tune_random_forest(X, y)
        print(f"• Training score: {best_score:.4f}")
        
        # Save model and features
        paths = self._get_model_paths()
        joblib.dump(model, paths['model'])
        joblib.dump(feature_columns, paths['features'])
        
        self.model = model
        self.feature_columns = feature_columns
        
    def cleanup(self):
        """Clean up model files and cached data after prediction."""
        try:
            # Delete model files
            paths = self._get_model_paths()
            if os.path.exists(paths['model']):
                os.remove(paths['model'])
            if os.path.exists(paths['features']):
                os.remove(paths['features'])
                
            # Delete parquet files from cache directory
            cache_dir = os.path.join(self.cache_dir, "intraday")
            for file in os.listdir(cache_dir):
                if file.startswith(self.symbol) and file.endswith('.parquet'):
                    os.remove(os.path.join(cache_dir, file))
                    
            # Reset instance variables
            self.model = None
            self.feature_columns = None
            self.data_status = None
            self.latest_features = None
            self.cached_data = None
            self.last_fetch_time = None
        except Exception as e:
            print(f"Error during cleanup: {str(e)}")
            
    def predict_next_15min(self, data: pd.DataFrame):
        """Predict price movement for next 15 minutes."""
        if self.model is None:
            paths = self._get_model_paths()
            if os.path.exists(paths['model']) and os.path.exists(paths['features']):
                self.model = joblib.load(paths['model'])
                self.feature_columns = joblib.load(paths['features'])
            else:
                self.train_model(data)
                
        # Get latest data from passed DataFrame
        latest_data = self._get_latest_data(data, 30)  # Get last 30 minutes
        if latest_data.empty:
            raise ValueError("No recent data available")
        
        # Check if data is older than 2 minutes and retrain if needed
        current_time = datetime.now()
        data_age = (current_time - latest_data.index[-1]).total_seconds()
        if data_age > 120:  # 2 minutes
            print(f"\n=== Data Status ===")
            print(f"• Note: Data is {data_age/60:.1f} minutes old")
            print("• Retraining model with latest data...")
            self.train_model(data)
            latest_data = self._get_latest_data(data, 30)
            
        # Prepare features
        features_df = self.loader.prepare_prediction_data(latest_data)
        technical_features = generate_technical_features(features_df)
        
        # Combine features
        time_columns = ['Hour', 'Minute', 'Is_Morning']
        latest_features = pd.concat([
            technical_features,
            features_df[time_columns]
        ], axis=1)[self.feature_columns].iloc[-1:]  # Use saved feature order
        
        # Handle missing values and verify features
        latest_features = latest_features.fillna(method='ffill').fillna(method='bfill').fillna(0)
        missing_features = set(self.feature_columns) - set(latest_features.columns)
        if missing_features:
            raise ValueError(f"Missing features: {missing_features}")
        
        # Store latest features for prediction
        self.latest_features = latest_features[self.feature_columns].iloc[-1:]
        
        # Make prediction
        prob = self.model.predict_proba(self.latest_features)[0]
        prediction = 1 if prob[1] >= 0.55 else 0  # Threshold for intraday
        confidence = prob[1] if prediction == 1 else prob[0]
        
        # Get feature importance for this prediction
        importance = pd.DataFrame({
            'feature': self.feature_columns,
            'value': latest_features.iloc[0].values,
            'importance': self.model.feature_importances_
        }).sort_values('importance', ascending=False)
        
        # Print report
        self._print_prediction_report(prediction, confidence, latest_data, importance.head())
        
    def get_latest_features(self):
        """Get the latest features used for prediction."""
        if self.latest_features is None:
            raise ValueError("No prediction has been made yet")
        return self.latest_features
        
    def _print_prediction_report(self, prediction: int, confidence: float, latest_data: pd.DataFrame, top_features: pd.DataFrame):
        """Print formatted prediction report."""
        current_price = latest_data['Close'].iloc[-1]
        current_time = datetime.now()
        
        print("\n=== Intraday Prediction Report ===")
        print(f"Asset: {self.symbol}")
        print(f"Time: {current_time.strftime('%Y-%m-%d %H:%M:%S')}")
        print(f"Current Price: ${current_price:.2f}")
        print(f"Data Status: {self.data_status}")  # Display data freshness status
        print("\nPREDICTION (Next 15 Minutes)")
        print("-----------------")
        # Determine signal strength
        if confidence > 0.70:
            strength = "Strong"
        elif confidence > 0.60:
            strength = "Moderate"
        else:
            strength = "Weak"
            
        print(f"Direction: {'UP' if prediction == 1 else 'DOWN'}")
        print(f"Prediction Confidence: {confidence:.1%}")
        print(f"Signal Strength: {strength}")
        
        # Calculate quick stats
        price_change = latest_data['Close'].pct_change().iloc[-1] * 100
        volume_change = latest_data['Volume'].pct_change().iloc[-1] * 100
        
        print("\nRECENT ACTIVITY")
        print("-----------------")
        print(f"1-Min Price Change: {price_change:.2f}%")
        print(f"1-Min Volume Change: {volume_change:.2f}%")
        
        print("\nKEY FACTORS")
        print("-----------------")
        for _, row in top_features.iterrows():
            value = row['value']
            feature = row['feature']
            
            # Add context based on feature type
            if 'RSI' in feature:
                context = "(Overbought > 70, Oversold < 30)"
            elif 'MACD' in feature:
                context = "(Trend indicator)"
            elif 'BB_' in feature:
                context = "(Bollinger Band)"
            elif 'Price_to' in feature:
                context = "(Relative to moving average)"
            elif feature in ['Hour', 'Minute']:
                context = "(Time of day)"
            elif 'Volume' in feature:
                context = "(Volume analysis)"
            else:
                context = ""
            
            print(f"{feature}: {value:.2f} {context} (importance: {row['importance']:.1%})")
        
        print("\nDISCLAIMERS")
        print("-----------------")
        print("- Predictions are based on technical analysis only")
        print("- Past performance does not guarantee future results")
        print("- Market conditions can change rapidly")
        print("- This is not financial advice")

def main():
    parser = argparse.ArgumentParser(description="Intraday Market Prediction Tool")
    parser.add_argument("--symbol", required=True, help="Trading symbol (e.g., AAPL)")
    parser.add_argument("--api-key", required=True, help="Alpha Vantage API key")
    args = parser.parse_args()
    
    predictor = IntraDayPredictor(args.symbol, args.api_key)
    
    try:
        predictor.predict_next_15min()
    except Exception as e:
        print(f"Error during prediction: {str(e)}")

if __name__ == "__main__":
    main()
