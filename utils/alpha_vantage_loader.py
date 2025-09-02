import os
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import requests
import time
import re
from typing import Dict, Optional, Tuple

class AlphaVantageLoader:
    def redact_api_key(self, message: str) -> str:
        """Redact API key from any message to avoid exposing sensitive information."""
        if self.api_key in message:
            return message.replace(self.api_key, "REDACTED_API_KEY")
        return message

    def __init__(self, api_key: str, symbol: str, cache_dir: str = "data_cache"):
        """Initialize AlphaVantage data loader with API key and caching."""
        self.api_key = api_key
        self.symbol = symbol
        self.cache_dir = cache_dir
        self.base_url = "https://www.alphavantage.co/query"
        self.data_cache = {}
        
        # Create cache directory if it doesn't exist
        os.makedirs(cache_dir, exist_ok=True)
        os.makedirs(os.path.join(cache_dir, "intraday"), exist_ok=True)
        
    def _get_cache_path(self, date: datetime) -> str:
        """Get path for cached parquet file."""
        return os.path.join(
            self.cache_dir,
            "intraday",
            f"{self.symbol}_{date.strftime('%Y%m%d')}.parquet"
        )
        
    def _fetch_intraday_data(self, interval: str = "1min", outputsize: str = "compact") -> pd.DataFrame:
        """Fetch intraday data from Alpha Vantage."""
        print(f"=== Data Retrieval ===")
        print(f"• Fetching {interval} data for {self.symbol}...")
        
        params = {
            "function": "TIME_SERIES_INTRADAY",
            "symbol": self.symbol,
            "interval": interval,
            "apikey": self.api_key,
            "outputsize": outputsize,
            "datatype": "json",
            "adjusted": "true"
        }
        
        try:
            response = requests.get(self.base_url, params=params)
            response.raise_for_status()
            data = response.json()
            
            # Check for API error messages
            if "Error Message" in data:
                print(f"API Error: {data['Error Message']}")
                return pd.DataFrame()
                
            if "Note" in data:
                print(f"API Note: {data['Note']}")
                # Check if this is a rate limit message
                if "API rate limit" in data["Note"]:
                    print("API rate limit reached. Using cached data if available.")
                    return pd.DataFrame()

            if "Information" in data:
                log_message = f"API Information: {data['Information']}"
                redacted = self.redact_api_key(log_message) 
                print(redacted) 
                # Check if this is a rate limit message
                if "API rate limit" in data["Information"]:
                    print("API rate limit reached. Using cached data if available.")
                    return pd.DataFrame()
            
            # Extract time series data
            time_series_key = f"Time Series ({interval})"
            if time_series_key not in data:
                print("DEBUG: Response keys:", list(data.keys()))
                print("DEBUG: Full response:", data)
                
                # Only retry with full size if no limits or errors
                if (outputsize == "compact" and 
                    "Information" not in data and 
                    "Note" not in data):
                    print("Retrying with full data size...")
                    return self._fetch_intraday_data(interval, "full")
                    
                raise ValueError(f"No intraday data available for {self.symbol}")
                
            df = pd.DataFrame.from_dict(
                data[time_series_key], 
                orient='index',
                dtype=float
            )
            
            # Rename columns to standard format
            df.columns = [c.split(". ")[1].capitalize() for c in df.columns]
            df.index = pd.to_datetime(df.index)
            
            df = df.sort_index()  # Ensure chronological order
            
            # Print detailed debug info
            if not df.empty:
                print(f"• Retrieved {len(df)} minutes of data")
                print(f"• Time Range: {df.index.min()} to {df.index.max()}")
            
            return df
            
        except requests.exceptions.RequestException as e:
            print(f"Network error fetching data: {str(e)}")
            if hasattr(e, 'response'):
                print(f"Response status: {e.response.status_code}")
                print(f"Response content: {e.response.text[:500]}...")
            return pd.DataFrame()
        except Exception as e:
            print(f"Error processing data: {str(e)}")
            return pd.DataFrame()
            
    def get_latest_data(self, lookback_minutes: int = 30) -> Tuple[pd.DataFrame, str]:
        """Get most recent intraday data.
        
        Returns:
            Tuple[pd.DataFrame, str]: (DataFrame with data, Status message about data freshness)
        """
        now = datetime.now()
        cache_path = self._get_cache_path(now)
        status_msg = ""
        
        # Removed debug prints
        
        # Check if we have cached data first
        cached_data = None
        if os.path.exists(cache_path):
            cached_data = pd.read_parquet(cache_path)
            if not cached_data.empty:
                data_age = (now - cached_data.index[-1]).total_seconds()
                if data_age < 120:  # Less than 2 minutes old
                    return cached_data.tail(lookback_minutes), "Data is current"
                else:
                    print(f"• Note: Cached data is {data_age/60:.1f} minutes old, fetching fresh data...")
        
        # Try to fetch new data
        df = self._fetch_intraday_data()
        
        if df.empty:
            # Try yesterday's cache if today's doesn't exist or is empty
            yesterday = now - timedelta(days=1)
            yesterday_cache = self._get_cache_path(yesterday)
            
            cache_files = [cache_path]
            if yesterday_cache != cache_path:  # Only add if different from today
                cache_files.append(yesterday_cache)
                
            for cache_file in cache_files:
                if os.path.exists(cache_file):
                    df = pd.read_parquet(cache_file)
                    if not df.empty:
                        data_age = (now - df.index[-1]).total_seconds()
                        status_msg = f"Using cached data from {data_age/60:.1f} minutes ago (API fetch failed)"
                        print(f"• {status_msg}")
                        break
            
            if df.empty:
                status_msg = "No data available - both API fetch and cache failed"
                print(f"• Error: {status_msg}")
        else:
            df.to_parquet(cache_path)
            status_msg = "Successfully fetched fresh data from API"
            
        return df.tail(lookback_minutes), status_msg
        
    def prepare_prediction_data(self, current_data: pd.DataFrame) -> Tuple[pd.DataFrame, pd.Series]:
        """Prepare features and targets for 15-minute prediction."""
        df = current_data.copy()
        
        # Create 15-minute forward target
        df['Future_Close'] = df['Close'].shift(-15)  # 15 one-minute bars ahead
        df['Target'] = (df['Future_Close'] > df['Close']).astype(int)
        
        # Add time-based features
        df['Hour'] = df.index.hour
        df['Minute'] = df.index.minute
        df['Is_Morning'] = (df['Hour'] < 12).astype(int)
        
        # Remove rows where we don't have future data
        df = df.dropna(subset=['Target'])
        
        # Drop partial columns that are now in technical features
        for col in ['Price_Change', 'Volume_Change']:
            if col in df.columns:
                del df[col]
        
        return df
        
    def update_data(self) -> Tuple[pd.DataFrame, str]:
        """Update data with latest market information."""
        latest_data, status = self.get_latest_data()
        if not latest_data.empty:
            current_time = datetime.now()
            cache_path = self._get_cache_path(current_time)
            latest_data.to_parquet(cache_path)
        return latest_data, status

    def calculate_rsi(self, data: pd.DataFrame, periods: int = 14) -> pd.Series:
        """Calculate Relative Strength Index."""
        delta = data['Close'].diff()
        gain = (delta.where(delta > 0, 0)).rolling(window=periods).mean()
        loss = (-delta.where(delta < 0, 0)).rolling(window=periods).mean()
        rs = gain / loss
        return 100 - (100 / (1 + rs))

    def calculate_macd(self, data: pd.DataFrame, 
                      fast_period: int = 12, 
                      slow_period: int = 26,
                      signal_period: int = 9) -> pd.Series:
        """Calculate MACD (Moving Average Convergence Divergence)."""
        exp1 = data['Close'].ewm(span=fast_period, adjust=False).mean()
        exp2 = data['Close'].ewm(span=slow_period, adjust=False).mean()
        macd = exp1 - exp2
        signal = macd.ewm(span=signal_period, adjust=False).mean()
        return macd - signal
