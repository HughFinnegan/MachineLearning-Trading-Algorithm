import yfinance as yf
import pandas as pd
from datetime import datetime, timedelta
import os
import sys
import time
from requests.exceptions import ConnectionError

class DataLoader:
    def __init__(self, symbol="^GSPC", start_date="1990-01-01"):
        """Initialize DataLoader with symbol and start date."""
        self.original_symbol = symbol
        self.symbol = symbol
        self.start_date = pd.Timestamp(start_date).tz_localize(None)  # Make timezone-naive
        self.data = None
        
    def _try_download_with_symbol(self, symbol, start_date, end_date, max_retries=3):
        """Attempt to download data with a specific symbol."""
        for attempt in range(max_retries):
            try:
                print(f"Trying symbol: {symbol} (attempt {attempt + 1}/{max_retries})")
                # Create a new ticker object with auto_adjust enabled
                ticker = yf.Ticker(symbol)
                
                # First try getting history directly from the ticker object
                data = ticker.history(
                    start=start_date,
                    end=end_date,
                    auto_adjust=True,
                    repair=True
                )
                
                # If that fails, try download
                if data.empty:
                    data = yf.download(
                        symbol,
                        start=start_date,
                        end=end_date,
                        progress=False,
                        auto_adjust=True,
                        repair=True
                    )
                if not data.empty:
                    print(f"Successfully downloaded data using symbol: {symbol}")
                    try:
                        data.index = data.index.tz_localize(None)
                    except:
                        pass  # Index might already be timezone-naive
                    return data
            except ConnectionError as e:
                print(f"Connection error with symbol {symbol}: {str(e)}")
                if attempt < max_retries - 1:
                    time.sleep(2 ** attempt)  # Exponential backoff
                    continue
                break
            except Exception as e:
                print(f"Failed with symbol {symbol}: {str(e)}")
                if attempt < max_retries - 1:
                    time.sleep(1)  # Short delay between attempts
                    continue
                break
        return None
        
    def download_data(self, force_download=False):
        """Download or load data for the specified symbol."""
        csv_path = f"{self.symbol.replace('^', '')}.csv"
        
        try:
            if os.path.exists(csv_path) and not force_download:
                print(f"Loading data from {csv_path}")
                self.data = pd.read_csv(csv_path, index_col=0)
                self.data.index = pd.to_datetime(self.data.index).tz_localize(None)  # Ensure timezone-naive
            else:
                print("Attempting to download data...")
                start_date = "1990-01-01"
                end_date = datetime.now().strftime("%Y-%m-%d")
                
                # Try different symbols until one works
                symbols_to_try = [
                    self.symbol,  # Try original symbol first
                    "^GSPC",     # Common S&P 500 symbol
                    ".INX",      # Alternative S&P 500 symbol
                    "SPX",       # Another alternative
                    "SP500"      # Yet another alternative
                ]
                
                self.data = None
                for symbol in symbols_to_try:
                    self.data = self._try_download_with_symbol(symbol, start_date, end_date)
                    if self.data is not None:
                        self.symbol = symbol  # Update to working symbol
                        break
                
                if self.data is None:
                    # Try shorter time period as last resort
                    print("Trying shorter time period...")
                    self.data = self._try_download_with_symbol(self.symbol, "2020-01-01", end_date)
                
                if self.data is None or self.data.empty:
                    raise ValueError(f"No data received for symbol {self.symbol}")
                    
                print(f"Downloaded {len(self.data)} rows of data")
                self.data.to_csv(csv_path)
                print(f"Data saved to {csv_path}")
            
            # Filter data from start_date
            self.data = self.data[self.data.index >= self.start_date].copy()
            print(f"Data filtered from {self.start_date}, {len(self.data)} rows remaining")
            
            if self.data.empty:
                raise ValueError(f"No data available for {self.symbol} after {self.start_date}")
                
            return self.clean_data()
            
        except Exception as e:
            print(f"Error downloading data: {str(e)}\nFull error: {repr(e)}", file=sys.stderr)
            if self.data is None or self.data.empty:
                raise ValueError(f"Failed to load data for {self.symbol}")
            return self.data
    
    def clean_data(self):
        """Clean and prepare the data."""
        try:
            print("Cleaning data...")
            original_len = len(self.data)
            
            if "Dividends" in self.data.columns:
                del self.data["Dividends"]
            if "Stock Splits" in self.data.columns:
                del self.data["Stock Splits"]
            
            required_columns = ['Open', 'High', 'Low', 'Close', 'Volume']
            missing_columns = [col for col in required_columns if col not in self.data.columns]
            if missing_columns:
                raise ValueError(f"Missing required columns: {missing_columns}")
                
            # Create target variable
            self.data["Tomorrow"] = self.data["Close"].shift(-1)
            self.data["Target"] = (self.data["Tomorrow"] > self.data["Close"]).astype(int)
            
            # Drop rows with NaN values
            self.data = self.data.dropna(subset=[col for col in self.data.columns if col != "Tomorrow"])
            
            print(f"Data cleaned: {original_len} -> {len(self.data)} rows")
            return self.data
            
        except Exception as e:
            print(f"Error cleaning data: {str(e)}", file=sys.stderr)
            raise
    
    def get_latest_data(self, days=100):
        """Get the most recent data for prediction."""
        if self.data is None:
            self.download_data()
        
        latest_data = self.data.tail(days)
        print(f"Retrieved {len(latest_data)} days of latest data")
        return latest_data
    
    def update_data(self):
        """Update data with latest market information."""
        if self.data is None:
            return self.download_data()
            
        try:
            latest_date = self.data.index.max()
            today = pd.Timestamp.now().tz_localize(None)  # Make timezone-naive
            
            if latest_date.date() < today.date():
                print(f"Updating data from {latest_date.date()} to {today.date()}")
                ticker = yf.Ticker(self.symbol)
                new_data = ticker.history(start=latest_date + timedelta(days=1))
                
                if not new_data.empty:
                    self.data = pd.concat([self.data, new_data])
                    self.clean_data()
                    csv_path = f"{self.symbol.replace('^', '')}.csv"
                    self.data.to_csv(csv_path)
                    print(f"Data updated with {len(new_data)} new rows")
                else:
                    print("No new data available")
                    
            return self.data
            
        except Exception as e:
            print(f"Error downloading data: {str(e)}", file=sys.stderr)
            return self.data
