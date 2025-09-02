import pandas as pd
import numpy as np
from typing import Tuple

def calculate_ema(data: pd.Series, period: int) -> pd.Series:
    """Calculate Exponential Moving Average."""
    return data.ewm(span=period, adjust=False).mean()

def calculate_macd(data: pd.DataFrame, fast: int = 12, slow: int = 26, signal: int = 9) -> Tuple[pd.Series, pd.Series, pd.Series]:
    """Calculate MACD, Signal line, and MACD histogram."""
    fast_ema = calculate_ema(data['Close'], fast)
    slow_ema = calculate_ema(data['Close'], slow)
    macd_line = fast_ema - slow_ema
    signal_line = calculate_ema(macd_line, signal)
    histogram = macd_line - signal_line
    return macd_line, signal_line, histogram

def calculate_bollinger_bands(data: pd.DataFrame, window: int = 20, num_std: float = 2) -> Tuple[pd.Series, pd.Series, pd.Series]:
    """Calculate Bollinger Bands."""
    ma = data['Close'].rolling(window=window).mean()
    std = data['Close'].rolling(window=window).std()
    upper_band = ma + (std * num_std)
    lower_band = ma - (std * num_std)
    return upper_band, lower_band, upper_band - lower_band  # Returns upper, lower, and bandwidth

def calculate_volume_metrics(data: pd.DataFrame, window: int = 20) -> Tuple[pd.Series, pd.Series]:
    """Calculate volume-based metrics."""
    volume_ma = data['Volume'].rolling(window=window).mean()
    volume_ratio = data['Volume'] / volume_ma
    return volume_ratio, data['Volume'].pct_change()

def calculate_rsi(data, periods=14):
    """Calculate RSI technical indicator."""
    delta = data['Close'].diff()
    gain = (delta.where(delta > 0, 0)).rolling(window=periods).mean()
    loss = (-delta.where(delta < 0, 0)).rolling(window=periods).mean()
    rs = gain / loss
    return 100 - (100 / (1 + rs))

def calculate_volatility(data, window=20):
    """Calculate rolling volatility."""
    return data['Close'].pct_change().rolling(window=window).std()

def calculate_trend_strength(data, window=20):
    """Calculate trend strength using moving average."""
    ma = data['Close'].rolling(window=window).mean()
    return (data['Close'] - ma) / ma

def generate_technical_features(data):
    """Generate all technical indicators as features."""
    features = pd.DataFrame(index=data.index)
    
    # RSI for different timeframes
    for period in [7, 14, 28]:
        features[f'RSI_{period}'] = calculate_rsi(data, period)
    
    # Volatility
    features['Volatility_20'] = calculate_volatility(data, 20)
    
    # Trend Strength
    features['Trend_Strength'] = calculate_trend_strength(data, 20)
    
    # Price relative to moving averages (SMA and EMA)
    for window in [5, 10, 20, 50]:
        sma = data['Close'].rolling(window=window).mean()
        ema = calculate_ema(data['Close'], window)
        features[f'Price_to_SMA_{window}'] = data['Close'] / sma
        features[f'Price_to_EMA_{window}'] = data['Close'] / ema
    
    # MACD
    macd_line, signal_line, histogram = calculate_macd(data)
    features['MACD_Line'] = macd_line
    features['MACD_Signal'] = signal_line
    features['MACD_Hist'] = histogram
    
    # Bollinger Bands
    upper_band, lower_band, bandwidth = calculate_bollinger_bands(data)
    features['BB_Upper'] = upper_band
    features['BB_Lower'] = lower_band
    features['BB_Width'] = bandwidth
    features['BB_Position'] = (data['Close'] - lower_band) / (upper_band - lower_band)
    
    # Volume metrics
    volume_ratio, volume_change = calculate_volume_metrics(data)
    features['Volume_Ratio'] = volume_ratio
    features['Volume_Change'] = volume_change
    
    # Momentum
    features['Momentum'] = data['Close'].pct_change(periods=10)
    
    return features.fillna(0)  # Fill NaN values with 0 for initial periods
