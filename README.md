# Stock Market Prediction Algorithm

A machine learning-based application for predicting intraday market movements using technical indicators and real-time data. The system analyzes market patterns and provides 15-minute price movement predictions with confidence levels.

## Features

- Real-time market data integration via Alpha Vantage API
- 15-minute intraday price movement predictions
- Advanced technical analysis including:
  - RSI (Relative Strength Index)
  - MACD (Moving Average Convergence Divergence)
  - Bollinger Bands
  - Volume analysis
- Machine learning model with automatic retraining
- Web interface with live updates and prediction visualization
- Intelligent data caching system
- Real-time terminal output for monitoring predictions
- Comprehensive prediction reports with confidence levels

## Technology Stack

- Python 3.x
- Flask (Web Framework)
- Flask-SocketIO (Real-time updates)
- scikit-learn (Machine Learning)
- pandas (Data Processing)
- numpy (Numerical Operations)
- yfinance (Market Data)
- matplotlib (Visualization)
- Technical Analysis Libraries

## Installation

1. Clone the repository:
```bash
git clone https://github.com/t-hfinnegan_microsoft/stock_prediction_algorithm
cd stock_prediction_algorithm
```

2. Install required packages:
```bash
pip install -r requirements.txt
```

3. Create a .env file in the project root and add your Alpha Vantage API key:
```env
ALPHA_VANTAGE_API_KEY=your_api_key_here
```

## Project Structure

```
stock_prediction_algorithm/
├── server.py                 # Main Flask application server
├── intraday_prediction.py    # Core prediction logic
├── market_prediction.py      # Market analysis components
├── model_creation.py         # Model training and validation
├── requirements.txt          # Project dependencies
├── data_cache/              # Cached market data
│   └── intraday/            # Intraday data cache
├── templates/               # Web interface templates
│   ├── index.html           # Main page
│   ├── loading.html         # Loading screen
│   └── result.html         # Prediction results
└── utils/                  # Utility modules
    ├── alpha_vantage_loader.py  # Data fetching
    ├── data_loader.py       # Data processing
    ├── technical.py         # Technical indicators
    └── validation.py        # Model validation
```

## Usage

1. Start the server:
```bash
python server.py
```

2. Access the web interface at `http://127.0.0.1:5000/`

3. Enter a stock symbol (e.g., AAPL, MSFT) or forex pair (e.g., EURUSD)

4. View real-time predictions and analysis:
   - Price movement direction (UP/DOWN)
   - Confidence level
   - Technical indicators
   - Key factors influencing the prediction

## Prediction Features

The algorithm considers multiple factors for predictions:

- Technical Indicators (RSI, MACD, Bollinger Bands)
- Price patterns and trends
- Volume analysis
- Time-based patterns
- Market volatility metrics

## Model Details

- Algorithm: Random Forest Classifier
- Training: Automated retraining with latest market data
- Feature Importance: Real-time analysis of influential factors
- Validation: Continuous performance monitoring
- Confidence Thresholds: Customized for intraday trading

## Data Caching

The system implements intelligent data caching to:
- Minimize API calls
- Optimize performance
- Maintain data freshness
- Handle high-frequency predictions

## Disclaimers

- This tool is for educational and research purposes only
- Predictions are based on technical analysis and historical patterns
- Past performance does not guarantee future results
- Market conditions can change rapidly
- This is not financial advice
- Always perform your own research and risk assessment

## API Key Setup

1. Get an API key from [Alpha Vantage](https://www.alphavantage.co/support/#api-key)
2. Add the key to your .env file
3. The system will automatically use the key for data fetching

## Development

To contribute or modify:

1. Fork the repository
2. Create a feature branch
3. Implement changes
4. Add appropriate tests
5. Submit a pull request

## Testing

Run the test suite:
```bash
python test_intraday.py
```

This will verify:
- Prediction accuracy
- Data loading functionality
- Technical indicator calculations
- Model performance metrics
