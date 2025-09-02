import sys
import os
import argparse
from intraday_prediction import IntraDayPredictor

def main():
    # Parse command line arguments
    parser = argparse.ArgumentParser(description="Intraday Stock Prediction")
    parser.add_argument("--symbol", default="AAPL", help="Stock symbol (e.g., AAPL, MSFT, GOOGL)")
    parser.add_argument("--api-key", default="IEYMF07DQ93SDD2V", help="Alpha Vantage API key")
    parser.add_argument("--continuous", action="store_true", help="Run predictions continuously")
    args = parser.parse_args()
    
    print(f"Starting intraday prediction for {args.symbol}...")
    print("Press Ctrl+C to stop")
    print("-" * 50)
    
    try:
        predictor = IntraDayPredictor(args.symbol, args.api_key)
        predictor.train_model()  # Initial training
        
        if args.continuous:
            while True:
                predictor.predict_next_15min()
                print("\nWaiting for next prediction...")
                print("Note: Data will be fetched from cache if less than 2 minutes old")
                sys.stdout.flush()
                time.sleep(60)  # Wait 60 seconds before next prediction
        else:
            predictor.predict_next_15min()
            
    except KeyboardInterrupt:
        print("\nPrediction stopped by user")
    except Exception as e:
        print(f"Error: {str(e)}")
        sys.exit(1)

if __name__ == "__main__":
    import time
    main()
