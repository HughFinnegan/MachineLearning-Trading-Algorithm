def get_data_from_wiki(only_symbols=False):
    import pandas as pd

    url = "https://en.wikipedia.org/wiki/List_of_S%26P_500_companies"

    # Read all tables from the page
    tables = pd.read_html(url)
    # The first table contains the S&P 500 companies
    sp500_table = tables[0]

    # Select relevant columns: Symbol (ticker), Security (company), and GICS Sector (category)
    sp500_companies = sp500_table[["Symbol", "GICS Sector", "GICS Sub-Industry"]]
    return sp500_companies


def download_sp500_data(data_path="data"):
    import yfinance as yf
    import pandas as pd
    import os
    sp500_companies = get_data_from_wiki()

    # Download historical data for each S&P 500 company
    for _, companie in sp500_companies.iterrows():
        ticker = companie["Symbol"]
        print(f"Downloading data for {ticker}...")
        try:
            ticker_data = yf.Ticker(ticker)
            ticker_history = ticker_data.history(period="max")
            del ticker_history["Dividends"]
            del ticker_history["Stock Splits"]
            ticker_history["GICS Sector"] = companie["GICS Sector"]
            ticker_history["GICS Sub-Industry"] = companie["GICS Sub-Industry"]
            # Save to CSV file named after the ticker
            file_path = os.path.join(data_path, f"{ticker}.csv")
            ticker_history.to_csv(file_path)
        except Exception as e:
            print(f"Failed to download data for {ticker}: {e}")
    
    # Download S&P 500 index data
    ticker = "^GSPC"
    print(f"Downloading data for {ticker}...")
    try:
        ticker_data = yf.Ticker(ticker)
        ticker_history = ticker_data.history(period="max")
        del ticker_history["Dividends"]
        del ticker_history["Stock Splits"]
        file_path = os.path.join(data_path, f"{ticker}.csv")
        ticker_history.to_csv(file_path)
    except Exception as e:
        print(f"Failed to download data for {ticker}: {e}")



def load_sp500_data(data_path="data"):
    import pandas as pd
    import os
    import time
    import dotenv

    new_predictors = []
    horizons = [2, 5, 60, 250, 1000]
    all_data = []
    category_dict = {}
    subcategory_dict = {}
    dotenv.load_dotenv()
    refresh_interval = int(os.getenv("UPDATE_FREQUENCY", 24 * 60 * 60))  # Default to 1 day if not set

    # Download S&P 500 data if needed
    if not (os.path.exists(data_path) and (time.time() - os.path.getmtime(data_path) < refresh_interval)):
        download_sp500_data()

    # Load S&P 500 data from CSV files
    for file in os.listdir(data_path):
        if file.endswith(".csv"):
            ticker = file.replace(".csv", "")
            file_path = os.path.join(data_path, file)
            df = pd.read_csv(file_path, index_col=0)
            df.index = pd.to_datetime(df.index, utc=True)
            df = df.add_prefix(f"{ticker}_")
            # Only extract category if columns exist
            cat_col = f"{ticker}_GICS Sector"
            subcat_col = f"{ticker}_GICS Sub-Industry"
            if cat_col in df.columns and subcat_col in df.columns:
                category_dict[ticker] = df[cat_col].iloc[0]
                subcategory_dict[ticker] = df[subcat_col].iloc[0]
                df = df.drop(columns=[cat_col, subcat_col])
            df[f"{ticker}_Tomorrow"] = df[f"{ticker}_Close"].shift(-1)
            df[f"{ticker}_Target"] = (df[f"{ticker}_Tomorrow"] > df[f"{ticker}_Close"]).astype(int)
            for horizon in horizons:
                # Only use numeric columns for rolling calculations
                rolling_averages = df[[f"{ticker}_Close"]].rolling(horizon).mean()
                ratio_column = f"{ticker}_Close_Ratio_{horizon}"
                df[ratio_column] = df[f"{ticker}_Close"] / rolling_averages[f"{ticker}_Close"]

                rolling_trend = df[[f"{ticker}_Target"]].shift(1).rolling(horizon).sum()
                trend_column = f"{ticker}_Trend_{horizon}"
                df[trend_column] = rolling_trend[f"{ticker}_Target"]

                new_predictors += [ratio_column, trend_column]
            all_data.append(df)

    # Concatenate along columns (axis=1) using the index (date)
    combined_df = pd.concat(all_data, axis=1)

    # Filter out rows with all NaN values
    combined_df = combined_df.dropna(how='all')

    # Keep only dates after 1990-01-01
    combined_df = combined_df[combined_df.index >= pd.Timestamp('2010-01-01', tz='UTC')]

    # Create static features DataFrame for categories and subcategories
    static_features = pd.DataFrame({
        "GICS Sector": category_dict,
        "GICS Sub-Industry": subcategory_dict
    })

    # One-hot encode the static features
    static_features_encoded = pd.get_dummies(static_features)

    return combined_df, new_predictors, static_features_encoded