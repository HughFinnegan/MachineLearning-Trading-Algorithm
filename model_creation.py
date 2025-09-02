import joblib
import pandas as pd
from utils.data_loader import DataLoader
from utils.technical import generate_technical_features
from utils.validation import tune_random_forest, calculate_feature_importance
from sklearn.model_selection import train_test_split

def create_and_save_features_and_model(
    symbol="^GSPC",
    features_path=None,
    model_path=None,
    predictors_path=None
):
    """Create and save model with enhanced features and tuned hyperparameters."""
    # Use symbol-specific paths if not provided
    if any(path is None for path in [features_path, model_path, predictors_path]):
        symbol_name = symbol.replace('^', '').replace('.', '_')
        features_path = features_path or f"{symbol_name}_features.joblib"
        model_path = model_path or f"{symbol_name}_rf_model.joblib"
        predictors_path = predictors_path or f"{symbol_name}_predictors.joblib"
        
    # Load data
    data_loader = DataLoader(symbol)
    data = data_loader.download_data()
    print(f"Data loaded for {symbol}")

    # Generate technical features
    technical_features = generate_technical_features(data)
    
    # Combine all features
    feature_columns = technical_features.columns.tolist()
    features = technical_features.copy()
    
    # Clean up any NaN values
    features = features.dropna()
    data = data.loc[features.index]  # Align data with features
    
    # Split data for training
    X = features
    y = data['Target']
    
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, shuffle=False
    )
    
    # Tune and train model
    print("Training model with hyperparameter tuning...")
    model, best_params, best_score = tune_random_forest(X_train, y_train)
    print(f"Best parameters: {best_params}")
    print(f"Best cross-validation score: {best_score:.4f}")
    
    # Calculate feature importance
    importance_df = calculate_feature_importance(model, feature_columns)
    print("\nTop 10 most important features:")
    print(importance_df.head(10))
    
    # Save model and features
    joblib.dump(model, model_path)
    joblib.dump(data, features_path)
    joblib.dump(feature_columns, predictors_path)
    print("\nModel, features, and predictors saved.")
    
    return model, data, feature_columns
