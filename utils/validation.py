from sklearn.model_selection import GridSearchCV
from sklearn.metrics import precision_score, confusion_matrix, make_scorer
import numpy as np
import pandas as pd

def tune_random_forest(X, y, cv=5):
    """Tune RandomForest hyperparameters using GridSearchCV."""
    from sklearn.ensemble import RandomForestClassifier
    
    param_grid = {
        'n_estimators': [100, 200, 300],  # Multiple values for more thorough search
        'min_samples_split': [25, 50],
        'max_features': ['sqrt'],  # Only use 'sqrt' as it's most reliable for classification
        'max_depth': [None]  # None typically performs best for financial data
    }
    
    rf = RandomForestClassifier(random_state=1)
    grid_search = GridSearchCV(
        estimator=rf,
        param_grid=param_grid,
        cv=cv,
        scoring=make_scorer(precision_score, zero_division=0),
        n_jobs=-1,
        verbose=1
    )
    
    grid_search.fit(X, y)
    return grid_search.best_estimator_, grid_search.best_params_, grid_search.best_score_

def evaluate_predictions(y_true, y_pred, probas=None):
    """Evaluate model predictions with multiple metrics."""
    results = {
        'precision': precision_score(y_true, y_pred, zero_division=0),
        'confusion_matrix': confusion_matrix(y_true, y_pred)
    }
    
    if probas is not None:
        # Calculate prediction confidence
        confidence = np.max(probas, axis=1)
        results['avg_confidence'] = np.mean(confidence)
        results['confidence_correct'] = np.mean(confidence[y_true == y_pred])
        results['confidence_incorrect'] = np.mean(confidence[y_true != y_pred])
    
    return results

def calculate_feature_importance(model, feature_names):
    """Calculate and sort feature importances."""
    importances = model.feature_importances_
    indices = np.argsort(importances)[::-1]
    
    return pd.DataFrame({
        'feature': [feature_names[i] for i in indices],
        'importance': importances[indices]
    })
