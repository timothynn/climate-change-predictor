import numpy as np
import pandas as pd
from sklearn.model_selection import KFold, TimeSeriesSplit
from sklearn.metrics import mean_squared_error
import logging
from typing import Dict, Any, List

logger = logging.getLogger(__name__)

class CrossValidation:
    def __init__(self, config: Dict[str, Any]):
        self.config = config
        
    def perform_kfold_cv(self, model, X: pd.DataFrame, y: pd.Series, 
                        n_splits: int = 5, shuffle: bool = True) -> Dict[str, Any]:
        """Perform K-Fold Cross Validation"""
        kf = KFold(n_splits=n_splits, shuffle=shuffle, 
                  random_state=self.config['evaluation']['random_state'])
        
        train_scores = []
        val_scores = []
        
        for train_idx, val_idx in kf.split(X):
            X_train, X_val = X.iloc[train_idx], X.iloc[val_idx]
            y_train, y_val = y.iloc[train_idx], y.iloc[val_idx]
            
            # Train model
            model.fit(X_train, y_train)
            
            # Predictions
            y_train_pred = model.predict(X_train)
            y_val_pred = model.predict(X_val)
            
            # Scores
            train_scores.append(mean_squared_error(y_train, y_train_pred))
            val_scores.append(mean_squared_error(y_val, y_val_pred))
        
        results = {
            'train_scores': train_scores,
            'val_scores': val_scores,
            'train_mean': np.mean(train_scores),
            'train_std': np.std(train_scores),
            'val_mean': np.mean(val_scores),
            'val_std': np.std(val_scores)
        }
        
        logger.info(f"K-Fold CV completed: Train MSE = {results['train_mean']:.4f}, "
                   f"Val MSE = {results['val_mean']:.4f}")
        
        return results
