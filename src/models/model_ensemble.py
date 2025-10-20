import numpy as np
import pandas as pd
from sklearn.ensemble import VotingRegressor, StackingRegressor
from sklearn.model_selection import cross_val_score
import logging
from typing import Dict, List, Any

logger = logging.getLogger(__name__)

class ModelEnsemble:
    def __init__(self, config: Dict[str, Any]):
        self.config = config
        self.ensemble_models = {}
        self.base_models = {}
        
    def create_voting_ensemble(self, models: Dict[str, Any], weights: List[float] = None):
        """Create voting ensemble from base models"""
        if weights is None:
            weights = [1] * len(models)
        
        voting_regressor = VotingRegressor(
            estimators=list(models.items()),
            weights=weights
        )
        
        self.ensemble_models['voting'] = voting_regressor
        logger.info("Voting ensemble created")
        return voting_regressor
    
    def create_stacking_ensemble(self, models: Dict[str, Any], meta_model: Any = None):
        """Create stacking ensemble from base models"""
        if meta_model is None:
            from sklearn.linear_model import LinearRegression
            meta_model = LinearRegression()
        
        stacking_regressor = StackingRegressor(
            estimators=list(models.items()),
            final_estimator=meta_model,
            cv=5
        )
        
        self.ensemble_models['stacking'] = stacking_regressor
        logger.info("Stacking ensemble created")
        return stacking_regressor
    
    def evaluate_ensemble(self, ensemble_name: str, X: pd.DataFrame, y: pd.Series, cv: int = 5):
        """Evaluate ensemble model using cross-validation"""
        if ensemble_name not in self.ensemble_models:
            raise ValueError(f"Ensemble {ensemble_name} not found")
        
        ensemble = self.ensemble_models[ensemble_name]
        scores = cross_val_score(ensemble, X, y, cv=cv, scoring='neg_mean_squared_error')
        
        return {
            'mean_mse': -scores.mean(),
            'std_mse': scores.std(),
            'scores': -scores
        }
    
    def train_ensemble(self, ensemble_name: str, X_train: pd.DataFrame, y_train: pd.Series):
        """Train specified ensemble model"""
        if ensemble_name not in self.ensemble_models:
            raise ValueError(f"Ensemble {ensemble_name} not found")
        
        self.ensemble_models[ensemble_name].fit(X_train, y_train)
        logger.info(f"Ensemble {ensemble_name} trained")
    
    def predict_ensemble(self, ensemble_name: str, X: pd.DataFrame):
        """Make predictions using specified ensemble"""
        if ensemble_name not in self.ensemble_models:
            raise ValueError(f"Ensemble {ensemble_name} not found")
        
        return self.ensemble_models[ensemble_name].predict(X)
