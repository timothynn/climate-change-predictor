from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.svm import SVR
from xgboost import XGBRegressor
from lightgbm import LGBMRegressor
import pandas as pd
import numpy as np
import joblib
import logging
from typing import Dict, Any

logger = logging.getLogger(__name__)

class TraditionalMLModels:
    def __init__(self, config: Dict[str, Any]):
        self.config = config
        self.models = {}
        self.trained_models = {}
        
    def initialize_models(self):
        """Initialize traditional ML models"""
        model_config = self.config['models']
        
        self.models = {
            'random_forest': RandomForestRegressor(
                n_estimators=model_config['random_forest']['n_estimators'],
                max_depth=model_config['random_forest']['max_depth'],
                random_state=self.config['evaluation']['random_state']
            ),
            'gradient_boosting': GradientBoostingRegressor(
                n_estimators=model_config['gradient_boosting']['n_estimators'],
                learning_rate=model_config['gradient_boosting']['learning_rate'],
                max_depth=model_config['gradient_boosting']['max_depth'],
                random_state=self.config['evaluation']['random_state']
            ),
            'xgboost': XGBRegressor(
                n_estimators=100,
                learning_rate=0.1,
                random_state=self.config['evaluation']['random_state']
            ),
            'lightgbm': LGBMRegressor(
                n_estimators=100,
                learning_rate=0.1,
                random_state=self.config['evaluation']['random_state']
            ),
            'linear_regression': LinearRegression(),
            'ridge': Ridge(alpha=1.0),
            'lasso': Lasso(alpha=1.0),
            'svr': SVR(kernel='rbf', C=1.0)
        }
        
        logger.info("Traditional ML models initialized")
    
    def train_all_models(self, X_train: pd.DataFrame, y_train: pd.Series):
        """Train all traditional ML models"""
        self.initialize_models()
        
        for name, model in self.models.items():
            logger.info(f"Training {name}...")
            model.fit(X_train, y_train)
            self.trained_models[name] = model
            logger.info(f"{name} training completed")
    
    def predict(self, X: pd.DataFrame, model_name: str = None):
        """Make predictions using specified model or all models"""
        if model_name:
            if model_name in self.trained_models:
                return self.trained_models[model_name].predict(X)
            else:
                raise ValueError(f"Model {model_name} not found")
        else:
            predictions = {}
            for name, model in self.trained_models.items():
                predictions[name] = model.predict(X)
            return predictions
    
    def get_models(self) -> Dict[str, Any]:
        """Get all trained models"""
        return self.trained_models
    
    def save_models(self, directory: str):
        """Save all trained models"""
        import os
        os.makedirs(directory, exist_ok=True)
        
        for name, model in self.trained_models.items():
            filepath = f"{directory}/{name}.joblib"
            joblib.dump(model, filepath)
            logger.info(f"Model {name} saved to {filepath}")
    
    def load_models(self, directory: str):
        """Load trained models"""
        for name in self.models.keys():
            filepath = f"{directory}/{name}.joblib"
            try:
                self.trained_models[name] = joblib.load(filepath)
                logger.info(f"Model {name} loaded from {filepath}")
            except FileNotFoundError:
                logger.warning(f"Model file not found: {filepath}")
