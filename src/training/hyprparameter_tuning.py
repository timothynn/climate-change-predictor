from sklearn.model_selection import GridSearchCV, RandomizedSearchCV
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
import numpy as np
import logging
from typing import Dict, Any

logger = logging.getLogger(__name__)

class HyperparameterTuner:
    def __init__(self, config: Dict[str, Any]):
        self.config = config
        self.best_params = {}
        
    def tune_random_forest(self, X_train, y_train, cv: int = 5):
        """Tune Random Forest hyperparameters"""
        param_grid = {
            'n_estimators': [100, 200, 300],
            'max_depth': [10, 20, 30, None],
            'min_samples_split': [2, 5, 10],
            'min_samples_leaf': [1, 2, 4],
            'max_features': ['auto', 'sqrt']
        }
        
        rf = RandomForestRegressor(random_state=self.config['evaluation']['random_state'])
        
        grid_search = GridSearchCV(
            rf, param_grid, cv=cv, scoring='neg_mean_squared_error',
            n_jobs=-1, verbose=1
        )
        
        grid_search.fit(X_train, y_train)
        
        self.best_params['random_forest'] = grid_search.best_params_
        logger.info(f"Random Forest best params: {grid_search.best_params_}")
        
        return grid_search.best_estimator_
    
    def tune_ridge_regression(self, X_train, y_train, cv: int = 5):
        """Tune Ridge Regression hyperparameters"""
        param_grid = {
            'alpha': np.logspace(-3, 3, 10)
        }
        
        ridge = Ridge()
        
        grid_search = GridSearchCV(
            ridge, param_grid, cv=cv, scoring='neg_mean_squared_error',
            n_jobs=-1, verbose=1
        )
        
        grid_search.fit(X_train, y_train)
        
        self.best_params['ridge'] = grid_search.best_params_
        logger.info(f"Ridge best params: {grid_search.best_params_}")
        
        return grid_search.best_estimator_
