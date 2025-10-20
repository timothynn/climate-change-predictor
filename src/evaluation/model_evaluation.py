import numpy as np
import pandas as pd
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from scipy import stats
import logging
from typing import Dict, Tuple, Any

logger = logging.getLogger(__name__)

class ModelEvaluator:
    def __init__(self, config: Dict[str, Any]):
        self.config = config
        self.metrics = {}
        
    def calculate_metrics(self, y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
        """Calculate regression metrics"""
        metrics = {
            'mse': mean_squared_error(y_true, y_pred),
            'rmse': np.sqrt(mean_squared_error(y_true, y_pred)),
            'mae': mean_absolute_error(y_true, y_pred),
            'r2': r2_score(y_true, y_pred),
            'mape': self._mean_absolute_percentage_error(y_true, y_pred),
            'explained_variance': self._explained_variance_score(y_true, y_pred)
        }
        
        # Additional statistical metrics
        residuals = y_true - y_pred
        metrics['residual_mean'] = np.mean(residuals)
        metrics['residual_std'] = np.std(residuals)
        
        logger.info("Model metrics calculated")
        return metrics
    
    def _mean_absolute_percentage_error(self, y_true: np.ndarray, y_pred: np.ndarray) -> float:
        """Calculate MAPE, handling zero values"""
        # Avoid division by zero
        y_true_non_zero = np.where(y_true == 0, np.finfo(float).eps, y_true)
        return np.mean(np.abs((y_true - y_pred) / y_true_non_zero)) * 100
    
    def _explained_variance_score(self, y_true: np.ndarray, y_pred: np.ndarray) -> float:
        """Calculate explained variance score"""
        return 1 - np.var(y_true - y_pred) / np.var(y_true)
    
    def cross_validate_model(self, model, X: pd.DataFrame, y: pd.Series, cv: int = 5) -> Dict[str, Any]:
        """Perform cross-validation"""
        from sklearn.model_selection import cross_val_score
        
        cv_scores = {}
        for metric in ['neg_mean_squared_error', 'neg_mean_absolute_error', 'r2']:
            scores = cross_val_score(model, X, y, cv=cv, scoring=metric)
            if 'neg' in metric:
                scores = -scores
                key = metric[4:]  # Remove 'neg_' prefix
            else:
                key = metric
            
            cv_scores[key] = {
                'mean': np.mean(scores),
                'std': np.std(scores),
                'scores': scores.tolist()
            }
        
        return cv_scores
    
    def residual_analysis(self, y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, Any]:
        """Perform residual analysis"""
        residuals = y_true - y_pred
        
        analysis = {
            'residuals_mean': np.mean(residuals),
            'residuals_std': np.std(residuals),
            'residuals_skewness': stats.skew(residuals),
            'residuals_kurtosis': stats.kurtosis(residuals),
            'shapiro_pvalue': stats.shapiro(residuals)[1],
            'residuals_normality': stats.shapiro(residuals)[1] > 0.05
        }
        
        return analysis
