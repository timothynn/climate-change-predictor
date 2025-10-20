import numpy as np
import pandas as pd
from sklearn.inspection import permutation_importance
import matplotlib.pyplot as plt
import seaborn as sns
import logging
from typing import Dict, List, Any

logger = logging.getLogger(__name__)

class FeatureImportanceAnalyzer:
    def __init__(self, config: Dict[str, Any]):
        self.config = config
        
    def calculate_permutation_importance(self, model, X: pd.DataFrame, y: pd.Series, 
                                      n_repeats: int = 10, random_state: int = 42) -> pd.DataFrame:
        """Calculate permutation importance"""
        result = permutation_importance(
            model, X, y,
            n_repeats=n_repeats,
            random_state=random_state,
            scoring='neg_mean_squared_error'
        )
        
        importance_df = pd.DataFrame({
            'feature': X.columns,
            'importance_mean': result.importances_mean,
            'importance_std': result.importances_std
        }).sort_values('importance_mean', ascending=False)
        
        logger.info("Permutation importance calculated")
        return importance_df
    
    def plot_feature_importance(self, importance_df: pd.DataFrame, top_n: int = 15, 
                              save_path: str = None):
        """Plot feature importance"""
        plt.figure(figsize=(10, 8))
        
        # Get top N features
        top_features = importance_df.head(top_n)
        
        # Create horizontal bar plot
        y_pos = np.arange(len(top_features))
        
        plt.barh(y_pos, top_features['importance_mean'], xerr=top_features['importance_std'])
        plt.yticks(y_pos, top_features['feature'])
        plt.xlabel('Permutation Importance')
        plt.title(f'Top {top_n} Feature Importance')
        plt.gca().invert_yaxis()
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            logger.info(f"Feature importance plot saved to {save_path}")
        
        plt.show()
