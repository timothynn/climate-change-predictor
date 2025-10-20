import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import mlflow
import logging

from ..data_processing.data_loader import ClimateDataLoader
from ..data_processing.feature_engineering import FeatureEngineer
from ..models.neural_networks import ClimateNeuralNetwork
from ..models.traditional_ml import TraditionalMLModels
from ..evaluation.model_evaluation import ModelEvaluator

logger = logging.getLogger(__name__)

class TrainingPipeline:
    def __init__(self, config: Dict):
        self.config = config
        self.data_loader = ClimateDataLoader(config)
        self.feature_engineer = FeatureEngineer(config)
        self.evaluator = ModelEvaluator(config)
        
    def run_pipeline(self):
        """Execute complete training pipeline"""
        logger.info("Starting training pipeline")
        
        # 1. Load and merge data
        weather_df = self.data_loader.load_weather_data('data/raw/weather_data.csv')
        soil_df = self.data_loader.load_soil_data('data/raw/soil_data.csv')
        yield_df = self.data_loader.load_crop_yield_data('data/raw/crop_yield_data.csv')
        
        merged_df = self.data_loader.merge_datasets(weather_df, soil_df, yield_df)
        
        # 2. Feature engineering
        processed_df = self.feature_engineer.create_temporal_features(merged_df)
        processed_df = self.feature_engineer.create_rolling_features(processed_df)
        processed_df = self.feature_engineer.create_interaction_features(processed_df)
        processed_df = self.feature_engineer.encode_categorical_features(processed_df, fit=True)
        processed_df = self.feature_engineer.scale_features(processed_df, fit=True)
        
        # 3. Prepare features and target
        X = processed_df.drop(columns=[self.config['data']['target_column']])
        y = processed_df[self.config['data']['target_column']]
        
        # Feature selection
        X = self.feature_engineer.select_features(X, y)
        
        # 4. Split data
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, 
            test_size=self.config['evaluation']['test_size'],
            random_state=self.config['evaluation']['random_state']
        )
        
        # 5. Train multiple models
        models = {}
        
        # Neural Network
        nn_model = ClimateNeuralNetwork(self.config)
        nn_model.build_model(X_train.shape[1])
        nn_model.train(X_train, y_train, X_test, y_test)
        models['neural_network'] = nn_model
        
        # Traditional ML models
        traditional_models = TraditionalMLModels(self.config)
        traditional_models.train_all_models(X_train, y_train)
        models.update(traditional_models.get_models())
        
        # 6. Evaluate models
        evaluation_results = {}
        for name, model in models.items():
            if hasattr(model, 'predict'):
                y_pred = model.predict(X_test)
                metrics = self.evaluator.calculate_metrics(y_test, y_pred)
                evaluation_results[name] = metrics
                
                # Log to MLflow
                if hasattr(model, 'log_to_mlflow'):
                    model.log_to_mlflow(f"{name}_run")
        
        # 7. Save best model
        best_model_name = min(evaluation_results, 
                            key=lambda x: evaluation_results[x]['mse'])
        best_model = models[best_model_name]
        
        if hasattr(best_model, 'save_model'):
            best_model.save_model(f"models/trained_models/{best_model_name}.h5")
        
        logger.info("Training pipeline completed successfully")
        return evaluation_results, best_model_name
