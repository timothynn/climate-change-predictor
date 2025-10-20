import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Dropout, BatchNormalization
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau
from tensorflow.keras.regularizers import l2
import mlflow
import logging

logger = logging.getLogger(__name__)

class ClimateNeuralNetwork:
    def __init__(self, config: Dict):
        self.config = config
        self.model = None
        self.history = None
        
    def build_model(self, input_dim: int) -> Sequential:
        """Build neural network architecture"""
        model_config = self.config['models']['neural_network']
        
        model = Sequential()
        
        # Input layer
        model.add(Dense(
            model_config['hidden_layers'][0],
            input_dim=input_dim,
            activation=model_config['activation'],
            kernel_regularizer=l2(0.001)
        ))
        model.add(BatchNormalization())
        model.add(Dropout(0.2))
        
        # Hidden layers
        for units in model_config['hidden_layers'][1:]:
            model.add(Dense(
                units,
                activation=model_config['activation'],
                kernel_regularizer=l2(0.001)
            ))
            model.add(BatchNormalization())
            model.add(Dropout(0.2))
        
        # Output layer
        model.add(Dense(1, activation=model_config['output_activation']))
        
        # Compile model
        optimizer = Adam(learning_rate=model_config['learning_rate'])
        model.compile(
            optimizer=optimizer,
            loss=model_config['loss'],
            metrics=['mae', 'mse']
        )
        
        self.model = model
        logger.info("Neural network model built successfully")
        return model
    
    def train(self, X_train, y_train, X_val, y_val):
        """Train the neural network"""
        callbacks = []
        
        # Early stopping
        if self.config['models']['neural_network']['early_stopping']:
            early_stopping = EarlyStopping(
                monitor='val_loss',
                patience=self.config['models']['neural_network']['patience'],
                restore_best_weights=True
            )
            callbacks.append(early_stopping)
        
        # Learning rate reduction
        reduce_lr = ReduceLROnPlateau(
            monitor='val_loss',
            factor=0.2,
            patience=5,
            min_lr=1e-7
        )
        callbacks.append(reduce_lr)
        
        # Train model
        self.history = self.model.fit(
            X_train, y_train,
            validation_data=(X_val, y_val),
            epochs=self.config['models']['neural_network']['epochs'],
            batch_size=self.config['models']['neural_network']['batch_size'],
            callbacks=callbacks,
            verbose=1
        )
        
        logger.info("Neural network training completed")
        return self.history
    
    def predict(self, X):
        """Make predictions"""
        return self.model.predict(X)
    
    def save_model(self, filepath: str):
        """Save trained model"""
        self.model.save(filepath)
        logger.info(f"Model saved to {filepath}")
    
    def log_to_mlflow(self, run_name: str):
        """Log model and metrics to MLflow"""
        with mlflow.start_run(run_name=run_name):
            # Log parameters
            mlflow.log_params(self.config['models']['neural_network'])
            
            # Log metrics from training history
            if self.history:
                final_metrics = {
                    'final_train_loss': self.history.history['loss'][-1],
                    'final_val_loss': self.history.history['val_loss'][-1],
                    'final_train_mae': self.history.history['mae'][-1],
                    'final_val_mae': self.history.history['val_mae'][-1]
                }
                mlflow.log_metrics(final_metrics)
            
            # Log model
            mlflow.keras.log_model(self.model, "model")
