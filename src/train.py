"""
Training Module for Predictive Maintenance
===========================================
Implements dual-stage modeling pipeline:
- Stage 1: Binary classification (Will machine fail?)
- Stage 2: Multi-class classification (What type of failure?)
"""

import os
import sys
import json
import logging
import pickle
from datetime import datetime
from typing import Dict, Tuple, Optional, Any
import warnings

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, average_precision_score
)
import xgboost as xgb
from xgboost import XGBClassifier

# Add project root to path
project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, project_root)

from src.data_processing import DataProcessor
from src.feature_engineering import FeatureEngineer, create_features

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

# Suppress warnings
warnings.filterwarnings('ignore')


class DualStageTrainer:
    """
    Industrial-grade dual-stage training pipeline.
    
    Stage 1 (Binary): Predicts if machine will fail
    - Optimized for high recall (minimize false negatives)
    - Uses scale_pos_weight for imbalance handling
    
    Stage 2 (Multiclass): Predicts failure type
    - Only trained on failure cases
    - Helps maintenance team prepare correct response
    """
    
    def __init__(
        self,
        data_path: str,
        model_dir: str,
        random_state: int = 42,
        threshold: float = 0.3  # Lower threshold for high recall
    ):
        """
        Initialize trainer.
        
        Args:
            data_path: Path to CSV data
            model_dir: Directory to save models
            random_state: Random seed
            threshold: Classification threshold for Stage 1
        """
        self.data_path = data_path
        self.model_dir = model_dir
        self.random_state = random_state
        self.threshold = threshold
        
        # Initialize components
        self.processor = DataProcessor(data_path)
        self.feature_engineer = FeatureEngineer()
        
        # Models
        self.stage1_model: Optional[XGBClassifier] = None
        self.stage2_model: Optional[XGBClassifier] = None
        
        # Training artifacts
        self.feature_columns: list = []
        self.class_weights: Dict = {}
        self.training_history: Dict = {}
        self.label_mapping: Dict = {}
        
        # Create model directory
        os.makedirs(model_dir, exist_ok=True)
    
    def prepare_data(self) -> Dict[str, Tuple]:
        """
        Prepare data for training with feature engineering.
        
        Returns:
            Dictionary with train/val/test splits
        """
        logger.info("Preparing data...")
        
        # Load and preprocess
        self.processor.load_data()
        self.processor.preprocess()
        
        # Get class weights for imbalance handling
        self.class_weights = self.processor.calculate_class_weights()
        
        # Get feature matrix
        X, y_binary, y_multiclass = self.processor.get_feature_matrix()
        
        # Add original columns for feature engineering
        for col in ['Air_temperature_K', 'Process_temperature_K']:
            X[col] = self.processor.processed_data[col].values
        
        # Apply feature engineering
        logger.info("Applying feature engineering...")
        X_engineered = self.feature_engineer.create_all_features(
            X, include_polynomial=True
        )
        
        # Store feature columns (excluding original temperature columns used for engineering)
        self.feature_columns = [c for c in X_engineered.columns 
                               if c not in ['Air_temperature_K', 'Process_temperature_K']]
        
        # Split data
        splits = self._split_data(
            X_engineered[self.feature_columns], 
            y_binary, 
            y_multiclass
        )
        
        # Store label mapping
        self.label_mapping = dict(zip(
            range(len(self.processor.label_encoders['Failure_Type'].classes_)),
            self.processor.label_encoders['Failure_Type'].classes_
        ))
        
        return splits
    
    def _split_data(
        self, 
        X: pd.DataFrame, 
        y_binary: pd.Series, 
        y_multiclass: pd.Series,
        test_size: float = 0.2,
        val_size: float = 0.1
    ) -> Dict[str, Tuple]:
        """Split data into train/val/test sets."""
        from sklearn.model_selection import train_test_split
        
        # First split
        X_trainval, X_test, y_bin_trainval, y_bin_test, y_multi_trainval, y_multi_test = \
            train_test_split(
                X, y_binary, y_multiclass,
                test_size=test_size,
                random_state=self.random_state,
                stratify=y_binary
            )
        
        # Second split
        val_ratio = val_size / (1 - test_size)
        X_train, X_val, y_bin_train, y_bin_val, y_multi_train, y_multi_val = \
            train_test_split(
                X_trainval, y_bin_trainval, y_multi_trainval,
                test_size=val_ratio,
                random_state=self.random_state,
                stratify=y_bin_trainval
            )
        
        logger.info(f"Train: {len(X_train)}, Val: {len(X_val)}, Test: {len(X_test)}")
        
        return {
            'train': (X_train, y_bin_train, y_multi_train),
            'val': (X_val, y_bin_val, y_multi_val),
            'test': (X_test, y_bin_test, y_multi_test)
        }
    
    def train_stage1(
        self,
        X_train: pd.DataFrame,
        y_train: pd.Series,
        X_val: pd.DataFrame,
        y_val: pd.Series,
        tune_hyperparameters: bool = True
    ) -> XGBClassifier:
        """
        Train Stage 1 binary classification model.
        
        Args:
            X_train: Training features
            y_train: Training labels
            X_val: Validation features
            y_val: Validation labels
            tune_hyperparameters: Whether to perform hyperparameter tuning
            
        Returns:
            Trained XGBClassifier
        """
        logger.info("=" * 50)
        logger.info("STAGE 1: Training Binary Failure Classifier")
        logger.info("=" * 50)
        
        # Get scale_pos_weight for imbalance
        scale_pos_weight = self.class_weights['scale_pos_weight']
        
        if tune_hyperparameters:
            best_params = self._tune_stage1_hyperparameters(
                X_train, y_train, X_val, y_val, scale_pos_weight
            )
        else:
            best_params = self._get_default_stage1_params(scale_pos_weight)
        
        # Train final model
        self.stage1_model = XGBClassifier(
            **best_params,
            random_state=self.random_state,
            use_label_encoder=False,
            eval_metric='logloss'
        )
        
        # Fit with early stopping
        self.stage1_model.fit(
            X_train, y_train,
            eval_set=[(X_val, y_val)],
            verbose=100
        )
        
        # Initialize training history for stage1
        self.training_history['stage1'] = {
            'params': best_params,
            'train_samples': len(X_train),
            'val_samples': len(X_val)
        }
        
        # Evaluate
        self._evaluate_stage1(X_val, y_val)
        
        return self.stage1_model
    
    def _tune_stage1_hyperparameters(
        self,
        X_train: pd.DataFrame,
        y_train: pd.Series,
        X_val: pd.DataFrame,
        y_val: pd.Series,
        scale_pos_weight: float
    ) -> Dict[str, Any]:
        """Tune hyperparameters for Stage 1 using grid search."""
        logger.info("Tuning Stage 1 hyperparameters...")
        
        # Focus on recall optimization
        param_grid = {
            'max_depth': [4, 6, 8],
            'learning_rate': [0.01, 0.05, 0.1],
            'n_estimators': [100, 200],
            'min_child_weight': [1, 3],
            'subsample': [0.8, 0.9],
            'colsample_bytree': [0.8, 0.9]
        }
        
        best_score = 0
        best_params = {}
        
        # Simplified grid search (key combinations)
        configurations = [
            {'max_depth': 6, 'learning_rate': 0.05, 'n_estimators': 200,
             'min_child_weight': 1, 'subsample': 0.8, 'colsample_bytree': 0.8},
            {'max_depth': 4, 'learning_rate': 0.1, 'n_estimators': 150,
             'min_child_weight': 3, 'subsample': 0.9, 'colsample_bytree': 0.9},
            {'max_depth': 8, 'learning_rate': 0.01, 'n_estimators': 300,
             'min_child_weight': 1, 'subsample': 0.8, 'colsample_bytree': 0.8},
        ]
        
        for config in configurations:
            model = XGBClassifier(
                **config,
                scale_pos_weight=scale_pos_weight,
                random_state=self.random_state,
                use_label_encoder=False,
                eval_metric='logloss',
                early_stopping_rounds=20
            )
            
            model.fit(
                X_train, y_train,
                eval_set=[(X_val, y_val)],
                verbose=False
            )
            
            # Optimize for recall on failure class
            y_prob = model.predict_proba(X_val)[:, 1]
            y_pred = (y_prob >= self.threshold).astype(int)
            recall = recall_score(y_val, y_pred)
            f1 = f1_score(y_val, y_pred)
            
            # Score: weighted combination favoring recall
            score = 0.6 * recall + 0.4 * f1
            
            if score > best_score:
                best_score = score
                best_params = config.copy()
                best_params['scale_pos_weight'] = scale_pos_weight
                best_params['early_stopping_rounds'] = 20
                logger.info(f"New best - Recall: {recall:.4f}, F1: {f1:.4f}")
        
        logger.info(f"Best Stage 1 params: {best_params}")
        return best_params
    
    def _get_default_stage1_params(self, scale_pos_weight: float) -> Dict[str, Any]:
        """Get default parameters for Stage 1."""
        return {
            'max_depth': 6,
            'learning_rate': 0.05,
            'n_estimators': 200,
            'min_child_weight': 1,
            'subsample': 0.8,
            'colsample_bytree': 0.8,
            'scale_pos_weight': scale_pos_weight,
            'early_stopping_rounds': 20
        }
    
    def _evaluate_stage1(self, X_val: pd.DataFrame, y_val: pd.Series) -> Dict:
        """Evaluate Stage 1 model."""
        y_prob = self.stage1_model.predict_proba(X_val)[:, 1]
        y_pred_default = self.stage1_model.predict(X_val)
        y_pred_tuned = (y_prob >= self.threshold).astype(int)
        
        metrics = {
            'default_threshold': {
                'accuracy': accuracy_score(y_val, y_pred_default),
                'precision': precision_score(y_val, y_pred_default, zero_division=0),
                'recall': recall_score(y_val, y_pred_default, zero_division=0),
                'f1': f1_score(y_val, y_pred_default, zero_division=0)
            },
            'tuned_threshold': {
                'threshold': self.threshold,
                'accuracy': accuracy_score(y_val, y_pred_tuned),
                'precision': precision_score(y_val, y_pred_tuned, zero_division=0),
                'recall': recall_score(y_val, y_pred_tuned, zero_division=0),
                'f1': f1_score(y_val, y_pred_tuned, zero_division=0)
            },
            'roc_auc': roc_auc_score(y_val, y_prob),
            'pr_auc': average_precision_score(y_val, y_prob)
        }
        
        logger.info("\n=== Stage 1 Validation Metrics ===")
        logger.info(f"ROC-AUC: {metrics['roc_auc']:.4f}")
        logger.info(f"PR-AUC: {metrics['pr_auc']:.4f}")
        logger.info(f"\nWith default threshold (0.5):")
        for k, v in metrics['default_threshold'].items():
            logger.info(f"  {k}: {v:.4f}")
        logger.info(f"\nWith tuned threshold ({self.threshold}):")
        for k, v in metrics['tuned_threshold'].items():
            if k != 'threshold':
                logger.info(f"  {k}: {v:.4f}")
        
        self.training_history['stage1']['metrics'] = metrics
        return metrics
    
    def train_stage2(
        self,
        X_train: pd.DataFrame,
        y_train: pd.Series,
        y_binary_train: pd.Series,
        X_val: pd.DataFrame,
        y_val: pd.Series,
        y_binary_val: pd.Series
    ) -> XGBClassifier:
        """
        Train Stage 2 multiclass classification model.
        
        Only uses failure cases for training.
        
        Args:
            X_train: Training features
            y_train: Multiclass training labels
            y_binary_train: Binary labels (for filtering)
            X_val: Validation features
            y_val: Multiclass validation labels
            y_binary_val: Binary labels (for filtering)
            
        Returns:
            Trained XGBClassifier
        """
        logger.info("\n" + "=" * 50)
        logger.info("STAGE 2: Training Failure Type Classifier")
        logger.info("=" * 50)
        
        # Filter to only failure cases
        X_train_fail = X_train[y_binary_train == 1]
        y_train_fail = y_train[y_binary_train == 1]
        
        X_val_fail = X_val[y_binary_val == 1]
        y_val_fail = y_val[y_binary_val == 1]
        
        logger.info(f"Failure cases - Train: {len(X_train_fail)}, Val: {len(X_val_fail)}")
        
        # Check class distribution
        failure_dist = y_train_fail.value_counts()
        logger.info(f"Failure type distribution:\n{failure_dist}")
        
        # Remap labels to be consecutive (XGBoost requirement)
        unique_classes = sorted(y_train_fail.unique())
        label_map = {old: new for new, old in enumerate(unique_classes)}
        reverse_label_map = {new: old for old, new in label_map.items()}
        
        # Apply mapping
        y_train_fail_remapped = y_train_fail.map(label_map)
        y_val_fail_remapped = y_val_fail.map(label_map)
        
        # Update label mapping for inference
        # Keep original mapping but add remapped version
        self.label_mapping_remapped = reverse_label_map
        
        logger.info(f"Remapped classes: {label_map}")
        logger.info(f"Number of classes: {len(unique_classes)}")
        
        # Calculate sample weights for imbalance
        class_counts = y_train_fail_remapped.value_counts()
        total = len(y_train_fail_remapped)
        n_classes = len(unique_classes)
        sample_weights = y_train_fail_remapped.map(lambda x: total / (n_classes * class_counts[x]))
        
        # Train model
        self.stage2_model = XGBClassifier(
            max_depth=6,
            learning_rate=0.05,
            n_estimators=150,
            min_child_weight=1,
            subsample=0.8,
            colsample_bytree=0.8,
            objective='multi:softprob',
            num_class=len(unique_classes),
            random_state=self.random_state,
            use_label_encoder=False,
            eval_metric='mlogloss',
            early_stopping_rounds=20
        )
        
        # Fit with sample weights and remapped labels
        self.stage2_model.fit(
            X_train_fail, y_train_fail_remapped,
            sample_weight=sample_weights,
            eval_set=[(X_val_fail, y_val_fail_remapped)],
            verbose=50
        )
        
        # Initialize training history for stage2
        self.training_history['stage2'] = {
            'train_samples': len(X_train_fail),
            'val_samples': len(X_val_fail),
            'n_classes': len(unique_classes),
            'class_distribution': failure_dist.to_dict(),
            'label_map': label_map,
            'reverse_label_map': reverse_label_map
        }
        
        # Evaluate (use remapped labels)
        self._evaluate_stage2(X_val_fail, y_val_fail_remapped)
        
        return self.stage2_model
    
    def _evaluate_stage2(self, X_val: pd.DataFrame, y_val: pd.Series) -> Dict:
        """Evaluate Stage 2 model."""
        y_pred = self.stage2_model.predict(X_val)
        
        metrics = {
            'accuracy': accuracy_score(y_val, y_pred),
            'precision_macro': precision_score(y_val, y_pred, average='macro', zero_division=0),
            'recall_macro': recall_score(y_val, y_pred, average='macro', zero_division=0),
            'f1_macro': f1_score(y_val, y_pred, average='macro', zero_division=0),
            'precision_weighted': precision_score(y_val, y_pred, average='weighted', zero_division=0),
            'recall_weighted': recall_score(y_val, y_pred, average='weighted', zero_division=0),
            'f1_weighted': f1_score(y_val, y_pred, average='weighted', zero_division=0)
        }
        
        logger.info("\n=== Stage 2 Validation Metrics ===")
        for k, v in metrics.items():
            logger.info(f"  {k}: {v:.4f}")
        
        self.training_history['stage2']['metrics'] = metrics
        return metrics
    
    def train_full_pipeline(
        self, 
        tune_hyperparameters: bool = True
    ) -> Tuple[XGBClassifier, XGBClassifier]:
        """
        Train complete dual-stage pipeline.
        
        Args:
            tune_hyperparameters: Whether to tune hyperparameters
            
        Returns:
            Tuple of (stage1_model, stage2_model)
        """
        # Prepare data
        splits = self.prepare_data()
        
        X_train, y_bin_train, y_multi_train = splits['train']
        X_val, y_bin_val, y_multi_val = splits['val']
        X_test, y_bin_test, y_multi_test = splits['test']
        
        # Train Stage 1
        self.train_stage1(X_train, y_bin_train, X_val, y_bin_val, tune_hyperparameters)
        
        # Train Stage 2
        self.train_stage2(
            X_train, y_multi_train, y_bin_train,
            X_val, y_multi_val, y_bin_val
        )
        
        # Evaluate on test set
        logger.info("\n" + "=" * 50)
        logger.info("FINAL TEST SET EVALUATION")
        logger.info("=" * 50)
        self._final_evaluation(X_test, y_bin_test, y_multi_test)
        
        # Save models
        self.save_models()
        
        return self.stage1_model, self.stage2_model
    
    def _final_evaluation(
        self, 
        X_test: pd.DataFrame, 
        y_bin_test: pd.Series, 
        y_multi_test: pd.Series
    ) -> Dict:
        """
        Comprehensive evaluation on test set.
        
        Simulates real production pipeline:
        1. Predict if failure
        2. If failure predicted, predict type
        """
        # Stage 1 predictions
        y_prob_stage1 = self.stage1_model.predict_proba(X_test)[:, 1]
        y_pred_stage1 = (y_prob_stage1 >= self.threshold).astype(int)
        
        # Stage 2 predictions (only where Stage 1 predicts failure)
        y_pred_stage2 = np.zeros(len(X_test), dtype=int)
        failure_mask = y_pred_stage1 == 1
        
        if failure_mask.sum() > 0:
            y_pred_stage2[failure_mask] = self.stage2_model.predict(
                X_test[failure_mask]
            )
        
        # Calculate metrics
        test_metrics = {
            'stage1': {
                'accuracy': accuracy_score(y_bin_test, y_pred_stage1),
                'precision': precision_score(y_bin_test, y_pred_stage1, zero_division=0),
                'recall': recall_score(y_bin_test, y_pred_stage1, zero_division=0),
                'f1': f1_score(y_bin_test, y_pred_stage1, zero_division=0),
                'roc_auc': roc_auc_score(y_bin_test, y_prob_stage1),
                'pr_auc': average_precision_score(y_bin_test, y_prob_stage1)
            }
        }
        
        # False negative analysis (critical for business)
        fn_mask = (y_pred_stage1 == 0) & (y_bin_test == 1)
        tp_mask = (y_pred_stage1 == 1) & (y_bin_test == 1)
        
        test_metrics['business'] = {
            'false_negatives': int(fn_mask.sum()),
            'true_positives': int(tp_mask.sum()),
            'total_actual_failures': int(y_bin_test.sum()),
            'failure_detection_rate': float(tp_mask.sum() / y_bin_test.sum()) if y_bin_test.sum() > 0 else 0
        }
        
        logger.info("\n=== Test Set Results ===")
        logger.info("\nStage 1 (Binary):")
        for k, v in test_metrics['stage1'].items():
            logger.info(f"  {k}: {v:.4f}")
        
        logger.info("\nBusiness Impact Analysis:")
        logger.info(f"  Total actual failures: {test_metrics['business']['total_actual_failures']}")
        logger.info(f"  Detected failures (TP): {test_metrics['business']['true_positives']}")
        logger.info(f"  Missed failures (FN): {test_metrics['business']['false_negatives']}")
        logger.info(f"  Failure detection rate: {test_metrics['business']['failure_detection_rate']:.2%}")
        
        # Stage 2 evaluation on actual failures
        actual_failures_mask = y_bin_test == 1
        if actual_failures_mask.sum() > 0:
            stage2_acc = accuracy_score(
                y_multi_test[actual_failures_mask & failure_mask],
                y_pred_stage2[actual_failures_mask & failure_mask]
            ) if (actual_failures_mask & failure_mask).sum() > 0 else 0
            
            test_metrics['stage2'] = {
                'accuracy_on_detected_failures': stage2_acc
            }
            logger.info(f"\nStage 2 accuracy on detected failures: {stage2_acc:.4f}")
        
        self.training_history['test_metrics'] = test_metrics
        return test_metrics
    
    def save_models(self) -> None:
        """Save trained models and artifacts."""
        def convert_numpy_types(obj):
            """Recursively convert numpy types to native Python types."""
            if isinstance(obj, dict):
                return {str(k) if isinstance(k, (np.integer, np.floating)) else k: 
                       convert_numpy_types(v) for k, v in obj.items()}
            elif isinstance(obj, list):
                return [convert_numpy_types(item) for item in obj]
            elif isinstance(obj, tuple):
                return tuple(convert_numpy_types(item) for item in obj)
            elif isinstance(obj, (np.integer, np.int64, np.int32)):
                return int(obj)
            elif isinstance(obj, (np.floating, np.float64, np.float32)):
                return float(obj)
            elif isinstance(obj, np.ndarray):
                return obj.tolist()
            else:
                return obj
        
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        version_dir = os.path.join(self.model_dir, f'v_{timestamp}')
        os.makedirs(version_dir, exist_ok=True)
        
        # Save models
        self.stage1_model.save_model(os.path.join(version_dir, 'stage1_binary.json'))
        self.stage2_model.save_model(os.path.join(version_dir, 'stage2_multiclass.json'))
        
        # Save artifacts
        label_mapping_remapped = {}
        if hasattr(self, 'label_mapping_remapped'):
            label_mapping_remapped = self.label_mapping_remapped
        
        artifacts = {
            'feature_columns': self.feature_columns,
            'threshold': self.threshold,
            'label_mapping': self.label_mapping,
            'class_weights': self.class_weights,
            'training_history': self.training_history,
            'timestamp': timestamp,
            'label_mapping_remapped': label_mapping_remapped
        }
        
        # Convert all numpy types to native Python types
        artifacts = convert_numpy_types(artifacts)
        
        with open(os.path.join(version_dir, 'artifacts.json'), 'w') as f:
            json.dump(artifacts, f, indent=2)
        
        # Save scaler and label encoders
        with open(os.path.join(version_dir, 'preprocessors.pkl'), 'wb') as f:
            pickle.dump({
                'scaler': self.processor.scaler,
                'label_encoders': self.processor.label_encoders
            }, f)
        
        # Create symlink to latest
        latest_link = os.path.join(self.model_dir, 'latest')
        if os.path.islink(latest_link):
            os.unlink(latest_link)
        os.symlink(version_dir, latest_link)
        
        logger.info(f"\nModels saved to: {version_dir}")
        logger.info(f"Latest symlink: {latest_link}")
    
    def get_feature_importance(self, top_n: int = 20) -> pd.DataFrame:
        """
        Get feature importance from both stages.
        
        Args:
            top_n: Number of top features to return
            
        Returns:
            DataFrame with feature importances
        """
        if self.stage1_model is None:
            raise ValueError("Models not trained yet")
        
        # Stage 1 importance
        stage1_importance = pd.DataFrame({
            'feature': self.feature_columns,
            'stage1_importance': self.stage1_model.feature_importances_
        })
        
        # Stage 2 importance
        stage2_importance = pd.DataFrame({
            'feature': self.feature_columns,
            'stage2_importance': self.stage2_model.feature_importances_
        })
        
        # Merge
        importance_df = stage1_importance.merge(stage2_importance, on='feature')
        importance_df['combined_importance'] = (
            importance_df['stage1_importance'] + importance_df['stage2_importance']
        ) / 2
        
        importance_df = importance_df.sort_values(
            'combined_importance', ascending=False
        ).head(top_n)
        
        return importance_df


def main():
    """Main training script."""
    # Paths
    project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    data_path = os.path.join(project_root, 'data', 'predictive_maintenance.csv')
    model_dir = os.path.join(project_root, 'models')
    
    # Initialize trainer
    trainer = DualStageTrainer(
        data_path=data_path,
        model_dir=model_dir,
        threshold=float(os.environ.get('PREDICTION_THRESHOLD', 0.3))
    )
    
    # Train full pipeline
    stage1_model, stage2_model = trainer.train_full_pipeline(
        tune_hyperparameters=True
    )
    
    # Get feature importance
    print("\n=== Top 20 Feature Importance ===")
    importance_df = trainer.get_feature_importance(top_n=20)
    print(importance_df.to_string(index=False))
    
    print("\n✅ Training complete!")


if __name__ == "__main__":
    main()
