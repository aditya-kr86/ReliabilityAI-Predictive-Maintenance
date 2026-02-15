"""
Inference Module for Predictive Maintenance
============================================
Production-ready inference pipeline for dual-stage predictions.
"""

import os
import sys
import json
import logging
import pickle
from typing import Dict, List, Optional, Union, Any
from dataclasses import dataclass, asdict
from datetime import datetime

import numpy as np
import pandas as pd
import xgboost as xgb

# Add project root to path
project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, project_root)

from src.feature_engineering import FeatureEngineer

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


@dataclass
class PredictionResult:
    """
    Structured prediction result.
    
    Attributes:
        will_fail: Boolean indicating if failure is predicted
        failure_probability: Probability of failure (0-1)
        failure_type: Predicted failure type (if failure predicted)
        failure_type_probability: Probability of predicted failure type
        risk_level: Risk level category (Low, Medium, High, Critical)
        recommended_action: Maintenance recommendation
        confidence_score: Overall prediction confidence
        feature_contributions: Top features driving prediction
        prediction_timestamp: When prediction was made
    """
    will_fail: bool
    failure_probability: float
    failure_type: Optional[str]
    failure_type_probability: Optional[float]
    risk_level: str
    recommended_action: str
    confidence_score: float
    feature_contributions: Optional[List[Dict[str, Any]]]
    prediction_timestamp: str
    
    def to_dict(self) -> Dict:
        """Convert to dictionary."""
        return asdict(self)


class PredictiveMaintenanceInference:
    """
    Production inference engine for predictive maintenance.
    
    Features:
    - Dual-stage prediction (failure detection + type classification)
    - Feature engineering pipeline
    - Risk level assessment
    - Maintenance recommendations
    - Batch and single prediction support
    """
    
    def __init__(
        self,
        model_dir: str,
        threshold: Optional[float] = None,
        version: str = 'latest'
    ):
        """
        Initialize inference engine.
        
        Args:
            model_dir: Directory containing trained models
            threshold: Classification threshold (overrides saved value)
            version: Model version to load ('latest' or specific version)
        """
        self.model_dir = model_dir
        self.version = version
        
        # Components
        self.stage1_model: Optional[xgb.XGBClassifier] = None
        self.stage2_model: Optional[xgb.XGBClassifier] = None
        self.feature_engineer = FeatureEngineer()
        
        # Artifacts
        self.feature_columns: List[str] = []
        self.label_mapping: Dict[int, str] = {}
        self.label_mapping_remapped: Dict[int, int] = {}
        self.threshold: float = threshold if threshold else 0.3
        
        # Risk thresholds
        self.risk_thresholds = {
            'low': 0.2,
            'medium': 0.4,
            'high': 0.6,
            'critical': 0.8
        }
        
        # Load models
        self._load_models()
    
    def _load_models(self) -> None:
        """Load trained models and artifacts."""
        version_dir = os.path.join(self.model_dir, self.version)
        
        if not os.path.exists(version_dir):
            raise FileNotFoundError(f"Model version not found: {version_dir}")
        
        logger.info(f"Loading models from {version_dir}")
        
        # Load Stage 1 model
        self.stage1_model = xgb.XGBClassifier()
        self.stage1_model.load_model(os.path.join(version_dir, 'stage1_binary.json'))
        
        # Load Stage 2 model
        self.stage2_model = xgb.XGBClassifier()
        self.stage2_model.load_model(os.path.join(version_dir, 'stage2_multiclass.json'))
        
        # Load artifacts
        with open(os.path.join(version_dir, 'artifacts.json'), 'r') as f:
            artifacts = json.load(f)
        
        self.feature_columns = artifacts['feature_columns']
        self.label_mapping = {int(k): v for k, v in artifacts['label_mapping'].items()}
        
        # Load label remapping if it exists (for handling non-consecutive class labels)
        if 'label_mapping_remapped' in artifacts:
            self.label_mapping_remapped = {int(k): int(v) for k, v in artifacts['label_mapping_remapped'].items()}
        else:
            self.label_mapping_remapped = {}
        
        # Use saved threshold unless overridden
        if self.threshold == 0.3:  # Default value
            self.threshold = artifacts.get('threshold', 0.3)
        
        logger.info(f"Models loaded. Threshold: {self.threshold}")
        logger.info(f"Feature columns: {len(self.feature_columns)}")
        if self.label_mapping_remapped:
            logger.info(f"Label remapping active: {self.label_mapping_remapped}")
    
    def preprocess_input(self, data: Union[Dict, pd.DataFrame]) -> pd.DataFrame:
        """
        Preprocess raw input data.
        
        Args:
            data: Raw input (dict for single, DataFrame for batch)
            
        Returns:
            Processed DataFrame ready for prediction
        """
        # Convert dict to DataFrame if needed
        if isinstance(data, dict):
            df = pd.DataFrame([data])
        else:
            df = data.copy()
        
        # Standardize column names (using sanitized names)
        column_mapping = {
            'air_temperature': 'Air_temperature_K',
            'process_temperature': 'Process_temperature_K',
            'rotational_speed': 'Rotational_speed_rpm',
            'torque': 'Torque_Nm',
            'tool_wear': 'Tool_wear_min',
            'type': 'Type'
        }
        
        # Rename if using simplified names
        df = df.rename(columns=column_mapping)
        
        # Encode Type if present
        if 'Type' in df.columns:
            type_mapping = {'L': 0, 'M': 1, 'H': 2}
            # Convert to string first to handle both str and numeric inputs
            df['Type'] = df['Type'].astype(str)
            # Map if it's a string type
            if df['Type'].iloc[0] in type_mapping:
                df['Type_encoded'] = df['Type'].map(type_mapping).astype(int)
            else:
                # Already numeric
                df['Type_encoded'] = df['Type'].astype(int)
        
        # Ensure numeric dtypes for all base columns
        numeric_columns = [
            'Air_temperature_K', 'Process_temperature_K',
            'Rotational_speed_rpm', 'Torque_Nm', 'Tool_wear_min',
            'Type_encoded'
        ]
        
        for col in numeric_columns:
            if col in df.columns:
                df[col] = pd.to_numeric(df[col], errors='coerce')
        
        # Ensure all required base columns exist
        required_base = [
            'Air_temperature_K', 'Process_temperature_K',
            'Rotational_speed_rpm', 'Torque_Nm', 'Tool_wear_min',
            'Type_encoded'
        ]
        
        missing = set(required_base) - set(df.columns)
        if missing:
            raise ValueError(f"Missing required columns: {missing}")
        
        # Apply feature engineering
        df_engineered = self.feature_engineer.create_all_features(df)
        
        # Select only required feature columns
        available_cols = [c for c in self.feature_columns if c in df_engineered.columns]
        missing_cols = set(self.feature_columns) - set(available_cols)
        
        if missing_cols:
            logger.warning(f"Missing feature columns (will be set to 0): {missing_cols}")
            for col in missing_cols:
                df_engineered[col] = 0
        
        return df_engineered[self.feature_columns]
    
    def predict_single(
        self, 
        data: Dict[str, Any],
        explain: bool = False
    ) -> PredictionResult:
        """
        Make prediction for a single sample.
        
        Args:
            data: Input features as dictionary
            explain: Whether to include feature explanations
            
        Returns:
            PredictionResult with prediction details
        """
        # Preprocess
        X = self.preprocess_input(data)
        
        # Stage 1: Binary prediction
        failure_prob = self.stage1_model.predict_proba(X)[0, 1]
        will_fail = failure_prob >= self.threshold
        
        # Stage 2: Failure type (if failure predicted)
        failure_type = None
        failure_type_prob = None
        
        if will_fail:
            stage2_probs = self.stage2_model.predict_proba(X)[0]
            predicted_class = int(np.argmax(stage2_probs))
            
            # Map back to original class label if remapping exists
            if self.label_mapping_remapped:
                original_class = self.label_mapping_remapped.get(predicted_class, predicted_class)
            else:
                original_class = predicted_class
            
            failure_type = self.label_mapping.get(original_class, f'Unknown_{original_class}')
            failure_type_prob = float(stage2_probs[predicted_class])
        
        # Risk assessment
        risk_level = self._assess_risk_level(failure_prob)
        
        # Recommendation
        recommendation = self._get_recommendation(
            will_fail, risk_level, failure_type
        )
        
        # Confidence score
        confidence = self._calculate_confidence(failure_prob, will_fail)
        
        # Feature contributions (if requested)
        contributions = None
        if explain:
            contributions = self._get_feature_contributions(X)
        
        return PredictionResult(
            will_fail=will_fail,
            failure_probability=float(failure_prob),
            failure_type=failure_type,
            failure_type_probability=failure_type_prob,
            risk_level=risk_level,
            recommended_action=recommendation,
            confidence_score=confidence,
            feature_contributions=contributions,
            prediction_timestamp=datetime.now().isoformat()
        )
    
    def predict_batch(
        self, 
        data: pd.DataFrame,
        return_dataframe: bool = True
    ) -> Union[List[PredictionResult], pd.DataFrame]:
        """
        Make predictions for multiple samples.
        
        Args:
            data: Input DataFrame with multiple samples
            return_dataframe: If True, return DataFrame; else list of results
            
        Returns:
            Predictions as DataFrame or list
        """
        # Preprocess
        X = self.preprocess_input(data)
        
        # Stage 1: Binary predictions
        failure_probs = self.stage1_model.predict_proba(X)[:, 1]
        will_fail = failure_probs >= self.threshold
        
        # Stage 2: Failure types
        failure_types = []
        failure_type_probs = []
        
        for i, (fail, prob) in enumerate(zip(will_fail, failure_probs)):
            if fail:
                stage2_probs = self.stage2_model.predict_proba(X.iloc[[i]])[0]
                predicted_class = int(np.argmax(stage2_probs))
                
                # Map back to original class label if remapping exists
                if self.label_mapping_remapped:
                    original_class = self.label_mapping_remapped.get(predicted_class, predicted_class)
                else:
                    original_class = predicted_class
                
                failure_types.append(
                    self.label_mapping.get(original_class, f'Unknown_{original_class}')
                )
                failure_type_probs.append(float(stage2_probs[predicted_class]))
            else:
                failure_types.append(None)
                failure_type_probs.append(None)
        
        if return_dataframe:
            result_df = pd.DataFrame({
                'will_fail': will_fail,
                'failure_probability': failure_probs,
                'failure_type': failure_types,
                'failure_type_probability': failure_type_probs,
                'risk_level': [self._assess_risk_level(p) for p in failure_probs],
                'prediction_timestamp': datetime.now().isoformat()
            })
            return result_df
        else:
            results = []
            for i in range(len(X)):
                results.append(PredictionResult(
                    will_fail=bool(will_fail[i]),
                    failure_probability=float(failure_probs[i]),
                    failure_type=failure_types[i],
                    failure_type_probability=failure_type_probs[i],
                    risk_level=self._assess_risk_level(failure_probs[i]),
                    recommended_action=self._get_recommendation(
                        will_fail[i], 
                        self._assess_risk_level(failure_probs[i]),
                        failure_types[i]
                    ),
                    confidence_score=self._calculate_confidence(
                        failure_probs[i], will_fail[i]
                    ),
                    feature_contributions=None,
                    prediction_timestamp=datetime.now().isoformat()
                ))
            return results
    
    def _assess_risk_level(self, probability: float) -> str:
        """Assess risk level based on failure probability."""
        if probability >= self.risk_thresholds['critical']:
            return 'Critical'
        elif probability >= self.risk_thresholds['high']:
            return 'High'
        elif probability >= self.risk_thresholds['medium']:
            return 'Medium'
        elif probability >= self.risk_thresholds['low']:
            return 'Low'
        else:
            return 'Minimal'
    
    def _get_recommendation(
        self, 
        will_fail: bool,
        risk_level: str,
        failure_type: Optional[str]
    ) -> str:
        """Generate maintenance recommendation."""
        if not will_fail and risk_level == 'Minimal':
            return "Continue normal operation. No immediate action required."
        
        recommendations = {
            'Critical': "IMMEDIATE ACTION REQUIRED: Stop machine and perform emergency inspection.",
            'High': "Schedule urgent maintenance within 24 hours. Monitor closely.",
            'Medium': "Schedule preventive maintenance within 1 week.",
            'Low': "Add to next scheduled maintenance cycle. Continue monitoring."
        }
        
        base_rec = recommendations.get(risk_level, "Monitor machine status.")
        
        # Add failure-type specific recommendations
        if failure_type:
            type_specific = {
                'Heat Dissipation Failure': " Check cooling system and thermal management.",
                'Power Failure': " Inspect power delivery and electrical connections.",
                'Overstrain Failure': " Review operational parameters. Consider load reduction.",
                'Tool Wear Failure': " Schedule tool replacement.",
                'Random Failures': " Perform comprehensive diagnostic."
            }
            base_rec += type_specific.get(failure_type, "")
        
        return base_rec
    
    def _calculate_confidence(self, probability: float, prediction: bool) -> float:
        """
        Calculate prediction confidence.
        
        High confidence when probability is far from threshold.
        """
        if prediction:
            # For positive predictions, confidence increases with higher probability
            confidence = min(1.0, (probability - self.threshold) / (1 - self.threshold) + 0.5)
        else:
            # For negative predictions, confidence increases with lower probability
            confidence = min(1.0, (self.threshold - probability) / self.threshold + 0.5)
        
        return float(np.clip(confidence, 0.0, 1.0))
    
    def _get_feature_contributions(
        self, 
        X: pd.DataFrame,
        top_n: int = 10
    ) -> List[Dict[str, Any]]:
        """
        Get top feature contributions for prediction.
        
        Uses feature importance as proxy (SHAP would be more accurate).
        """
        # Get feature values and importance
        feature_importance = self.stage1_model.feature_importances_
        feature_values = X.iloc[0].values
        
        # Calculate contribution proxy
        contributions = []
        for i, (name, imp, val) in enumerate(zip(
            self.feature_columns, feature_importance, feature_values
        )):
            contributions.append({
                'feature': name,
                'value': float(val),
                'importance': float(imp),
                'contribution_score': float(imp * abs(val))
            })
        
        # Sort by contribution score
        contributions.sort(key=lambda x: x['contribution_score'], reverse=True)
        
        return contributions[:top_n]
    
    def get_model_info(self) -> Dict[str, Any]:
        """Get information about loaded models."""
        return {
            'model_version': self.version,
            'threshold': self.threshold,
            'num_features': len(self.feature_columns),
            'failure_types': list(self.label_mapping.values()),
            'risk_thresholds': self.risk_thresholds
        }
    
    def health_check(self) -> Dict[str, bool]:
        """
        Check if inference engine is healthy.
        
        Returns:
            Dictionary with health status
        """
        return {
            'stage1_model_loaded': self.stage1_model is not None,
            'stage2_model_loaded': self.stage2_model is not None,
            'feature_columns_loaded': len(self.feature_columns) > 0,
            'label_mapping_loaded': len(self.label_mapping) > 0,
            'ready': all([
                self.stage1_model is not None,
                self.stage2_model is not None,
                len(self.feature_columns) > 0
            ])
        }


def main():
    """Example usage of inference module."""
    # Paths
    project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    model_dir = os.path.join(project_root, 'models')
    
    # Initialize inference engine
    try:
        engine = PredictiveMaintenanceInference(model_dir)
    except FileNotFoundError:
        print("❌ Models not found. Please run train.py first.")
        return
    
    # Health check
    print("=== Health Check ===")
    health = engine.health_check()
    for k, v in health.items():
        print(f"  {k}: {'✅' if v else '❌'}")
    
    # Model info
    print("\n=== Model Info ===")
    info = engine.get_model_info()
    for k, v in info.items():
        print(f"  {k}: {v}")
    
    # Example single prediction
    print("\n=== Single Prediction Example ===")
    sample = {
        'Type': 'M',
        'Air_temperature_K': 300.0,
        'Process_temperature_K': 310.0,
        'Rotational_speed_rpm': 1500,
        'Torque_Nm': 45.0,
        'Tool_wear_min': 150
    }
    
    result = engine.predict_single(sample, explain=True)
    print(f"  Will Fail: {result.will_fail}")
    print(f"  Failure Probability: {result.failure_probability:.2%}")
    print(f"  Risk Level: {result.risk_level}")
    print(f"  Recommended Action: {result.recommended_action}")
    
    if result.failure_type:
        print(f"  Predicted Failure Type: {result.failure_type}")
        print(f"  Failure Type Probability: {result.failure_type_probability:.2%}")
    
    if result.feature_contributions:
        print("\n  Top Feature Contributions:")
        for fc in result.feature_contributions[:5]:
            print(f"    - {fc['feature']}: {fc['value']:.3f} (importance: {fc['importance']:.4f})")


if __name__ == "__main__":
    main()
