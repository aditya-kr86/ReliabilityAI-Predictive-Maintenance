"""
Feature Engineering Module for Predictive Maintenance
======================================================
Creates domain-specific features for industrial machinery failure prediction.
"""

import logging
from typing import List, Tuple, Dict, Optional
import pandas as pd
import numpy as np
from sklearn.preprocessing import PolynomialFeatures

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class FeatureEngineer:
    """
    Industrial-grade feature engineering for predictive maintenance.
    
    Creates physics-based and statistical features:
    - Thermal features (temperature differentials, heat dissipation)
    - Mechanical features (power, torque-speed interactions)
    - Wear features (tool degradation indicators)
    - Statistical aggregations and transformations
    """
    
    def __init__(self):
        """Initialize FeatureEngineer with feature definitions."""
        self.feature_names: List[str] = []
        self.created_features: List[str] = []
        
        # Define column mappings (using sanitized column names)
        self.col_map = {
            'air_temp': 'Air_temperature_K',
            'process_temp': 'Process_temperature_K',
            'rpm': 'Rotational_speed_rpm',
            'torque': 'Torque_Nm',
            'tool_wear': 'Tool_wear_min',
            'type_encoded': 'Type_encoded'
        }
        
        # Physics-based thresholds (domain knowledge)
        self.critical_thresholds = {
            'temp_diff_critical': 10.0,  # Kelvin
            'rpm_low': 1380,
            'rpm_high': 2100,
            'torque_high': 55,  # Nm
            'tool_wear_critical': 200,  # minutes
            'power_critical': 9000  # Watts proxy
        }
    
    def create_all_features(
        self, 
        df: pd.DataFrame, 
        include_polynomial: bool = True,
        polynomial_degree: int = 2
    ) -> pd.DataFrame:
        """
        Create all engineered features.
        
        Args:
            df: Input DataFrame with raw features
            include_polynomial: Whether to include polynomial features
            polynomial_degree: Degree for polynomial features
            
        Returns:
            DataFrame with all engineered features
        """
        logger.info("Starting feature engineering pipeline...")
        
        df = df.copy()
        
        # 1. Thermal features
        df = self._create_thermal_features(df)
        
        # 2. Mechanical features
        df = self._create_mechanical_features(df)
        
        # 3. Wear features
        df = self._create_wear_features(df)
        
        # 4. Interaction features
        df = self._create_interaction_features(df)
        
        # 5. Statistical features
        df = self._create_statistical_features(df)
        
        # 6. Critical threshold indicators
        df = self._create_threshold_indicators(df)
        
        # 7. Polynomial features (optional)
        if include_polynomial:
            df = self._create_polynomial_features(df, degree=polynomial_degree)
        
        logger.info(f"Feature engineering complete. Total features: {len(df.columns)}")
        logger.info(f"New features created: {len(self.created_features)}")
        
        return df
    
    def _create_thermal_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Create temperature-related features.
        
        Physics rationale:
        - Temperature difference indicates heat dissipation efficiency
        - Higher diff may indicate cooling issues
        """
        air_temp = self.col_map['air_temp']
        process_temp = self.col_map['process_temp']
        
        # Temperature difference (key indicator for heat dissipation failure)
        df['temp_diff'] = df[process_temp] - df[air_temp]
        self.created_features.append('temp_diff')
        
        # Normalized temperature difference
        df['temp_diff_norm'] = df['temp_diff'] / df[air_temp]
        self.created_features.append('temp_diff_norm')
        
        # Heat dissipation efficiency proxy
        # Higher ratio = worse heat dissipation
        df['heat_dissipation_ratio'] = df[process_temp] / df[air_temp]
        self.created_features.append('heat_dissipation_ratio')
        
        # Temperature above ambient threshold
        df['temp_above_ambient'] = (df[process_temp] - 300).clip(lower=0)  # 300K as baseline
        self.created_features.append('temp_above_ambient')
        
        # Quadratic temperature term (non-linear heat effects)
        df['temp_diff_squared'] = df['temp_diff'] ** 2
        self.created_features.append('temp_diff_squared')
        
        logger.info("Created 5 thermal features")
        return df
    
    def _create_mechanical_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Create mechanical power and torque features.
        
        Physics rationale:
        - Power = Torque × Angular velocity
        - High power at low speed → high strain
        - Torque spikes indicate overload conditions
        """
        rpm = self.col_map['rpm']
        torque = self.col_map['torque']
        
        # Power proxy (P = τ × ω, simplified)
        # Using rpm directly instead of rad/s for interpretability
        df['power_proxy'] = df[torque] * df[rpm]
        self.created_features.append('power_proxy')
        
        # Normalized power
        df['power_norm'] = df['power_proxy'] / df['power_proxy'].mean()
        self.created_features.append('power_norm')
        
        # Torque per RPM ratio (strain indicator)
        # High torque at low speed = high strain
        df['torque_speed_ratio'] = df[torque] / (df[rpm] / 1000)
        self.created_features.append('torque_speed_ratio')
        
        # RPM deviation from optimal (assume 1500 rpm is optimal)
        df['rpm_deviation'] = np.abs(df[rpm] - 1500)
        self.created_features.append('rpm_deviation')
        
        # Torque deviation from normal
        torque_mean = df[torque].mean()
        df['torque_deviation'] = np.abs(df[torque] - torque_mean)
        self.created_features.append('torque_deviation')
        
        # Speed category (low, normal, high)
        df['speed_category'] = pd.cut(
            df[rpm], 
            bins=[0, 1380, 2100, np.inf], 
            labels=[0, 1, 2]
        ).astype(int)
        self.created_features.append('speed_category')
        
        # Angular velocity in rad/s (for physics-based features)
        df['omega'] = df[rpm] * 2 * np.pi / 60
        self.created_features.append('omega')
        
        # Actual mechanical power in Watts
        df['power_watts'] = df[torque] * df['omega']
        self.created_features.append('power_watts')
        
        logger.info("Created 8 mechanical features")
        return df
    
    def _create_wear_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Create tool wear related features.
        
        Domain rationale:
        - Tool wear accumulates over time
        - Wear combined with high torque → failure risk
        - Wear cycles indicate maintenance needs
        """
        tool_wear = self.col_map['tool_wear']
        torque = self.col_map['torque']
        
        # Wear ratio (normalized to max observed)
        df['wear_ratio'] = df[tool_wear] / 240  # Max tool life ~240 min
        self.created_features.append('wear_ratio')
        
        # Wear-torque interaction (critical for tool wear failure)
        df['wear_torque_interaction'] = df[tool_wear] * df[torque]
        self.created_features.append('wear_torque_interaction')
        
        # Wear stage category
        df['wear_stage'] = pd.cut(
            df[tool_wear],
            bins=[-1, 50, 100, 150, 200, np.inf],
            labels=[0, 1, 2, 3, 4]
        ).astype(int)
        self.created_features.append('wear_stage')
        
        # Log wear (handle zero)
        df['log_wear'] = np.log1p(df[tool_wear])
        self.created_features.append('log_wear')
        
        # Wear squared (non-linear degradation)
        df['wear_squared'] = df[tool_wear] ** 2
        self.created_features.append('wear_squared')
        
        # Remaining useful life proxy (inverse wear)
        df['rul_proxy'] = 240 - df[tool_wear]
        df['rul_proxy'] = df['rul_proxy'].clip(lower=0)
        self.created_features.append('rul_proxy')
        
        logger.info("Created 6 wear features")
        return df
    
    def _create_interaction_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Create feature interactions based on domain knowledge.
        
        Rationale:
        - Failures often occur from combination of factors
        - Non-linear relationships between process parameters
        """
        tool_wear = self.col_map['tool_wear']
        torque = self.col_map['torque']
        rpm = self.col_map['rpm']
        
        # Temperature and power interaction
        df['temp_power_interaction'] = df['temp_diff'] * df['power_proxy']
        self.created_features.append('temp_power_interaction')
        
        # Wear and temperature interaction
        df['wear_temp_interaction'] = df[tool_wear] * df['temp_diff']
        self.created_features.append('wear_temp_interaction')
        
        # Triple interaction (high risk indicator)
        df['risk_triple_interaction'] = (
            df['temp_diff'] * df[torque] * df['wear_ratio']
        )
        self.created_features.append('risk_triple_interaction')
        
        # Speed-torque stress indicator
        df['stress_indicator'] = df[torque]**2 / df[rpm]
        self.created_features.append('stress_indicator')
        
        # Combined failure risk score
        df['failure_risk_score'] = (
            df['wear_ratio'] * 0.3 +
            df['torque_speed_ratio'] / df['torque_speed_ratio'].max() * 0.3 +
            df['temp_diff_norm'] / df['temp_diff_norm'].max() * 0.4
        )
        self.created_features.append('failure_risk_score')
        
        logger.info("Created 5 interaction features")
        return df
    
    def _create_statistical_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Create statistical transformation features.
        """
        rpm = self.col_map['rpm']
        torque = self.col_map['torque']
        
        # Z-score normalization for key features
        for col, name in [(rpm, 'rpm'), (torque, 'torque')]:
            mean_val = df[col].mean()
            std_val = df[col].std()
            df[f'{name}_zscore'] = (df[col] - mean_val) / std_val
            self.created_features.append(f'{name}_zscore')
        
        # Log transform for skewed features
        df['log_rpm'] = np.log(df[rpm])
        df['log_torque'] = np.log(df[torque])
        self.created_features.extend(['log_rpm', 'log_torque'])
        
        # Square root transform
        df['sqrt_power'] = np.sqrt(df['power_proxy'])
        self.created_features.append('sqrt_power')
        
        logger.info("Created 5 statistical features")
        return df
    
    def _create_threshold_indicators(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Create binary indicators for critical thresholds.
        
        Based on failure mode analysis:
        - Heat Dissipation: temp_diff > 8.6K + low speed
        - Overstrain: torque × wear > threshold
        - Power Failure: extreme power conditions
        - Tool Wear: wear > 200 min + specific conditions
        """
        rpm = self.col_map['rpm']
        torque = self.col_map['torque']
        tool_wear = self.col_map['tool_wear']
        
        # Heat dissipation failure indicator
        df['heat_failure_risk'] = (
            (df['temp_diff'] > 8.6) & 
            (df[rpm] < 1380)
        ).astype(int)
        self.created_features.append('heat_failure_risk')
        
        # Overstrain failure indicator
        df['overstrain_risk'] = (
            (df['torque_speed_ratio'] > 
             df['torque_speed_ratio'].quantile(0.95))
        ).astype(int)
        self.created_features.append('overstrain_risk')
        
        # Power failure indicator (extreme rpm or torque)
        df['power_failure_risk'] = (
            (df[rpm] < self.critical_thresholds['rpm_low']) |
            (df[rpm] > self.critical_thresholds['rpm_high']) |
            (df[torque] > self.critical_thresholds['torque_high'])
        ).astype(int)
        self.created_features.append('power_failure_risk')
        
        # Tool wear failure indicator
        df['tool_wear_failure_risk'] = (
            (df[tool_wear] > self.critical_thresholds['tool_wear_critical']) |
            ((df[tool_wear] > 120) & (df[torque] > 50))
        ).astype(int)
        self.created_features.append('tool_wear_failure_risk')
        
        # Combined high-risk indicator
        df['high_risk_indicator'] = (
            df['heat_failure_risk'] |
            df['overstrain_risk'] |
            df['power_failure_risk'] |
            df['tool_wear_failure_risk']
        ).astype(int)
        self.created_features.append('high_risk_indicator')
        
        logger.info("Created 5 threshold indicator features")
        return df
    
    def _create_polynomial_features(
        self, 
        df: pd.DataFrame, 
        degree: int = 2
    ) -> pd.DataFrame:
        """
        Create polynomial features for key variables.
        
        Args:
            df: Input DataFrame
            degree: Polynomial degree
            
        Returns:
            DataFrame with polynomial features
        """
        # Select key features for polynomial expansion
        key_features = ['temp_diff', 'power_proxy', 'wear_ratio', 'torque_speed_ratio']
        
        # Filter to only existing features
        existing_key = [f for f in key_features if f in df.columns]
        
        if not existing_key:
            logger.warning("No key features found for polynomial expansion")
            return df
        
        poly = PolynomialFeatures(degree=degree, include_bias=False, interaction_only=True)
        poly_features = poly.fit_transform(df[existing_key])
        
        # Get feature names
        poly_names = poly.get_feature_names_out(existing_key)
        
        # Add only interaction features (degree 2 combinations)
        for i, name in enumerate(poly_names):
            if ' ' in name:  # Interaction terms have space
                clean_name = f"poly_{name.replace(' ', '_')}"
                df[clean_name] = poly_features[:, i]
                self.created_features.append(clean_name)
        
        logger.info(f"Created {len([n for n in poly_names if ' ' in n])} polynomial interaction features")
        return df
    
    def get_feature_importance_columns(self) -> Dict[str, List[str]]:
        """
        Get categorized feature lists for analysis.
        
        Returns:
            Dictionary with feature categories
        """
        return {
            'thermal': [
                'temp_diff', 'temp_diff_norm', 'heat_dissipation_ratio',
                'temp_above_ambient', 'temp_diff_squared'
            ],
            'mechanical': [
                'power_proxy', 'power_norm', 'torque_speed_ratio',
                'rpm_deviation', 'torque_deviation', 'speed_category',
                'omega', 'power_watts'
            ],
            'wear': [
                'wear_ratio', 'wear_torque_interaction', 'wear_stage',
                'log_wear', 'wear_squared', 'rul_proxy'
            ],
            'interaction': [
                'temp_power_interaction', 'wear_temp_interaction',
                'risk_triple_interaction', 'stress_indicator', 'failure_risk_score'
            ],
            'threshold_indicators': [
                'heat_failure_risk', 'overstrain_risk', 'power_failure_risk',
                'tool_wear_failure_risk', 'high_risk_indicator'
            ]
        }
    
    def get_feature_descriptions(self) -> Dict[str, str]:
        """
        Get descriptions for engineered features.
        
        Returns:
            Dictionary mapping feature names to descriptions
        """
        return {
            'temp_diff': 'Process temperature minus air temperature (K)',
            'temp_diff_norm': 'Normalized temperature difference',
            'heat_dissipation_ratio': 'Ratio of process to air temperature',
            'power_proxy': 'Torque × RPM (power indicator)',
            'power_watts': 'Actual mechanical power in Watts',
            'torque_speed_ratio': 'Torque per unit speed (strain indicator)',
            'wear_ratio': 'Tool wear as fraction of max life',
            'wear_torque_interaction': 'Wear × Torque interaction',
            'failure_risk_score': 'Combined risk score from multiple factors',
            'high_risk_indicator': 'Binary flag for any high-risk condition'
        }


def create_features(df: pd.DataFrame, include_polynomial: bool = True) -> pd.DataFrame:
    """
    Convenience function to create all features.
    
    Args:
        df: Input DataFrame
        include_polynomial: Whether to include polynomial features
        
    Returns:
        DataFrame with engineered features
    """
    engineer = FeatureEngineer()
    return engineer.create_all_features(df, include_polynomial=include_polynomial)


def main():
    """Example usage of FeatureEngineer."""
    import os
    from data_processing import DataProcessor
    
    # Get project root
    project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    data_path = os.path.join(project_root, 'data', 'predictive_maintenance.csv')
    
    # Load and preprocess data
    processor = DataProcessor(data_path)
    processor.preprocess()
    
    # Get feature matrix
    X, y_binary, y_multiclass = processor.get_feature_matrix()
    
    # Add original columns needed for feature engineering
    X['Air_temperature_K'] = processor.processed_data['Air_temperature_K'].values
    X['Process_temperature_K'] = processor.processed_data['Process_temperature_K'].values
    
    # Create features
    engineer = FeatureEngineer()
    X_engineered = engineer.create_all_features(X)
    
    print("\n=== Feature Engineering Summary ===")
    print(f"Original features: {len(X.columns)}")
    print(f"Total features after engineering: {len(X_engineered.columns)}")
    print(f"New features created: {len(engineer.created_features)}")
    
    print("\n=== Feature Categories ===")
    categories = engineer.get_feature_importance_columns()
    for cat, features in categories.items():
        print(f"{cat}: {len(features)} features")
    
    print("\n=== Sample of Engineered Features ===")
    print(X_engineered[['temp_diff', 'power_proxy', 'wear_ratio', 'failure_risk_score']].head())


if __name__ == "__main__":
    main()
