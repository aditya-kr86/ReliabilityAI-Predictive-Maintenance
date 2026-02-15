"""
API Schema Definitions for Predictive Maintenance
==================================================
Pydantic models for request validation and response serialization.
"""

from typing import Optional, List, Dict, Any
from enum import Enum
from pydantic import BaseModel, Field, validator


class MachineType(str, Enum):
    """Machine quality type classification."""
    LOW = "L"
    MEDIUM = "M"
    HIGH = "H"


class RiskLevel(str, Enum):
    """Risk level classification."""
    MINIMAL = "Minimal"
    LOW = "Low"
    MEDIUM = "Medium"
    HIGH = "High"
    CRITICAL = "Critical"


class FailureType(str, Enum):
    """Types of machine failures."""
    NO_FAILURE = "No Failure"
    HEAT_DISSIPATION = "Heat Dissipation Failure"
    POWER_FAILURE = "Power Failure"
    OVERSTRAIN = "Overstrain Failure"
    TOOL_WEAR = "Tool Wear Failure"
    RANDOM = "Random Failures"


class PredictionInput(BaseModel):
    """
    Input schema for single prediction request.
    
    All measurements should be in standard SI units.
    """
    type: MachineType = Field(
        ...,
        description="Machine quality type: L (Low), M (Medium), H (High)"
    )
    air_temperature: float = Field(
        ...,
        alias="air_temperature",
        ge=290.0,
        le=310.0,
        description="Air temperature in Kelvin (typical range: 295-305)"
    )
    process_temperature: float = Field(
        ...,
        alias="process_temperature",
        ge=300.0,
        le=320.0,
        description="Process temperature in Kelvin (typical range: 305-315)"
    )
    rotational_speed: int = Field(
        ...,
        alias="rotational_speed",
        ge=1000,
        le=3000,
        description="Rotational speed in RPM (typical range: 1200-2000)"
    )
    torque: float = Field(
        ...,
        ge=3.0,
        le=80.0,
        description="Torque in Nm (typical range: 20-60)"
    )
    tool_wear: int = Field(
        ...,
        alias="tool_wear",
        ge=0,
        le=250,
        description="Tool wear in minutes (0-240 typical lifecycle)"
    )
    
    @validator('process_temperature')
    def process_temp_must_exceed_air_temp(cls, v, values):
        """Validate that process temperature exceeds air temperature."""
        if 'air_temperature' in values and v <= values['air_temperature']:
            raise ValueError('Process temperature must exceed air temperature')
        return v
    
    class Config:
        schema_extra = {
            "example": {
                "type": "M",
                "air_temperature": 298.5,
                "process_temperature": 308.8,
                "rotational_speed": 1500,
                "torque": 42.0,
                "tool_wear": 120
            }
        }
        populate_by_name = True


class BatchPredictionInput(BaseModel):
    """Input schema for batch prediction requests."""
    samples: List[PredictionInput] = Field(
        ...,
        min_length=1,
        max_length=1000,
        description="List of machine readings (max 1000 per request)"
    )
    
    class Config:
        schema_extra = {
            "example": {
                "samples": [
                    {
                        "type": "M",
                        "air_temperature": 298.5,
                        "process_temperature": 308.8,
                        "rotational_speed": 1500,
                        "torque": 42.0,
                        "tool_wear": 120
                    },
                    {
                        "type": "L",
                        "air_temperature": 299.0,
                        "process_temperature": 310.0,
                        "rotational_speed": 2500,
                        "torque": 55.0,
                        "tool_wear": 200
                    }
                ]
            }
        }


class FeatureContribution(BaseModel):
    """Feature contribution to prediction."""
    feature: str = Field(..., description="Feature name")
    value: float = Field(..., description="Feature value")
    importance: float = Field(..., description="Feature importance score")
    contribution_score: float = Field(..., description="Contribution to prediction")


class PredictionOutput(BaseModel):
    """
    Output schema for single prediction.
    """
    will_fail: bool = Field(
        ...,
        description="Boolean indicating if failure is predicted"
    )
    failure_probability: float = Field(
        ...,
        ge=0.0,
        le=1.0,
        description="Probability of failure (0-1)"
    )
    failure_type: Optional[str] = Field(
        None,
        description="Predicted failure type (if failure predicted)"
    )
    failure_type_probability: Optional[float] = Field(
        None,
        ge=0.0,
        le=1.0,
        description="Probability of predicted failure type"
    )
    risk_level: RiskLevel = Field(
        ...,
        description="Risk level: Minimal, Low, Medium, High, Critical"
    )
    recommended_action: str = Field(
        ...,
        description="Maintenance recommendation based on prediction"
    )
    confidence_score: float = Field(
        ...,
        ge=0.0,
        le=1.0,
        description="Prediction confidence score (0-1)"
    )
    feature_contributions: Optional[List[FeatureContribution]] = Field(
        None,
        description="Top features contributing to prediction"
    )
    prediction_timestamp: str = Field(
        ...,
        description="ISO format timestamp of prediction"
    )
    
    class Config:
        schema_extra = {
            "example": {
                "will_fail": True,
                "failure_probability": 0.75,
                "failure_type": "Tool Wear Failure",
                "failure_type_probability": 0.82,
                "risk_level": "High",
                "recommended_action": "Schedule urgent maintenance within 24 hours. Schedule tool replacement.",
                "confidence_score": 0.85,
                "feature_contributions": [
                    {"feature": "tool_wear", "value": 200.0, "importance": 0.25, "contribution_score": 50.0}
                ],
                "prediction_timestamp": "2024-01-15T10:30:00"
            }
        }


class BatchPredictionOutput(BaseModel):
    """Output schema for batch predictions."""
    predictions: List[PredictionOutput] = Field(
        ...,
        description="List of predictions for each input sample"
    )
    total_samples: int = Field(..., description="Total number of samples processed")
    failure_count: int = Field(..., description="Number of predicted failures")
    high_risk_count: int = Field(..., description="Number of High/Critical risk predictions")
    processing_time_ms: float = Field(..., description="Total processing time in milliseconds")


class HealthResponse(BaseModel):
    """Health check response."""
    status: str = Field(..., description="Service status")
    stage1_model_loaded: bool = Field(..., description="Stage 1 model status")
    stage2_model_loaded: bool = Field(..., description="Stage 2 model status")
    feature_columns_loaded: bool = Field(..., description="Feature columns status")
    label_mapping_loaded: bool = Field(..., description="Label mapping status")
    ready: bool = Field(..., description="Overall readiness status")
    version: str = Field(..., description="API version")
    model_version: str = Field(..., description="Model version")
    
    class Config:
        schema_extra = {
            "example": {
                "status": "healthy",
                "stage1_model_loaded": True,
                "stage2_model_loaded": True,
                "feature_columns_loaded": True,
                "label_mapping_loaded": True,
                "ready": True,
                "version": "1.0.0",
                "model_version": "latest"
            }
        }


class ModelInfoResponse(BaseModel):
    """Model information response."""
    model_version: str = Field(..., description="Model version identifier")
    threshold: float = Field(..., description="Classification threshold")
    num_features: int = Field(..., description="Number of input features")
    failure_types: List[str] = Field(..., description="Supported failure types")
    risk_thresholds: Dict[str, float] = Field(..., description="Risk level thresholds")
    
    class Config:
        schema_extra = {
            "example": {
                "model_version": "v_20240115_103000",
                "threshold": 0.3,
                "num_features": 45,
                "failure_types": [
                    "No Failure", "Heat Dissipation Failure",
                    "Power Failure", "Overstrain Failure",
                    "Tool Wear Failure", "Random Failures"
                ],
                "risk_thresholds": {
                    "low": 0.2,
                    "medium": 0.4,
                    "high": 0.6,
                    "critical": 0.8
                }
            }
        }


class ErrorResponse(BaseModel):
    """Error response schema."""
    error: str = Field(..., description="Error type")
    message: str = Field(..., description="Error message")
    detail: Optional[Dict[str, Any]] = Field(None, description="Additional error details")
    
    class Config:
        schema_extra = {
            "example": {
                "error": "ValidationError",
                "message": "Invalid input data",
                "detail": {"field": "torque", "issue": "Value out of range"}
            }
        }


class ThresholdUpdateRequest(BaseModel):
    """Request to update classification threshold."""
    threshold: float = Field(
        ...,
        ge=0.1,
        le=0.9,
        description="New classification threshold (0.1-0.9)"
    )
    
    class Config:
        schema_extra = {
            "example": {
                "threshold": 0.35
            }
        }


class ThresholdUpdateResponse(BaseModel):
    """Response after threshold update."""
    old_threshold: float = Field(..., description="Previous threshold value")
    new_threshold: float = Field(..., description="New threshold value")
    message: str = Field(..., description="Status message")
