"""
FastAPI Service for Predictive Maintenance
===========================================
Production-ready REST API for machine failure prediction.

Endpoints:
- POST /predict: Single sample prediction
- POST /predict/batch: Batch predictions
- GET /health: Health check
- GET /info: Model information
- PUT /threshold: Update classification threshold
"""

import os
import sys
import time
import logging
from typing import Dict, Any
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, FileResponse
from fastapi.staticfiles import StaticFiles
import uvicorn

# Add project root to path
project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, project_root)

from api.schema import (
    PredictionInput, PredictionOutput,
    BatchPredictionInput, BatchPredictionOutput,
    HealthResponse, ModelInfoResponse, ErrorResponse,
    ThresholdUpdateRequest, ThresholdUpdateResponse,
    FeatureContribution
)
from src.inference import PredictiveMaintenanceInference

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

# Environment variables
MODEL_DIR = os.environ.get('MODEL_DIR', os.path.join(project_root, 'models'))
PREDICTION_THRESHOLD = float(os.environ.get('PREDICTION_THRESHOLD', '0.3'))
API_VERSION = "1.0.0"

# Global inference engine
inference_engine = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    """
    Manage application lifespan.
    Load models on startup, cleanup on shutdown.
    """
    global inference_engine
    
    logger.info("Starting Predictive Maintenance API...")
    logger.info(f"Model directory: {MODEL_DIR}")
    logger.info(f"Prediction threshold: {PREDICTION_THRESHOLD}")
    
    try:
        inference_engine = PredictiveMaintenanceInference(
            model_dir=MODEL_DIR,
            threshold=PREDICTION_THRESHOLD
        )
        logger.info("Models loaded successfully!")
    except FileNotFoundError as e:
        logger.error(f"Failed to load models: {e}")
        logger.warning("API starting without models - only health endpoint available")
    except Exception as e:
        logger.error(f"Unexpected error loading models: {e}")
        raise
    
    yield
    
    # Cleanup
    logger.info("Shutting down Predictive Maintenance API...")
    inference_engine = None


# Initialize FastAPI app
app = FastAPI(
    title="Predictive Maintenance API",
    description="""
    Industrial-grade API for predicting machine failures.
    
    ## Features
    - **Dual-stage prediction**: Binary failure detection + failure type classification
    - **Risk assessment**: Automatic risk level categorization
    - **Maintenance recommendations**: Actionable maintenance suggestions
    - **Batch processing**: Process multiple samples in single request
    
    ## Endpoints
    - `/predict` - Single prediction
    - `/predict/batch` - Batch predictions
    - `/health` - Service health check
    - `/info` - Model information
    - `/threshold` - Update classification threshold
    
    ## Error Codes
    - 400: Invalid input data
    - 503: Model not loaded
    - 500: Internal server error
    """,
    version=API_VERSION,
    lifespan=lifespan,
    docs_url="/docs",
    redoc_url="/redoc"
)

# CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Mount static files
static_dir = os.path.join(project_root, 'static')
if os.path.exists(static_dir):
    app.mount("/static", StaticFiles(directory=static_dir), name="static")


def check_model_loaded():
    """Check if inference engine is loaded and raise exception if not."""
    if inference_engine is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Model not loaded. Please ensure models are trained and available."
        )


def convert_input_to_dict(input_data: PredictionInput) -> Dict[str, Any]:
    """Convert Pydantic model to dictionary for inference."""
    return {
        'Type': input_data.type.value,
        'Air_temperature_K': input_data.air_temperature,
        'Process_temperature_K': input_data.process_temperature,
        'Rotational_speed_rpm': input_data.rotational_speed,
        'Torque_Nm': input_data.torque,
        'Tool_wear_min': input_data.tool_wear
    }


@app.get(
    "/",
    summary="Web Interface",
    tags=["General"]
)
async def root():
    """Serve the web interface."""
    html_path = os.path.join(project_root, 'static', 'index.html')
    if os.path.exists(html_path):
        return FileResponse(html_path)
    return {
        "message": "Predictive Maintenance API",
        "version": API_VERSION,
        "docs": "/docs",
        "health": "/health",
        "web_ui": "Web interface not found. Please ensure static/index.html exists."
    }


@app.get(
    "/api",
    summary="API information",
    tags=["General"]
)
async def api_info():
    """API information endpoint."""
    return {
        "message": "Predictive Maintenance API",
        "version": API_VERSION,
        "docs": "/docs",
        "health": "/health"
    }


@app.get(
    "/health",
    response_model=HealthResponse,
    summary="Health check",
    tags=["Health"]
)
async def health_check():
    """
    Check service health and model status.
    
    Returns detailed health information including:
    - Model loading status
    - Service readiness
    - Version information
    """
    if inference_engine is None:
        return HealthResponse(
            status="degraded",
            stage1_model_loaded=False,
            stage2_model_loaded=False,
            feature_columns_loaded=False,
            label_mapping_loaded=False,
            ready=False,
            version=API_VERSION,
            model_version="not_loaded"
        )
    
    health = inference_engine.health_check()
    return HealthResponse(
        status="healthy" if health['ready'] else "degraded",
        stage1_model_loaded=health['stage1_model_loaded'],
        stage2_model_loaded=health['stage2_model_loaded'],
        feature_columns_loaded=health['feature_columns_loaded'],
        label_mapping_loaded=health['label_mapping_loaded'],
        ready=health['ready'],
        version=API_VERSION,
        model_version=inference_engine.version
    )


@app.get(
    "/info",
    response_model=ModelInfoResponse,
    summary="Model information",
    tags=["Health"]
)
async def model_info():
    """
    Get information about loaded models.
    
    Returns:
    - Model version
    - Classification threshold
    - Feature count
    - Supported failure types
    """
    check_model_loaded()
    
    info = inference_engine.get_model_info()
    return ModelInfoResponse(**info)


@app.post(
    "/predict",
    response_model=PredictionOutput,
    summary="Single prediction",
    tags=["Predictions"],
    responses={
        200: {"description": "Successful prediction"},
        400: {"description": "Invalid input data"},
        503: {"description": "Model not loaded"}
    }
)
async def predict_single(input_data: PredictionInput, explain: bool = False):
    """
    Make failure prediction for a single machine reading.
    
    **Parameters:**
    - **input_data**: Machine sensor readings
    - **explain**: Include feature contributions in response (slower)
    
    **Returns:**
    - Failure prediction and probability
    - Risk level assessment
    - Maintenance recommendation
    - Feature contributions (if explain=True)
    """
    check_model_loaded()
    
    try:
        # Convert input
        data = convert_input_to_dict(input_data)
        
        # Make prediction
        result = inference_engine.predict_single(data, explain=explain)
        
        # Convert feature contributions if present
        feature_contributions = None
        if result.feature_contributions:
            feature_contributions = [
                FeatureContribution(**fc) for fc in result.feature_contributions
            ]
        
        return PredictionOutput(
            will_fail=result.will_fail,
            failure_probability=result.failure_probability,
            failure_type=result.failure_type,
            failure_type_probability=result.failure_type_probability,
            risk_level=result.risk_level,
            recommended_action=result.recommended_action,
            confidence_score=result.confidence_score,
            feature_contributions=feature_contributions,
            prediction_timestamp=result.prediction_timestamp
        )
        
    except ValueError as e:
        logger.error(f"Prediction error: {e}")
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(e)
        )
    except Exception as e:
        logger.error(f"Unexpected error: {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Internal prediction error"
        )


@app.post(
    "/predict/batch",
    response_model=BatchPredictionOutput,
    summary="Batch predictions",
    tags=["Predictions"],
    responses={
        200: {"description": "Successful batch prediction"},
        400: {"description": "Invalid input data"},
        503: {"description": "Model not loaded"}
    }
)
async def predict_batch(input_data: BatchPredictionInput):
    """
    Make failure predictions for multiple machine readings.
    
    **Parameters:**
    - **samples**: List of machine sensor readings (max 1000)
    
    **Returns:**
    - List of predictions
    - Summary statistics
    - Processing time
    
    **Note:** Feature contributions not included in batch predictions for performance.
    """
    check_model_loaded()
    
    start_time = time.time()
    
    try:
        # Convert inputs
        data_list = [convert_input_to_dict(sample) for sample in input_data.samples]
        
        # Make predictions
        import pandas as pd
        df = pd.DataFrame(data_list)
        results = inference_engine.predict_batch(df, return_dataframe=False)
        
        # Calculate statistics
        failure_count = sum(1 for r in results if r.will_fail)
        high_risk_count = sum(1 for r in results 
                             if r.risk_level in ['High', 'Critical'])
        
        # Convert results
        predictions = [
            PredictionOutput(
                will_fail=r.will_fail,
                failure_probability=r.failure_probability,
                failure_type=r.failure_type,
                failure_type_probability=r.failure_type_probability,
                risk_level=r.risk_level,
                recommended_action=r.recommended_action,
                confidence_score=r.confidence_score,
                feature_contributions=None,
                prediction_timestamp=r.prediction_timestamp
            )
            for r in results
        ]
        
        processing_time = (time.time() - start_time) * 1000
        
        return BatchPredictionOutput(
            predictions=predictions,
            total_samples=len(predictions),
            failure_count=failure_count,
            high_risk_count=high_risk_count,
            processing_time_ms=processing_time
        )
        
    except ValueError as e:
        logger.error(f"Batch prediction error: {e}")
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(e)
        )
    except Exception as e:
        logger.error(f"Unexpected error: {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Internal prediction error"
        )


@app.put(
    "/threshold",
    response_model=ThresholdUpdateResponse,
    summary="Update classification threshold",
    tags=["Configuration"]
)
async def update_threshold(request: ThresholdUpdateRequest):
    """
    Update the classification threshold for failure prediction.
    
    **Lower threshold**: More failures detected (higher recall, lower precision)
    **Higher threshold**: Fewer false alarms (lower recall, higher precision)
    
    **Recommended range**: 0.2-0.4 for high-recall scenarios
    """
    check_model_loaded()
    
    old_threshold = inference_engine.threshold
    inference_engine.threshold = request.threshold
    
    logger.info(f"Threshold updated: {old_threshold} -> {request.threshold}")
    
    return ThresholdUpdateResponse(
        old_threshold=old_threshold,
        new_threshold=request.threshold,
        message=f"Threshold updated successfully from {old_threshold} to {request.threshold}"
    )


@app.exception_handler(Exception)
async def global_exception_handler(request, exc):
    """Global exception handler for unhandled errors."""
    logger.error(f"Unhandled exception: {exc}")
    return JSONResponse(
        status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
        content={
            "error": "InternalServerError",
            "message": "An unexpected error occurred",
            "detail": str(exc) if os.environ.get('DEBUG') else None
        }
    )


def main():
    """Run the API server."""
    host = os.environ.get('HOST', '0.0.0.0')
    port = int(os.environ.get('PORT', '8000'))
    reload = os.environ.get('DEBUG', 'false').lower() == 'true'
    
    logger.info(f"Starting server on {host}:{port}")
    
    uvicorn.run(
        "api.main:app",
        host=host,
        port=port,
        reload=reload,
        log_level="info"
    )


if __name__ == "__main__":
    main()
