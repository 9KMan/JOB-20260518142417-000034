"""Prediction routes for AI Data Pipeline Platform."""

import uuid
from datetime import datetime
from typing import Optional

from fastapi import APIRouter, Depends, HTTPException, Query, Request

from src.models.schemas import (
    PredictionCreate,
    PredictionResponse,
    PaginatedResponse,
)
from src.services.bigquery import BigQueryClient
from src.services.model_serving import ModelServingService


router = APIRouter()


def get_model_serving_service() -> ModelServingService:
    """Dependency to get model serving service."""
    return ModelServingService()


def get_bq_client() -> BigQueryClient:
    """Dependency to get BigQuery client."""
    return BigQueryClient()


@router.post("/predict", response_model=PredictionResponse, status_code=201)
async def create_prediction(
    prediction: PredictionCreate,
    request: Request,
    serving_service: ModelServingService = Depends(get_model_serving_service),
    bq_client: BigQueryClient = Depends(get_bq_client),
):
    """
    Create a new prediction using Vertex AI model serving.
    
    The prediction is made against the configured Vertex AI endpoint and
    the result is stored in BigQuery.
    """
    try:
        response = serving_service.predict(
            instances=[prediction.input_data],
            model_id=prediction.model_id,
            user_id=getattr(request.state, "user_id", None),
            store_prediction=True,
        )
        
        if response["status"] == "failed":
            raise HTTPException(status_code=500, detail=response["error"])
        
        return PredictionResponse(
            id=response["id"],
            model_id=prediction.model_id,
            input_data=prediction.input_data,
            output_data=response.get("predictions"),
            confidence=response.get("confidence"),
            status=response["status"],
            latency_ms=response.get("latency_ms"),
            created_at=datetime.utcnow(),
            updated_at=datetime.utcnow(),
        )
    
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/predictions", response_model=PaginatedResponse)
async def list_predictions(
    model_id: Optional[str] = Query(None, description="Filter by model ID"),
    user_id: Optional[str] = Query(None, description="Filter by user ID"),
    status: Optional[str] = Query(None, description="Filter by status"),
    page: int = Query(1, ge=1, description="Page number"),
    page_size: int = Query(20, ge=1, le=100, description="Items per page"),
    serving_service: ModelServingService = Depends(get_model_serving_service),
):
    """
    List predictions with optional filters.
    
    Results are paginated and ordered by creation time (newest first).
    """
    offset = (page - 1) * page_size
    
    predictions = serving_service.list_predictions(
        model_id=model_id,
        user_id=user_id,
        status=status,
        limit=page_size,
        offset=offset,
    )
    
    total = len(predictions)
    
    items = []
    for pred in predictions:
        items.append(PredictionResponse(
            id=pred.get("id", ""),
            model_id=pred.get("model_id", ""),
            input_data=pred.get("input_data", {}),
            output_data=pred.get("output_data"),
            confidence=pred.get("confidence"),
            status=pred.get("status", "unknown"),
            latency_ms=pred.get("latency_ms"),
            created_at=pred.get("created_at", datetime.utcnow()),
            updated_at=pred.get("updated_at", datetime.utcnow()),
        ))
    
    return PaginatedResponse(
        items=items,
        total=total,
        page=page,
        page_size=page_size,
        has_next=(offset + len(predictions)) < total,
    )


@router.get("/predictions/{prediction_id}", response_model=PredictionResponse)
async def get_prediction(
    prediction_id: str,
    serving_service: ModelServingService = Depends(get_model_serving_service),
):
    """
    Get a specific prediction by ID.
    
    Retrieves the full prediction record including input, output, and metadata.
    """
    prediction = serving_service.get_prediction_from_bq(prediction_id)
    
    if not prediction:
        raise HTTPException(status_code=404, detail="Prediction not found")
    
    return PredictionResponse(
        id=prediction.get("id", ""),
        model_id=prediction.get("model_id", ""),
        input_data=prediction.get("input_data", {}),
        output_data=prediction.get("output_data"),
        confidence=prediction.get("confidence"),
        status=prediction.get("status", "unknown"),
        latency_ms=prediction.get("latency_ms"),
        error_message=prediction.get("error_message"),
        created_at=prediction.get("created_at", datetime.utcnow()),
        updated_at=prediction.get("updated_at", datetime.utcnow()),
    )