"""Pydantic models matching BigQuery schema for AI Data Pipeline Platform."""

from datetime import datetime
from typing import Any, Optional
from pydantic import BaseModel, Field


class TimestampMixin(BaseModel):
    """Mixin for timestamp fields."""
    created_at: datetime = Field(default_factory=datetime.utcnow, description="Creation timestamp")
    updated_at: datetime = Field(default_factory=datetime.utcnow, description="Last update timestamp")


class PredictionBase(BaseModel):
    """Base prediction model."""
    model_id: str = Field(..., description="Model identifier")
    input_data: dict[str, Any] = Field(..., description="Input data for prediction")
    confidence: Optional[float] = Field(None, ge=0.0, le=1.0, description="Prediction confidence")


class PredictionCreate(PredictionBase):
    """Model for creating predictions."""
    user_id: Optional[str] = Field(None, description="User identifier")
    metadata: Optional[dict[str, Any]] = Field(default_factory=dict, description="Additional metadata")


class PredictionResponse(PredictionBase, TimestampMixin):
    """Prediction response model."""
    id: str = Field(..., description="Unique prediction identifier")
    status: str = Field(default="completed", description="Prediction status")
    output_data: Optional[dict[str, Any]] = Field(None, description="Prediction output")
    latency_ms: Optional[int] = Field(None, description="Prediction latency in milliseconds")
    error_message: Optional[str] = Field(None, description="Error message if failed")

    class Config:
        from_attributes = True


class ModelBase(BaseModel):
    """Base model metadata."""
    name: str = Field(..., description="Model name")
    version: str = Field(..., description="Model version")
    framework: str = Field(..., description="ML framework (tensorflow, pytorch, sklearn)")
    description: Optional[str] = Field(None, description="Model description")
    endpoint: Optional[str] = Field(None, description="Model endpoint URL")


class ModelCreate(ModelBase):
    """Model for registering new models."""
    labels: Optional[dict[str, str]] = Field(default_factory=dict, description="Model labels")


class ModelResponse(ModelBase, TimestampMixin):
    """Model response."""
    id: str = Field(..., description="Unique model identifier")
    is_active: bool = Field(default=True, description="Whether model is active")
    labels: dict[str, str] = Field(default_factory=dict)

    class Config:
        from_attributes = True


class EvalResultBase(BaseModel):
    """Base evaluation result."""
    model_id: str = Field(..., description="Model identifier")
    dataset_name: str = Field(..., description="Dataset used for evaluation")
    metrics: dict[str, float] = Field(..., description="Evaluation metrics")


class EvalResultCreate(EvalResultBase):
    """Model for creating evaluation results."""
    eval_time_ms: int = Field(..., description="Evaluation time in milliseconds")
    metadata: Optional[dict[str, Any]] = Field(default_factory=dict, description="Additional metadata")


class EvalResultResponse(EvalResultBase, TimestampMixin):
    """Evaluation result response."""
    id: str = Field(..., description="Unique evaluation identifier")
    status: str = Field(default="completed", description="Evaluation status")
    eval_time_ms: int = Field(..., description="Evaluation time in milliseconds")
    error_message: Optional[str] = Field(None, description="Error message if failed")

    class Config:
        from_attributes = True


class MetricsResponse(BaseModel):
    """Metrics response model."""
    timestamp: datetime = Field(default_factory=datetime.utcnow, description="Metrics timestamp")
    total_predictions: int = Field(..., description="Total predictions")
    successful_predictions: int = Field(..., description="Successful predictions")
    failed_predictions: int = Field(..., description="Failed predictions")
    avg_latency_ms: float = Field(..., description="Average prediction latency")
    predictions_by_model: dict[str, int] = Field(default_factory=dict, description="Predictions per model")
    evaluations_total: int = Field(..., description="Total evaluations run")


class HealthResponse(BaseModel):
    """Health check response."""
    status: str = Field(..., description="Service status")
    version: str = Field(default="1.0.0", description="API version")
    timestamp: datetime = Field(default_factory=datetime.utcnow, description="Check timestamp")


class ErrorResponse(BaseModel):
    """Error response model."""
    error: str = Field(..., description="Error type")
    message: str = Field(..., description="Error message")
    details: Optional[dict[str, Any]] = Field(None, description="Additional error details")


class PaginatedResponse(BaseModel):
    """Generic paginated response."""
    items: list[Any] = Field(..., description="Items in current page")
    total: int = Field(..., description="Total items count")
    page: int = Field(..., description="Current page number")
    page_size: int = Field(..., description="Items per page")
    has_next: bool = Field(..., description="Whether there are more pages")