"""Metrics routes for AI Data Pipeline Platform."""

from datetime import datetime
from typing import Optional

from fastapi import APIRouter, Depends, Query

from src.models.schemas import MetricsResponse
from src.services.analytics import AnalyticsService


router = APIRouter()


def get_analytics_service() -> AnalyticsService:
    """Dependency to get analytics service."""
    return AnalyticsService()


@router.get("/metrics", response_model=MetricsResponse)
async def get_metrics(
    model_id: Optional[str] = Query(None, description="Filter by model ID"),
    start_date: Optional[str] = Query(None, description="Start date (ISO format)"),
    end_date: Optional[str] = Query(None, description="End date (ISO format)"),
    service: AnalyticsService = Depends(get_analytics_service),
):
    """
    Get platform metrics and statistics.
    
    Returns aggregated metrics including prediction counts, latency,
    and success rates. Can be filtered by model and date range.
    """
    stats = service.get_prediction_stats(
        model_id=model_id,
        start_date=start_date,
        end_date=end_date,
    )
    
    predictions_by_model = {}
    try:
        model_counts = service.get_predictions_by_model(limit=100)
        for item in model_counts:
            predictions_by_model[item["model_id"]] = item["prediction_count"]
    except Exception:
        pass
    
    total_evals = 0
    try:
        model_perf = service.get_model_performance(limit=1000)
        total_evals = len(model_perf)
    except Exception:
        pass
    
    return MetricsResponse(
        timestamp=datetime.utcnow(),
        total_predictions=stats.get("total_predictions", 0),
        successful_predictions=stats.get("successful_predictions", 0),
        failed_predictions=stats.get("failed_predictions", 0),
        avg_latency_ms=stats.get("avg_latency_ms", 0.0),
        predictions_by_model=predictions_by_model,
        evaluations_total=total_evals,
    )


@router.get("/metrics/predictions-by-model")
async def get_predictions_by_model(
    limit: int = Query(100, ge=1, le=1000, description="Maximum results"),
    service: AnalyticsService = Depends(get_analytics_service),
):
    """
    Get prediction counts grouped by model.
    
    Returns a list of models with their prediction counts and success rates.
    """
    return service.get_predictions_by_model(limit=limit)


@router.get("/metrics/hourly-predictions")
async def get_hourly_predictions(
    hours: int = Query(24, ge=1, le=168, description="Number of hours to look back"),
    model_id: Optional[str] = Query(None, description="Filter by model ID"),
    service: AnalyticsService = Depends(get_analytics_service),
):
    """
    Get hourly prediction counts.
    
    Returns time series data of prediction counts grouped by hour.
    """
    return service.get_hourly_predictions(hours=hours, model_id=model_id)


@router.get("/metrics/latency-percentiles")
async def get_latency_percentiles(
    model_id: Optional[str] = Query(None, description="Filter by model ID"),
    percentiles: Optional[str] = Query("50,90,95,99", description="Comma-separated percentiles"),
    service: AnalyticsService = Depends(get_analytics_service),
):
    """
    Get latency percentiles for predictions.
    
    Returns latency values at specified percentiles (50, 90, 95, 99 by default).
    """
    p_list = [int(p.strip()) for p in percentiles.split(",")]
    return service.get_latency_percentiles(model_id=model_id, percentiles=p_list)


@router.get("/metrics/model-performance")
async def get_model_performance(
    limit: int = Query(100, ge=1, le=1000, description="Maximum results"),
    service: AnalyticsService = Depends(get_analytics_service),
):
    """
    Get model performance metrics from evaluation results.
    
    Returns the latest evaluation metrics for all models.
    """
    return service.get_model_performance(limit=limit)


@router.get("/metrics/evaluation-trend")
async def get_evaluation_trend(
    model_id: str = Query(..., description="Model ID"),
    metric_name: str = Query("accuracy", description="Metric to track"),
    limit: int = Query(30, ge=1, le=100, description="Number of data points"),
    service: AnalyticsService = Depends(get_analytics_service),
):
    """
    Get evaluation metric trend over time.
    
    Returns historical values of a specific metric for a model.
    """
    return service.get_evaluation_trend(
        model_id=model_id,
        metric_name=metric_name,
        limit=limit,
    )