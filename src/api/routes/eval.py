"""Evaluation routes for AI Data Pipeline Platform."""

from datetime import datetime
from typing import Optional

from fastapi import APIRouter, Depends, HTTPException, Query

from src.models.schemas import EvalResultCreate, EvalResultResponse, PaginatedResponse
from src.services.evaluation import EvaluationService


router = APIRouter()


def get_eval_service() -> EvaluationService:
    """Dependency to get evaluation service."""
    return EvaluationService()


@router.post("/eval-results", response_model=EvalResultResponse, status_code=201)
async def create_eval_result(
    eval_result: EvalResultCreate,
    service: EvaluationService = Depends(get_eval_service),
):
    """
    Submit a new evaluation result.
    
    Records the metrics from a model evaluation run against a dataset.
    """
    try:
        result = service.create_eval_result(
            model_id=eval_result.model_id,
            dataset_name=eval_result.dataset_name,
            metrics=eval_result.metrics,
            eval_time_ms=eval_result.eval_time_ms,
            metadata=eval_result.metadata,
            status="completed",
        )
        
        return EvalResultResponse(
            id=result["id"],
            model_id=result["model_id"],
            dataset_name=result["dataset_name"],
            metrics=result["metrics"],
            eval_time_ms=result["eval_time_ms"],
            status=result["status"],
            metadata=result.get("metadata"),
            created_at=datetime.fromisoformat(result["created_at"]),
            updated_at=datetime.fromisoformat(result["updated_at"]),
        )
    
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/eval-results", response_model=PaginatedResponse)
async def list_eval_results(
    model_id: Optional[str] = Query(None, description="Filter by model ID"),
    status: Optional[str] = Query(None, description="Filter by status"),
    page: int = Query(1, ge=1, description="Page number"),
    page_size: int = Query(20, ge=1, le=100, description="Items per page"),
    service: EvaluationService = Depends(get_eval_service),
):
    """
    List evaluation results with optional filters.
    
    Results are paginated and ordered by creation time (newest first).
    """
    offset = (page - 1) * page_size
    
    results = service.list_eval_results(
        model_id=model_id,
        status=status,
        limit=page_size,
        offset=offset,
    )
    
    items = []
    for row in results:
        items.append(EvalResultResponse(
            id=row.get("id", ""),
            model_id=row.get("model_id", ""),
            dataset_name=row.get("dataset_name", ""),
            metrics=row.get("metrics", {}),
            eval_time_ms=row.get("eval_time_ms", 0),
            status=row.get("status", "unknown"),
            error_message=row.get("error_message"),
            metadata=row.get("metadata"),
            created_at=row.get("created_at", datetime.utcnow()),
            updated_at=row.get("updated_at", datetime.utcnow()),
        ))
    
    total = len(items)
    
    return PaginatedResponse(
        items=items,
        total=total,
        page=page,
        page_size=page_size,
        has_next=(offset + len(results)) < total,
    )


@router.get("/eval-results/{eval_id}", response_model=EvalResultResponse)
async def get_eval_result(
    eval_id: str,
    service: EvaluationService = Depends(get_eval_service),
):
    """
    Get a specific evaluation result by ID.
    
    Returns full evaluation details including metrics and metadata.
    """
    result = service.get_eval_result(eval_id)
    
    if not result:
        raise HTTPException(status_code=404, detail="Evaluation result not found")
    
    return EvalResultResponse(
        id=result.get("id", ""),
        model_id=result.get("model_id", ""),
        dataset_name=result.get("dataset_name", ""),
        metrics=result.get("metrics", {}),
        eval_time_ms=result.get("eval_time_ms", 0),
        status=result.get("status", "unknown"),
        error_message=result.get("error_message"),
        metadata=result.get("metadata"),
        created_at=result.get("created_at", datetime.utcnow()),
        updated_at=result.get("updated_at", datetime.utcnow()),
    )


@router.get("/models/{model_id}/eval-summary")
async def get_model_eval_summary(
    model_id: str,
    service: EvaluationService = Depends(get_eval_service),
):
    """
    Get evaluation summary for a specific model.
    
    Returns aggregate statistics across all evaluations for the model.
    """
    summary = service.get_model_metrics_summary(model_id)
    return summary


@router.post("/models/{model_id}/evaluate")
async def run_evaluation(
    model_id: str,
    test_data: list[dict],
    ground_truth: list,
    eval_config: Optional[dict] = None,
    service: EvaluationService = Depends(get_eval_service),
):
    """
    Run evaluation on test data.
    
    Compares predictions against ground truth and computes metrics.
    """
    result = service.run_evaluation(
        model_id=model_id,
        test_data=test_data,
        ground_truth=ground_truth,
        eval_config=eval_config or {},
    )
    
    return result