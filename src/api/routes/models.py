"""Model routes for AI Data Pipeline Platform."""

import uuid
from datetime import datetime
from typing import Optional

from fastapi import APIRouter, Depends, HTTPException, Query

from src.models.schemas import ModelCreate, ModelResponse, PaginatedResponse
from src.services.bigquery import BigQueryClient, MODELS_SCHEMA


router = APIRouter()


def get_bq_client() -> BigQueryClient:
    """Dependency to get BigQuery client."""
    return BigQueryClient()


def _row_to_model_response(row: dict) -> ModelResponse:
    """Convert a BigQuery row to ModelResponse."""
    return ModelResponse(
        id=row.get("id", ""),
        name=row.get("name", ""),
        version=row.get("version", ""),
        framework=row.get("framework", ""),
        description=row.get("description"),
        endpoint=row.get("endpoint"),
        is_active=row.get("is_active", True),
        labels=row.get("labels", {}),
        created_at=row.get("created_at", datetime.utcnow()),
        updated_at=row.get("updated_at", datetime.utcnow()),
    )


@router.get("/models", response_model=PaginatedResponse)
async def list_models(
    framework: Optional[str] = Query(None, description="Filter by framework"),
    is_active: Optional[bool] = Query(None, description="Filter by active status"),
    page: int = Query(1, ge=1, description="Page number"),
    page_size: int = Query(20, ge=1, le=100, description="Items per page"),
    bq_client: BigQueryClient = Depends(get_bq_client),
):
    """
    List all registered models.
    
    Results can be filtered by framework and active status.
    """
    conditions = ["1=1"]
    params = []
    
    if framework:
        conditions.append("framework = @framework")
        params.append(bq_query_param("framework", "STRING", framework))
    
    if is_active is not None:
        conditions.append("is_active = @is_active")
        params.append(bq_query_param("is_active", "BOOL", is_active))
    
    where_clause = " AND ".join(conditions)
    
    count_query = f"""
        SELECT COUNT(*) as total
        FROM `{bq_client.project_id}.ai_pipeline.models`
        WHERE {where_clause}
    """
    
    data_query = f"""
        SELECT * FROM `{bq_client.project_id}.ai_pipeline.models`
        WHERE {where_clause}
        ORDER BY created_at DESC
        LIMIT @limit OFFSET @offset
    """
    
    params.extend([
        bq_query_param("limit", "INT64", page_size),
        bq_query_param("offset", "INT64", (page - 1) * page_size),
    ])
    
    count_results = bq_client.query_results(count_query, params=params[:-2])
    total = count_results[0]["total"] if count_results else 0
    
    results = bq_client.query_results(data_query, params=params)
    
    items = [_row_to_model_response(row) for row in results]
    
    return PaginatedResponse(
        items=items,
        total=total,
        page=page,
        page_size=page_size,
        has_next=(page * page_size) < total,
    )


@router.post("/models", response_model=ModelResponse, status_code=201)
async def create_model(
    model: ModelCreate,
    bq_client: BigQueryClient = Depends(get_bq_client),
):
    """
    Register a new model in the platform.
    
    The model must have a unique name and version combination.
    """
    model_id = str(uuid.uuid4())
    now = datetime.utcnow()
    
    row = {
        "id": model_id,
        "name": model.name,
        "version": model.version,
        "framework": model.framework,
        "description": model.description,
        "endpoint": model.endpoint,
        "is_active": True,
        "labels": model.labels or {},
        "created_at": now.isoformat(),
        "updated_at": now.isoformat(),
    }
    
    try:
        errors = bq_client.insert_rows("ai_pipeline", "models", [row])
        if errors:
            raise HTTPException(
                status_code=500,
                detail=f"Failed to create model: {errors}"
            )
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
    
    return ModelResponse(
        id=model_id,
        name=model.name,
        version=model.version,
        framework=model.framework,
        description=model.description,
        endpoint=model.endpoint,
        is_active=True,
        labels=model.labels or {},
        created_at=now,
        updated_at=now,
    )


@router.get("/models/{model_id}", response_model=ModelResponse)
async def get_model(
    model_id: str,
    bq_client: BigQueryClient = Depends(get_bq_client),
):
    """
    Get a specific model by ID.
    
    Returns full model details including metadata and endpoint information.
    """
    query = f"""
        SELECT * FROM `{bq_client.project_id}.ai_pipeline.models`
        WHERE id = @model_id
    """
    
    params = [bq_query_param("model_id", "STRING", model_id)]
    results = bq_client.query_results(query, params=params)
    
    if not results:
        raise HTTPException(status_code=404, detail="Model not found")
    
    return _row_to_model_response(results[0])


def bq_query_param(name: str, type_: str, value):
    """Create a BigQuery query parameter."""
    from google.cloud.bigquery import ScalarQueryParameter
    return ScalarQueryParameter(name, type_, value)