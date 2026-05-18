"""Cloud Function: Evaluation Pipeline.

This Cloud Function runs the model evaluation pipeline,
computing metrics and storing results in BigQuery.
"""

import json
import logging
import os
from datetime import datetime
from typing import Any, Optional

from google.cloud import bigquery


logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


PROJECT_ID = os.getenv("GCP_PROJECT_ID", "your-project-id")
BQ_DATASET = os.getenv("BQ_DATASET", "ai_pipeline")
BQ_LOCATION = os.getenv("BQ_LOCATION", "US")


bq_client = None


def get_bq_client():
    """Get BigQuery client (cached)."""
    global bq_client
    if bq_client is None:
        bq_client = bigquery.Client(project=PROJECT_ID, location=BQ_LOCATION)
    return bq_client


def compute_metrics(predictions: list, ground_truth: list) -> dict[str, float]:
    """
    Compute evaluation metrics.
    
    Args:
        predictions: List of model predictions
        ground_truth: List of true values
        
    Returns:
        Dictionary of metric names and values
    """
    if not predictions or not ground_truth:
        return {"accuracy": 0.0, "precision": 0.0, "recall": 0.0, "f1": 0.0}
    
    correct = sum(1 for p, t in zip(predictions, ground_truth) if p == t)
    total = len(predictions)
    
    accuracy = correct / total if total > 0 else 0.0
    
    true_positives = sum(1 for p, t in zip(predictions, ground_truth) if p == t == 1)
    predicted_positives = sum(1 for p in predictions if p == 1)
    actual_positives = sum(1 for t in ground_truth if t == 1)
    
    precision = true_positives / predicted_positives if predicted_positives > 0 else 0.0
    recall = true_positives / actual_positives if actual_positives > 0 else 0.0
    f1 = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0.0
    
    return {
        "accuracy": round(accuracy, 4),
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1": round(f1, 4),
    }


def get_test_data(model_id: str, dataset_name: str) -> tuple[list, list]:
    """
    Retrieve test data from BigQuery.
    
    Args:
        model_id: Model identifier
        dataset_name: Name of the test dataset
        
    Returns:
        Tuple of (predictions, ground_truth) lists
    """
    bq_client = get_bq_client()
    
    query = f"""
        SELECT prediction, ground_truth
        FROM `{PROJECT_ID}.{BQ_DATASET}.test_sets`
        WHERE dataset_name = @dataset_name
    """
    
    params = [
        bigquery.StructQueryParameter("dataset_name", "STRING", dataset_name)
    ]
    
    query_job = bq_client.query(query, job_config=bigquery.QueryJobConfig(query_parameters=params))
    results = list(query_job.result())
    
    predictions = [row.prediction for row in results]
    ground_truth = [row.ground_truth for row in results]
    
    return predictions, ground_truth


def store_eval_result(
    model_id: str,
    dataset_name: str,
    metrics: dict[str, float],
    eval_time_ms: int,
    metadata: Optional[dict] = None,
) -> str:
    """
    Store evaluation result in BigQuery.
    
    Args:
        model_id: Model identifier
        dataset_name: Dataset used for evaluation
        metrics: Computed metrics
        eval_time_ms: Evaluation time in milliseconds
        metadata: Additional metadata
        
    Returns:
        Evaluation result ID
    """
    import uuid
    
    bq_client = get_bq_client()
    
    eval_id = str(uuid.uuid4())
    now = datetime.utcnow()
    
    row = {
        "id": eval_id,
        "model_id": model_id,
        "dataset_name": dataset_name,
        "metrics": metrics,
        "eval_time_ms": eval_time_ms,
        "status": "completed",
        "metadata": metadata or {},
        "created_at": now.isoformat(),
        "updated_at": now.isoformat(),
    }
    
    errors = bq_client.insert_rows(f"{PROJECT_ID}.{BQ_DATASET}.eval_results", [row])
    if errors:
        raise Exception(f"Failed to store eval result: {errors}")
    
    return eval_id


def run_evaluation(model_id: str, dataset_name: str) -> dict[str, Any]:
    """
    Run full evaluation pipeline for a model.
    
    Args:
        model_id: Model to evaluate
        dataset_name: Test dataset to use
        
    Returns:
        Evaluation result with metrics
    """
    import time
    
    logger.info(f"Starting evaluation for model {model_id} on dataset {dataset_name}")
    
    start_time = time.time()
    
    predictions, ground_truth = get_test_data(model_id, dataset_name)
    
    if not predictions:
        return {
            "model_id": model_id,
            "dataset_name": dataset_name,
            "status": "failed",
            "error": "No test data found",
        }
    
    metrics = compute_metrics(predictions, ground_truth)
    
    eval_time_ms = int((time.time() - start_time) * 1000)
    
    eval_id = store_eval_result(
        model_id=model_id,
        dataset_name=dataset_name,
        metrics=metrics,
        eval_time_ms=eval_time_ms,
        metadata={"test_size": len(predictions)},
    )
    
    logger.info(f"Evaluation complete: {eval_id}, metrics={metrics}")
    
    return {
        "id": eval_id,
        "model_id": model_id,
        "dataset_name": dataset_name,
        "metrics": metrics,
        "eval_time_ms": eval_time_ms,
        "status": "completed",
    }


def main(event, context) -> dict[str, Any]:
    """
    Entry point for Cloud Function.
    
    Expects event data with model_id and dataset_name.
    """
    del context
    
    if isinstance(event, str):
        data = json.loads(event)
    else:
        data = event.get("data", {}) if isinstance(event, dict) else event or {}
    
    if isinstance(data, dict):
        model_id = data.get("model_id")
        dataset_name = data.get("dataset_name")
    else:
        model_id = None
        dataset_name = None
    
    if not model_id or not dataset_name:
        return {
            "status": "error",
            "message": "model_id and dataset_name are required",
        }
    
    try:
        result = run_evaluation(model_id, dataset_name)
        return result
    except Exception as e:
        logger.error(f"Evaluation failed: {str(e)}")
        return {
            "model_id": model_id,
            "dataset_name": dataset_name,
            "status": "failed",
            "error": str(e),
        }


if __name__ == "__main__":
    test_event = {
        "model_id": "test-model-1",
        "dataset_name": "test_dataset",
    }
    result = main(test_event, None)
    print(json.dumps(result, indent=2))