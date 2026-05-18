#!/usr/bin/env python3
"""Standalone Evaluation Script for AI Data Pipeline Platform.

This script runs model evaluations against test data and stores
the results in BigQuery.
"""

import argparse
import json
import logging
import os
import time
import uuid
from datetime import datetime
from typing import Any, Optional

from google.cloud import bigquery


logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)


PROJECT_ID = os.getenv("GCP_PROJECT_ID", "your-project-id")
DATASET = os.getenv("BQ_DATASET", "ai_pipeline")
LOCATION = os.getenv("BQ_LOCATION", "US")


def get_bq_client():
    """Get BigQuery client."""
    return bigquery.Client(project=PROJECT_ID, location=LOCATION)


def load_test_data(dataset_name: str) -> tuple[list, list]:
    """
    Load test data from BigQuery.
    
    Args:
        dataset_name: Name of the test dataset
        
    Returns:
        Tuple of (predictions, ground_truth) lists
    """
    client = get_bq_client()
    
    query = f"""
        SELECT input_data, ground_truth
        FROM `{PROJECT_ID}.{DATASET}.test_sets`
        WHERE dataset_name = @dataset_name
    """
    
    params = [bigquery.StructQueryParameter("dataset_name", "STRING", dataset_name)]
    
    results = list(client.query(query, job_config=bigquery.QueryJobConfig(query_parameters=params)).result())
    
    predictions = [row.input_data.get("prediction") if isinstance(row.input_data, dict) else None for row in results]
    ground_truth = [row.ground_truth for row in results]
    
    return predictions, ground_truth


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
    
    correct = 0
    for p, t in zip(predictions, ground_truth):
        if str(p) == str(t):
            correct += 1
    
    total = len(predictions)
    accuracy = correct / total if total > 0 else 0.0
    
    true_positives = sum(1 for p, t in zip(predictions, ground_truth) if str(p) == "1" and str(t) == "1")
    predicted_positives = sum(1 for p in predictions if str(p) == "1")
    actual_positives = sum(1 for t in ground_truth if str(t) == "1")
    
    precision = true_positives / predicted_positives if predicted_positives > 0 else 0.0
    recall = true_positives / actual_positives if actual_positives > 0 else 0.0
    f1 = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0.0
    
    return {
        "accuracy": round(accuracy, 4),
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1": round(f1, 4),
    }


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
    client = get_bq_client()
    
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
    
    errors = client.insert_rows(f"{PROJECT_ID}.{DATASET}.eval_results", [row])
    if errors:
        raise Exception(f"Failed to store eval result: {errors}")
    
    return eval_id


def run_evaluation(
    model_id: str,
    dataset_name: str,
    show_predictions: bool = False,
) -> dict[str, Any]:
    """
    Run evaluation for a model.
    
    Args:
        model_id: Model to evaluate
        dataset_name: Test dataset to use
        show_predictions: Whether to print individual predictions
        
    Returns:
        Evaluation result with metrics
    """
    logger.info(f"Starting evaluation for model {model_id} on dataset {dataset_name}")
    
    start_time = time.time()
    
    predictions, ground_truth = load_test_data(dataset_name)
    
    if not predictions:
        return {
            "model_id": model_id,
            "dataset_name": dataset_name,
            "status": "failed",
            "error": "No test data found",
        }
    
    if show_predictions:
        logger.info(f"Loaded {len(predictions)} test cases")
        for i, (pred, truth) in enumerate(zip(predictions, ground_truth)):
            logger.info(f"  Case {i+1}: prediction={pred}, ground_truth={truth}")
    
    metrics = compute_metrics(predictions, ground_truth)
    
    eval_time_ms = int((time.time() - start_time) * 1000)
    
    eval_id = store_eval_result(
        model_id=model_id,
        dataset_name=dataset_name,
        metrics=metrics,
        eval_time_ms=eval_time_ms,
        metadata={"test_size": len(predictions)},
    )
    
    result = {
        "id": eval_id,
        "model_id": model_id,
        "dataset_name": dataset_name,
        "metrics": metrics,
        "eval_time_ms": eval_time_ms,
        "status": "completed",
    }
    
    logger.info(f"Evaluation complete: {json.dumps(result, indent=2)}")
    
    return result


def compare_models(model_ids: list[str], dataset_name: str) -> list[dict]:
    """
    Compare metrics across multiple models.
    
    Args:
        model_ids: List of model IDs to compare
        dataset_name: Test dataset to use
        
    Returns:
        List of comparison results
    """
    results = []
    
    for model_id in model_ids:
        result = run_evaluation(model_id, dataset_name)
        results.append(result)
    
    print("\n" + "=" * 60)
    print("Model Comparison Summary")
    print("=" * 60)
    print(f"{'Model ID':<30} {'Accuracy':<12} {'F1':<12}")
    print("-" * 60)
    
    for result in results:
        metrics = result.get("metrics", {})
        print(f"{result['model_id']:<30} {metrics.get('accuracy', 0):<12.4f} {metrics.get('f1', 0):<12.4f}")
    
    print("=" * 60)
    
    return results


def main():
    """Main CLI entry point."""
    parser = argparse.ArgumentParser(description="Standalone Evaluation Script")
    
    parser.add_argument("--model-id", help="Model ID to evaluate")
    parser.add_argument("--dataset", default="test_dataset", help="Test dataset name")
    parser.add_argument("--compare", nargs="+", help="Compare multiple models")
    parser.add_argument("--show-predictions", action="store_true", help="Show individual predictions")
    
    args = parser.parse_args()
    
    if args.compare:
        compare_models(args.compare, args.dataset)
    elif args.model_id:
        run_evaluation(args.model_id, args.dataset, args.show_predictions)
    else:
        parser.print_help()
        sys.exit(1)


if __name__ == "__main__":
    main()