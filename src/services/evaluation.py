"""Evaluation service for AI Data Pipeline Platform."""

import os
import uuid
from datetime import datetime
from typing import Any, Optional

from google.cloud import bigquery

from src.services.bigquery import BigQueryClient, EVAL_RESULTS_SCHEMA, MODELS_SCHEMA


class EvaluationService:
    """Service for managing model evaluations."""
    
    def __init__(self, bq_client: Optional[BigQueryClient] = None):
        """Initialize evaluation service."""
        self.bq_client = bq_client or BigQueryClient()
        self.dataset = os.getenv("BQ_DATASET", "ai_pipeline")
    
    def create_eval_result(
        self,
        model_id: str,
        dataset_name: str,
        metrics: dict[str, float],
        eval_time_ms: int,
        metadata: Optional[dict[str, Any]] = None,
        status: str = "completed",
        error_message: Optional[str] = None,
    ) -> dict[str, Any]:
        """Create a new evaluation result."""
        eval_id = str(uuid.uuid4())
        now = datetime.utcnow()
        
        row = {
            "id": eval_id,
            "model_id": model_id,
            "dataset_name": dataset_name,
            "metrics": metrics,
            "eval_time_ms": eval_time_ms,
            "status": status,
            "error_message": error_message,
            "metadata": metadata or {},
            "created_at": now.isoformat(),
            "updated_at": now.isoformat(),
        }
        
        errors = self.bq_client.insert_rows(self.dataset, "eval_results", [row])
        if errors:
            raise Exception(f"Failed to insert eval result: {errors}")
        
        return row
    
    def get_eval_result(self, eval_id: str) -> Optional[dict[str, Any]]:
        """Get an evaluation result by ID."""
        query = """
            SELECT * FROM `{project}.{dataset}.eval_results`
            WHERE id = @eval_id
        """.format(project=self.bq_client.project_id, dataset=self.dataset)
        
        params = [bigquery.StructQueryParameter("eval_id", "STRING", eval_id)]
        results = self.bq_client.query_results(query, params=params)
        
        return results[0] if results else None
    
    def list_eval_results(
        self,
        model_id: Optional[str] = None,
        status: Optional[str] = None,
        limit: int = 100,
        offset: int = 0,
    ) -> list[dict[str, Any]]:
        """List evaluation results with optional filters."""
        conditions = ["1=1"]
        params = []
        
        if model_id:
            conditions.append("model_id = @model_id")
            params.append(bigquery.StructQueryParameter("model_id", "STRING", model_id))
        
        if status:
            conditions.append("status = @status")
            params.append(bigquery.StructQueryParameter("status", "STRING", status))
        
        where_clause = " AND ".join(conditions)
        
        query = """
            SELECT * FROM `{project}.{dataset}.eval_results`
            WHERE {where_clause}
            ORDER BY created_at DESC
            LIMIT @limit OFFSET @offset
        """.format(
            project=self.bq_client.project_id,
            dataset=self.dataset,
            where_clause=where_clause,
        )
        
        params.extend([
            bigquery.StructQueryParameter("limit", "INT64", limit),
            bigquery.StructQueryParameter("offset", "INT64", offset),
        ])
        
        return self.bq_client.query_results(query, params=params)
    
    def get_latest_eval_for_model(self, model_id: str) -> Optional[dict[str, Any]]:
        """Get the latest evaluation result for a model."""
        query = """
            SELECT * FROM `{project}.{dataset}.eval_results`
            WHERE model_id = @model_id
            ORDER BY created_at DESC
            LIMIT 1
        """.format(project=self.bq_client.project_id, dataset=self.dataset)
        
        params = [bigquery.StructQueryParameter("model_id", "STRING", model_id)]
        results = self.bq_client.query_results(query, params=params)
        
        return results[0] if results else None
    
    def get_model_metrics_summary(self, model_id: str) -> dict[str, Any]:
        """Get summary statistics for all evaluations of a model."""
        query = """
            SELECT
                COUNT(*) as total_evals,
                COUNTIF(status = 'completed') as successful_evals,
                COUNTIF(status = 'failed') as failed_evals,
                AVG(eval_time_ms) as avg_eval_time_ms,
                MIN(created_at) as first_eval,
                MAX(created_at) as last_eval
            FROM `{project}.{dataset}.eval_results`
            WHERE model_id = @model_id
        """.format(project=self.bq_client.project_id, dataset=self.dataset)
        
        params = [bigquery.StructQueryParameter("model_id", "STRING", model_id)]
        results = self.bq_client.query_results(query, params=params)
        
        if results:
            row = results[0]
            return {
                "total_evals": row["total_evals"],
                "successful_evals": row["successful_evals"],
                "failed_evals": row["failed_evals"],
                "avg_eval_time_ms": float(row["avg_eval_time_ms"]) if row["avg_eval_time_ms"] else 0.0,
                "first_eval": row["first_eval"].isoformat() if row["first_eval"] else None,
                "last_eval": row["last_eval"].isoformat() if row["last_eval"] else None,
            }
        
        return {
            "total_evals": 0,
            "successful_evals": 0,
            "failed_evals": 0,
            "avg_eval_time_ms": 0.0,
            "first_eval": None,
            "last_eval": None,
        }
    
    def compare_models(
        self,
        model_ids: list[str],
        metric_name: str = "accuracy",
    ) -> list[dict[str, Any]]:
        """Compare metrics across multiple models."""
        if not model_ids:
            return []
        
        model_ids_param = ",".join([f"'{mid}'" for mid in model_ids])
        
        query = """
            SELECT
                model_id,
                metrics,
                created_at
            FROM `{project}.{dataset}.eval_results`
            WHERE model_id IN ({model_ids})
            AND metrics IS NOT NULL
            ORDER BY created_at DESC
        """.format(
            project=self.bq_client.project_id,
            dataset=self.dataset,
            model_ids=model_ids_param,
        )
        
        results = self.bq_client.query_results(query)
        
        latest_by_model = {}
        for row in results:
            model_id = row["model_id"]
            if model_id not in latest_by_model:
                latest_by_model[model_id] = row
        
        comparison = []
        for model_id in model_ids:
            if model_id in latest_by_model:
                row = latest_by_model[model_id]
                metrics = row["metrics"] or {}
                comparison.append({
                    "model_id": model_id,
                    "metric_value": metrics.get(metric_name),
                    "all_metrics": metrics,
                    "evaluated_at": row["created_at"].isoformat() if row["created_at"] else None,
                })
        
        return comparison
    
    def run_evaluation(
        self,
        model_id: str,
        test_data: list[dict[str, Any]],
        ground_truth: list[Any],
        eval_config: Optional[dict[str, Any]] = None,
    ) -> dict[str, Any]:
        """Run evaluation on test data against ground truth."""
        import time
        
        start_time = time.time()
        
        eval_config = eval_config or {}
        supported_metrics = ["accuracy", "precision", "recall", "f1", "mae", "rmse"]
        
        predictions = [item.get("prediction") for item in test_data]
        
        metrics = {}
        for metric in supported_metrics:
            if metric in eval_config.get("metrics", supported_metrics):
                if metric == "accuracy":
                    correct = sum(1 for p, t in zip(predictions, ground_truth) if p == t)
                    metrics[metric] = correct / len(predictions) if predictions else 0.0
                elif metric in ["mae", "rmse"]:
                    errors = [abs(p - t) for p, t in zip(predictions, ground_truth) if isinstance(p, (int, float)) and isinstance(t, (int, float))]
                    if errors:
                        if metric == "mae":
                            metrics[metric] = sum(errors) / len(errors)
                        else:
                            metrics[metric] = (sum(e**2 for e in errors) / len(errors)) ** 0.5
                    else:
                        metrics[metric] = 0.0
        
        eval_time_ms = int((time.time() - start_time) * 1000)
        
        return self.create_eval_result(
            model_id=model_id,
            dataset_name=eval_config.get("dataset_name", "test_dataset"),
            metrics=metrics,
            eval_time_ms=eval_time_ms,
            metadata={"test_size": len(test_data)},
            status="completed",
        )


def get_default_evaluation_service() -> EvaluationService:
    """Get default evaluation service instance."""
    return EvaluationService()