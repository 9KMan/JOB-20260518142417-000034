"""Analytics queries service for AI Data Pipeline Platform."""

import os
from typing import Any, Optional

from google.cloud import bigquery
from google.cloud.bigquery import ScalarQueryParameter, StructQueryParameter


class AnalyticsService:
    """Service for analytics queries on prediction data."""
    
    def __init__(self, project_id: Optional[str] = None):
        """Initialize analytics service."""
        self.project_id = project_id or os.getenv("GCP_PROJECT_ID", "your-project-id")
        self.location = os.getenv("BQ_LOCATION", "US")
        self.client = bigquery.Client(project=self.project_id, location=self.location)
        self.dataset = os.getenv("BQ_DATASET", "ai_pipeline")
    
    def get_prediction_stats(
        self,
        model_id: Optional[str] = None,
        start_date: Optional[str] = None,
        end_date: Optional[str] = None,
    ) -> dict[str, Any]:
        """Get prediction statistics."""
        conditions = ["1=1"]
        params = []
        
        if model_id:
            conditions.append("model_id = @model_id")
            params.append(ScalarQueryParameter("model_id", "STRING", model_id))
        
        if start_date:
            conditions.append("created_at >= @start_date")
            params.append(ScalarQueryParameter("start_date", "TIMESTAMP", start_date))
        
        if end_date:
            conditions.append("created_at <= @end_date")
            params.append(ScalarQueryParameter("end_date", "TIMESTAMP", end_date))
        
        where_clause = " AND ".join(conditions)
        
        query = f"""
            SELECT
                COUNT(*) as total_predictions,
                COUNTIF(status = 'completed') as successful_predictions,
                COUNTIF(status = 'failed') as failed_predictions,
                AVG(latency_ms) as avg_latency_ms,
                MIN(created_at) as earliest_prediction,
                MAX(created_at) as latest_prediction
            FROM `{self.project_id}.{self.dataset}.predictions`
            WHERE {where_clause}
        """
        
        job_config = bigquery.QueryJobConfig(query_parameters=params)
        query_job = self.client.query(query, job_config=job_config)
        results = list(query_job.result())
        
        if results:
            row = results[0]
            return {
                "total_predictions": row.total_predictions,
                "successful_predictions": row.successful_predictions,
                "failed_predictions": row.failed_predictions,
                "avg_latency_ms": float(row.avg_latency_ms) if row.avg_latency_ms else 0.0,
                "earliest_prediction": row.earliest_prediction.isoformat() if row.earliest_prediction else None,
                "latest_prediction": row.latest_prediction.isoformat() if row.latest_prediction else None,
            }
        
        return {
            "total_predictions": 0,
            "successful_predictions": 0,
            "failed_predictions": 0,
            "avg_latency_ms": 0.0,
            "earliest_prediction": None,
            "latest_prediction": None,
        }
    
    def get_predictions_by_model(self, limit: int = 100) -> list[dict[str, Any]]:
        """Get prediction counts grouped by model."""
        query = f"""
            SELECT
                model_id,
                COUNT(*) as prediction_count,
                COUNTIF(status = 'completed') as successful,
                COUNTIF(status = 'failed') as failed,
                AVG(latency_ms) as avg_latency_ms
            FROM `{self.project_id}.{self.dataset}.predictions`
            GROUP BY model_id
            ORDER BY prediction_count DESC
            LIMIT @limit
        """
        
        job_config = bigquery.QueryJobConfig(
            query_parameters=[ScalarQueryParameter("limit", "INT64", limit)]
        )
        query_job = self.client.query(query, job_config=job_config)
        
        return [
            {
                "model_id": row.model_id,
                "prediction_count": row.prediction_count,
                "successful": row.successful,
                "failed": row.failed,
                "avg_latency_ms": float(row.avg_latency_ms) if row.avg_latency_ms else 0.0,
            }
            for row in query_job.result()
        ]
    
    def get_predictions_by_status(self, limit: int = 100) -> list[dict[str, Any]]:
        """Get prediction counts grouped by status."""
        query = f"""
            SELECT
                status,
                COUNT(*) as count,
                AVG(latency_ms) as avg_latency_ms
            FROM `{self.project_id}.{self.dataset}.predictions`
            GROUP BY status
            ORDER BY count DESC
            LIMIT @limit
        """
        
        job_config = bigquery.QueryJobConfig(
            query_parameters=[ScalarQueryParameter("limit", "INT64", limit)]
        )
        query_job = self.client.query(query, job_config=job_config)
        
        return [
            {
                "status": row.status,
                "count": row.count,
                "avg_latency_ms": float(row.avg_latency_ms) if row.avg_latency_ms else 0.0,
            }
            for row in query_job.result()
        ]
    
    def get_hourly_predictions(
        self,
        hours: int = 24,
        model_id: Optional[str] = None,
    ) -> list[dict[str, Any]]:
        """Get hourly prediction counts for the specified hours."""
        conditions = ["1=1"]
        params = [
            ScalarQueryParameter("hours", "INT64", hours),
        ]
        
        if model_id:
            conditions.append("model_id = @model_id")
            params.append(ScalarQueryParameter("model_id", "STRING", model_id))
        
        where_clause = " AND ".join(conditions)
        
        query = f"""
            SELECT
                TIMESTAMP_TRUNC(created_at, HOUR) as hour,
                COUNT(*) as prediction_count,
                COUNTIF(status = 'completed') as successful,
                COUNTIF(status = 'failed') as failed
            FROM `{self.project_id}.{self.dataset}.predictions`
            WHERE {where_clause}
            AND created_at >= TIMESTAMP_SUB(CURRENT_TIMESTAMP(), INTERVAL @hours HOUR)
            GROUP BY hour
            ORDER BY hour ASC
        """
        
        job_config = bigquery.QueryJobConfig(query_parameters=params)
        query_job = self.client.query(query, job_config=job_config)
        
        return [
            {
                "hour": row.hour.isoformat() if row.hour else None,
                "prediction_count": row.prediction_count,
                "successful": row.successful,
                "failed": row.failed,
            }
            for row in query_job.result()
        ]
    
    def get_model_performance(self, limit: int = 100) -> list[dict[str, Any]]:
        """Get model performance metrics from evaluation results."""
        query = f"""
            SELECT
                e.model_id,
                m.name as model_name,
                m.version as model_version,
                e.dataset_name,
                e.metrics,
                e.eval_time_ms,
                e.status,
                e.created_at
            FROM `{self.project_id}.{self.dataset}.eval_results` e
            LEFT JOIN `{self.project_id}.{self.dataset}.models` m
                ON e.model_id = m.id
            ORDER BY e.created_at DESC
            LIMIT @limit
        """
        
        job_config = bigquery.QueryJobConfig(
            query_parameters=[ScalarQueryParameter("limit", "INT64", limit)]
        )
        query_job = self.client.query(query, job_config=job_config)
        
        return [
            {
                "model_id": row.model_id,
                "model_name": row.model_name,
                "model_version": row.model_version,
                "dataset_name": row.dataset_name,
                "metrics": row.metrics,
                "eval_time_ms": row.eval_time_ms,
                "status": row.status,
                "created_at": row.created_at.isoformat() if row.created_at else None,
            }
            for row in query_job.result()
        ]
    
    def get_latency_percentiles(
        self,
        model_id: Optional[str] = None,
        percentiles: Optional[list[float]] = None,
    ) -> dict[str, Any]:
        """Get latency percentiles for predictions."""
        if percentiles is None:
            percentiles = [50, 90, 95, 99]
        
        conditions = ["1=1"]
        params = []
        
        if model_id:
            conditions.append("model_id = @model_id")
            params.append(ScalarQueryParameter("model_id", "STRING", model_id))
        
        where_clause = " AND ".join(conditions)
        
        percentile_exprs = []
        for p in percentiles:
            percentile_exprs.append(
                f"APPROX_QUANTILES(latency_ms, 100)[OFFSET({p})] as p{p}"
            )
        
        query = f"""
            SELECT
                {', '.join(percentile_exprs)}
            FROM `{self.project_id}.{self.dataset}.predictions`
            WHERE {where_clause}
            AND status = 'completed'
        """
        
        job_config = bigquery.QueryJobConfig(query_parameters=params)
        query_job = self.client.query(query, job_config=job_config)
        results = list(query_job.result())
        
        if results:
            row = results[0]
            return {f"p{p}": int(getattr(row, f"p{p}")) for p in percentiles}
        
        return {f"p{p}": 0 for p in percentiles}
    
    def get_evaluation_trend(
        self,
        model_id: str,
        metric_name: str = "accuracy",
        limit: int = 30,
    ) -> list[dict[str, Any]]:
        """Get evaluation metric trend over time."""
        query = f"""
            SELECT
                created_at,
                metrics,
                dataset_name
            FROM `{self.project_id}.{self.dataset}.eval_results`
            WHERE model_id = @model_id
            ORDER BY created_at DESC
            LIMIT @limit
        """
        
        job_config = bigquery.QueryJobConfig(
            query_parameters=[
                ScalarQueryParameter("model_id", "STRING", model_id),
                ScalarQueryParameter("limit", "INT64", limit),
            ]
        )
        query_job = self.client.query(query, job_config=job_config)
        
        trend = []
        for row in query_job.result():
            metrics = row.metrics or {}
            if metric_name in metrics:
                trend.append({
                    "created_at": row.created_at.isoformat() if row.created_at else None,
                    "metric_value": metrics[metric_name],
                    "dataset_name": row.dataset_name,
                })
        
        return list(reversed(trend))


def get_default_analytics_service() -> AnalyticsService:
    """Get default analytics service instance."""
    return AnalyticsService()