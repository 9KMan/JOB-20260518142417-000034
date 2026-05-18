#!/usr/bin/env python3
"""Dashboard Queries for AI Data Pipeline Platform.

This script contains common queries used for building dashboards
and generating reports.
"""

import logging
import os

from google.cloud import bigquery
from google.cloud.bigquery import ScalarQueryParameter


logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)


PROJECT_ID = os.getenv("GCP_PROJECT_ID", "your-project-id")
DATASET = os.getenv("BQ_DATASET", "ai_pipeline")
LOCATION = os.getenv("BQ_LOCATION", "US")


def get_bq_client():
    """Get BigQuery client."""
    return bigquery.Client(project=PROJECT_ID, location=LOCATION)


def get_prediction_summary(days: int = 7) -> dict:
    """Get summary of predictions for the last N days."""
    client = get_bq_client()
    
    query = f"""
        SELECT
            COUNT(*) as total_predictions,
            COUNTIF(status = 'completed') as successful,
            COUNTIF(status = 'failed') as failed,
            AVG(latency_ms) as avg_latency,
            MAX(created_at) as last_prediction
        FROM `{PROJECT_ID}.{DATASET}.predictions`
        WHERE created_at >= TIMESTAMP_SUB(CURRENT_TIMESTAMP(), INTERVAL @days DAY)
    """
    
    params = [ScalarQueryParameter("days", "INT64", days)]
    
    results = list(client.query(query, job_config=bigquery.QueryJobConfig(query_parameters=params)).result())
    
    if results:
        row = results[0]
        return {
            "total": row.total_predictions,
            "successful": row.successful,
            "failed": row.failed,
            "avg_latency_ms": float(row.avg_latency) if row.avg_latency else 0,
            "last_prediction": row.last_prediction.isoformat() if row.last_prediction else None,
        }
    
    return {"total": 0, "successful": 0, "failed": 0, "avg_latency_ms": 0, "last_prediction": None}


def get_hourly_prediction_counts(hours: int = 24) -> list[dict]:
    """Get hourly prediction counts."""
    client = get_bq_client()
    
    query = f"""
        SELECT
            TIMESTAMP_TRUNC(created_at, HOUR) as hour,
            COUNT(*) as count,
            COUNTIF(status = 'completed') as successful,
            COUNTIF(status = 'failed') as failed
        FROM `{PROJECT_ID}.{DATASET}.predictions`
        WHERE created_at >= TIMESTAMP_SUB(CURRENT_TIMESTAMP(), INTERVAL @hours HOUR)
        GROUP BY hour
        ORDER BY hour ASC
    """
    
    params = [ScalarQueryParameter("hours", "INT64", hours)]
    
    results = list(client.query(query, job_config=bigquery.QueryJobConfig(query_parameters=params)).result())
    
    return [
        {
            "hour": row.hour.isoformat() if row.hour else None,
            "count": row.count,
            "successful": row.successful,
            "failed": row.failed,
        }
        for row in results
    ]


def get_model_leaderboard(limit: int = 10) -> list[dict]:
    """Get model leaderboard based on evaluation metrics."""
    client = get_bq_client()
    
    query = f"""
        SELECT
            e.model_id,
            m.name as model_name,
            m.framework,
            e.metrics,
            e.eval_time_ms,
            e.created_at
        FROM `{PROJECT_ID}.{DATASET}.eval_results` e
        LEFT JOIN `{PROJECT_ID}.{DATASET}.models` m ON e.model_id = m.id
        WHERE e.status = 'completed'
        ORDER BY e.created_at DESC
        LIMIT @limit
    """
    
    params = [ScalarQueryParameter("limit", "INT64", limit)]
    
    results = list(client.query(query, job_config=bigquery.QueryJobConfig(query_parameters=params)).result())
    
    return [
        {
            "model_id": row.model_id,
            "model_name": row.model_name,
            "framework": row.framework,
            "metrics": row.metrics,
            "eval_time_ms": row.eval_time_ms,
            "evaluated_at": row.created_at.isoformat() if row.created_at else None,
        }
        for row in results
    ]


def get_latency_histogram(buckets: int = 10) -> list[dict]:
    """Get latency distribution histogram."""
    client = get_bq_client()
    
    query = f"""
        SELECT
            CASE
                WHEN latency_ms < 100 THEN '< 100ms'
                WHEN latency_ms < 250 THEN '100-250ms'
                WHEN latency_ms < 500 THEN '250-500ms'
                WHEN latency_ms < 1000 THEN '500ms-1s'
                WHEN latency_ms < 5000 THEN '1s-5s'
                ELSE '> 5s'
            END as latency_bucket,
            COUNT(*) as count
        FROM `{PROJECT_ID}.{DATASET}.predictions`
        WHERE status = 'completed' AND latency_ms IS NOT NULL
        GROUP BY latency_bucket
        ORDER BY
            CASE latency_bucket
                WHEN '< 100ms' THEN 1
                WHEN '100-250ms' THEN 2
                WHEN '250-500ms' THEN 3
                WHEN '500ms-1s' THEN 4
                WHEN '1s-5s' THEN 5
                WHEN '> 5s' THEN 6
            END
    """
    
    results = list(client.query(query).result())
    
    return [{"bucket": row.latency_bucket, "count": row.count} for row in results]


def get_error_breakdown() -> list[dict]:
    """Get breakdown of prediction errors."""
    client = get_bq_client()
    
    query = f"""
        SELECT
            error_message,
            COUNT(*) as count
        FROM `{PROJECT_ID}.{DATASET}.predictions`
        WHERE status = 'failed' AND error_message IS NOT NULL
        GROUP BY error_message
        ORDER BY count DESC
        LIMIT 20
    """
    
    results = list(client.query(query).result())
    
    return [{"error": row.error_message, "count": row.count} for row in results]


def get_evaluation_trend(model_id: str, metric: str = "accuracy", days: int = 30) -> list[dict]:
    """Get evaluation trend for a specific metric."""
    client = get_bq_client()
    
    query = f"""
        SELECT
            created_at,
            metrics,
            dataset_name
        FROM `{PROJECT_ID}.{DATASET}.eval_results`
        WHERE model_id = @model_id
            AND created_at >= TIMESTAMP_SUB(CURRENT_TIMESTAMP(), INTERVAL @days DAY)
        ORDER BY created_at ASC
    """
    
    params = [
        ScalarQueryParameter("model_id", "STRING", model_id),
        ScalarQueryParameter("days", "INT64", days),
    ]
    
    results = list(client.query(query, job_config=bigquery.QueryJobConfig(query_parameters=params)).result())
    
    trend = []
    for row in results:
        metrics = row.metrics or {}
        if metric in metrics:
            trend.append({
                "timestamp": row.created_at.isoformat() if row.created_at else None,
                "value": metrics[metric],
                "dataset": row.dataset_name,
            })
    
    return trend


def print_dashboard_report():
    """Print a complete dashboard report."""
    print("\n" + "=" * 70)
    print("AI Data Pipeline Platform - Dashboard Report")
    print("=" * 70)
    
    print("\n--- Prediction Summary (Last 7 days) ---")
    summary = get_prediction_summary(days=7)
    print(f"  Total Predictions: {summary['total']}")
    print(f"  Successful: {summary['successful']}")
    print(f"  Failed: {summary['failed']}")
    print(f"  Avg Latency: {summary['avg_latency_ms']:.2f}ms")
    
    print("\n--- Latency Distribution ---")
    histogram = get_latency_histogram()
    for item in histogram:
        bar = "#" * min(item["count"] // 10, 50)
        print(f"  {item['bucket']:<15}: {item['count']:>6} {bar}")
    
    print("\n--- Model Leaderboard ---")
    leaderboard = get_model_leaderboard(limit=5)
    for i, item in enumerate(leaderboard, 1):
        accuracy = item["metrics"].get("accuracy", 0) if item["metrics"] else 0
        print(f"  {i}. {item['model_name']} ({item['framework']}) - Accuracy: {accuracy:.4f}")
    
    print("\n--- Error Breakdown ---")
    errors = get_error_breakdown()
    if errors:
        for item in errors[:5]:
            print(f"  {item['error'][:50]:<50}: {item['count']}")
    else:
        print("  No errors recorded")
    
    print("\n" + "=" * 70)


if __name__ == "__main__":
    import sys
    
    if len(sys.argv) > 1 and sys.argv[1] == "--report":
        print_dashboard_report()
    else:
        print("Usage: python dashboard_queries.py --report")
        print("\nAvailable functions:")
        print("  - get_prediction_summary(days=7)")
        print("  - get_hourly_prediction_counts(hours=24)")
        print("  - get_model_leaderboard(limit=10)")
        print("  - get_latency_histogram()")
        print("  - get_error_breakdown()")
        print("  - get_evaluation_trend(model_id, metric='accuracy')")
        print("  - print_dashboard_report()")