#!/usr/bin/env python3
"""Setup BigQuery schema for AI Data Pipeline Platform.

This script creates the necessary BigQuery datasets and tables
for the AI Data Pipeline Platform.
"""

import logging
import os
import sys

from google.cloud import bigquery
from google.cloud.bigquery import SchemaField


logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)


PROJECT_ID = os.getenv("GCP_PROJECT_ID", "your-project-id")
DATASET_ID = os.getenv("BQ_DATASET", "ai_pipeline")
LOCATION = os.getenv("BQ_LOCATION", "US")


PREDICTIONS_SCHEMA = [
    SchemaField("id", "STRING", mode="REQUIRED", description="Unique prediction identifier"),
    SchemaField("model_id", "STRING", mode="REQUIRED", description="Model identifier"),
    SchemaField("user_id", "STRING", mode="NULLABLE", description="User identifier"),
    SchemaField("input_data", "JSON", mode="REQUIRED", description="Input data for prediction"),
    SchemaField("output_data", "JSON", mode="NULLABLE", description="Prediction output"),
    SchemaField("confidence", "FLOAT64", mode="NULLABLE", description="Prediction confidence"),
    SchemaField("status", "STRING", mode="REQUIRED", description="Prediction status"),
    SchemaField("latency_ms", "INT64", mode="NULLABLE", description="Prediction latency"),
    SchemaField("error_message", "STRING", mode="NULLABLE", description="Error message if failed"),
    SchemaField("metadata", "JSON", mode="NULLABLE", description="Additional metadata"),
    SchemaField("created_at", "TIMESTAMP", mode="REQUIRED", description="Creation timestamp"),
    SchemaField("updated_at", "TIMESTAMP", mode="REQUIRED", description="Last update timestamp"),
]

MODELS_SCHEMA = [
    SchemaField("id", "STRING", mode="REQUIRED", description="Unique model identifier"),
    SchemaField("name", "STRING", mode="REQUIRED", description="Model name"),
    SchemaField("version", "STRING", mode="REQUIRED", description="Model version"),
    SchemaField("framework", "STRING", mode="REQUIRED", description="ML framework"),
    SchemaField("description", "STRING", mode="NULLABLE", description="Model description"),
    SchemaField("endpoint", "STRING", mode="NULLABLE", description="Model endpoint URL"),
    SchemaField("is_active", "BOOLEAN", mode="REQUIRED", description="Whether model is active"),
    SchemaField("labels", "JSON", mode="NULLABLE", description="Model labels"),
    SchemaField("created_at", "TIMESTAMP", mode="REQUIRED", description="Creation timestamp"),
    SchemaField("updated_at", "TIMESTAMP", mode="REQUIRED", description="Last update timestamp"),
]

EVAL_RESULTS_SCHEMA = [
    SchemaField("id", "STRING", mode="REQUIRED", description="Unique evaluation identifier"),
    SchemaField("model_id", "STRING", mode="REQUIRED", description="Model identifier"),
    SchemaField("dataset_name", "STRING", mode="REQUIRED", description="Dataset used for evaluation"),
    SchemaField("metrics", "JSON", mode="REQUIRED", description="Evaluation metrics"),
    SchemaField("eval_time_ms", "INT64", mode="REQUIRED", description="Evaluation time"),
    SchemaField("status", "STRING", mode="REQUIRED", description="Evaluation status"),
    SchemaField("error_message", "STRING", mode="NULLABLE", description="Error message if failed"),
    SchemaField("metadata", "JSON", mode="NULLABLE", description="Additional metadata"),
    SchemaField("created_at", "TIMESTAMP", mode="REQUIRED", description="Creation timestamp"),
    SchemaField("updated_at", "TIMESTAMP", mode="REQUIRED", description="Last update timestamp"),
]

WATERMARKS_SCHEMA = [
    SchemaField("source_name", "STRING", mode="REQUIRED", description="Data source name"),
    SchemaField("watermark", "STRING", mode="REQUIRED", description="Last processed watermark"),
    SchemaField("updated_at", "TIMESTAMP", mode="REQUIRED", description="Last update timestamp"),
]

TEST_SETS_SCHEMA = [
    SchemaField("id", "STRING", mode="REQUIRED", description="Test case identifier"),
    SchemaField("dataset_name", "STRING", mode="REQUIRED", description="Dataset name"),
    SchemaField("input_data", "JSON", mode="REQUIRED", description="Test input data"),
    SchemaField("ground_truth", "STRING", mode="REQUIRED", description="Expected output"),
    SchemaField("prediction", "STRING", mode="NULLABLE", description="Model prediction"),
    SchemaField("is_correct", "BOOLEAN", mode="NULLABLE", description="Whether prediction is correct"),
    SchemaField("created_at", "TIMESTAMP", mode="REQUIRED", description="Creation timestamp"),
]

TABLES = {
    "predictions": PREDICTIONS_SCHEMA,
    "models": MODELS_SCHEMA,
    "eval_results": EVAL_RESULTS_SCHEMA,
    "watermarks": WATERMARKS_SCHEMA,
    "test_sets": TEST_SETS_SCHEMA,
}


def create_dataset(client: bigquery.Client, dataset_id: str) -> None:
    """Create BigQuery dataset if it doesn't exist."""
    dataset_ref = f"{PROJECT_ID}.{dataset_id}"
    
    try:
        client.get_dataset(dataset_ref)
        logger.info(f"Dataset {dataset_id} already exists")
    except Exception:
        dataset = bigquery.Dataset(dataset_ref)
        dataset.location = LOCATION
        dataset.description = "AI Data Pipeline Platform dataset"
        client.create_dataset(dataset)
        logger.info(f"Created dataset {dataset_id}")


def create_table(
    client: bigquery.Client,
    dataset_id: str,
    table_id: str,
    schema: list[SchemaField],
    partition_field: str = "created_at",
    clustering_fields: list[str] = None,
) -> None:
    """Create BigQuery table if it doesn't exist."""
    table_ref = f"{PROJECT_ID}.{dataset_id}.{table_id}"
    
    try:
        client.get_table(table_ref)
        logger.info(f"Table {table_id} already exists")
    except Exception:
        table = bigquery.Table(table_ref, schema=schema)
        table.time_partitioning = bigquery.TimePartitioning(
            type_=bigquery.TimePartitioningType.DAY,
            field=partition_field,
        )
        if clustering_fields:
            table.clustering_fields = clustering_fields
        client.create_table(table)
        logger.info(f"Created table {table_id} with partitioning on {partition_field}")


def main():
    """Main setup function."""
    logger.info(f"Setting up BigQuery in project {PROJECT_ID}, location {LOCATION}")
    
    client = bigquery.Client(project=PROJECT_ID, location=LOCATION)
    
    logger.info("Creating dataset...")
    create_dataset(client, DATASET_ID)
    
    logger.info("Creating tables...")
    for table_name, schema in TABLES.items():
        partition_field = "created_at" if table_name in ["predictions", "eval_results"] else None
        clustering = ["model_id"] if table_name == "predictions" else None
        create_table(client, DATASET_ID, table_name, schema, partition_field, clustering)
    
    logger.info("BigQuery setup complete!")


if __name__ == "__main__":
    main()