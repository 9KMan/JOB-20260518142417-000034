"""BigQuery client service for AI Data Pipeline Platform."""

import os
from typing import Any, Optional

from google.cloud import bigquery
from google.cloud.bigquery import SchemaField, Table


class BigQueryClient:
    """BigQuery client wrapper with common operations."""
    
    def __init__(self, project_id: Optional[str] = None):
        """Initialize BigQuery client."""
        self.project_id = project_id or os.getenv("GCP_PROJECT_ID", "your-project-id")
        self.location = os.getenv("BQ_LOCATION", "US")
        self.client = bigquery.Client(
            project=self.project_id,
            location=self.location,
        )
    
    def get_table(self, dataset: str, table: str) -> Table:
        """Get a BigQuery table reference."""
        return self.client.dataset(dataset).table(table)
    
    def table_exists(self, dataset: str, table: str) -> bool:
        """Check if a table exists."""
        table_ref = self.get_table(dataset, table)
        try:
            self.client.get_table(table_ref)
            return True
        except Exception:
            return False
    
    def create_table(
        self,
        dataset: str,
        table: str,
        schema: list[SchemaField],
        partition_field: Optional[str] = None,
        clustering_fields: Optional[list[str]] = None,
    ) -> Table:
        """Create a new table with the specified schema."""
        table_ref = self.get_table(dataset, table)
        
        table_config = bigquery.Table(table_ref, schema=schema)
        
        if partition_field:
            table_config.time_partitioning = bigquery.TimePartitioning(
                type_=bigquery.TimePartitioningType.DAY,
                field=partition_field,
            )
        
        if clustering_fields:
            table_config.clustering_fields = clustering_fields
        
        return self.client.create_table(table_config)
    
    def insert_rows(
        self,
        dataset: str,
        table: str,
        rows: list[dict[str, Any]],
    ) -> list[dict[str, Any]]:
        """Insert rows into a table."""
        table_ref = self.get_table(dataset, table)
        errors = self.client.insert_rows_json(table_ref, rows)
        return errors
    
    def query(
        self,
        query: str,
        params: Optional[list[Any]] = None,
        destination_dataset: Optional[str] = None,
        destination_table: Optional[str] = None,
    ) -> bigquery.query._job.QueryJob:
        """Execute a query and optionally save results to a table."""
        job_config = bigquery.QueryJobConfig()
        
        if params:
            job_config.query_parameters = params
        
        if destination_dataset and destination_table:
            job_config.destination = self.get_table(destination_dataset, destination_table)
            job_config.write_disposition = bigquery.WriteDisposition.WRITE_TRUNCATE
        
        return self.client.query(query, job_config=job_config)
    
    def query_results(
        self,
        query: str,
        params: Optional[list[Any]] = None,
        max_results: int = 1000,
    ) -> list[dict[str, Any]]:
        """Execute query and return results as list of dicts."""
        job_config = bigquery.QueryJobConfig()
        if params:
            job_config.query_parameters = params
        
        query_job = self.client.query(query, job_config=job_config)
        return [dict(row) for row in query_job.result(max_results=max_results)]
    
    def delete_table(self, dataset: str, table: str) -> None:
        """Delete a table."""
        table_ref = self.get_table(dataset, table)
        self.client.delete_table(table_ref)
    
    def update_table_schema(
        self,
        dataset: str,
        table: str,
        schema: list[SchemaField],
    ) -> Table:
        """Update table schema."""
        table_ref = self.get_table(dataset, table)
        table = self.client.get_table(table_ref)
        table.schema = schema
        return self.client.update_table(table, ["schema"])


def get_default_client() -> BigQueryClient:
    """Get default BigQuery client instance."""
    return BigQueryClient()


PREDICTIONS_SCHEMA = [
    SchemaField("id", "STRING", mode="REQUIRED"),
    SchemaField("model_id", "STRING", mode="REQUIRED"),
    SchemaField("user_id", "STRING", mode="NULLABLE"),
    SchemaField("input_data", "JSON", mode="REQUIRED"),
    SchemaField("output_data", "JSON", mode="NULLABLE"),
    SchemaField("confidence", "FLOAT64", mode="NULLABLE"),
    SchemaField("status", "STRING", mode="REQUIRED"),
    SchemaField("latency_ms", "INT64", mode="NULLABLE"),
    SchemaField("error_message", "STRING", mode="NULLABLE"),
    SchemaField("created_at", "TIMESTAMP", mode="REQUIRED"),
    SchemaField("updated_at", "TIMESTAMP", mode="REQUIRED"),
]

MODELS_SCHEMA = [
    SchemaField("id", "STRING", mode="REQUIRED"),
    SchemaField("name", "STRING", mode="REQUIRED"),
    SchemaField("version", "STRING", mode="REQUIRED"),
    SchemaField("framework", "STRING", mode="REQUIRED"),
    SchemaField("description", "STRING", mode="NULLABLE"),
    SchemaField("endpoint", "STRING", mode="NULLABLE"),
    SchemaField("is_active", "BOOLEAN", mode="REQUIRED"),
    SchemaField("labels", "JSON", mode="REQUIRED"),
    SchemaField("created_at", "TIMESTAMP", mode="REQUIRED"),
    SchemaField("updated_at", "TIMESTAMP", mode="REQUIRED"),
]

EVAL_RESULTS_SCHEMA = [
    SchemaField("id", "STRING", mode="REQUIRED"),
    SchemaField("model_id", "STRING", mode="REQUIRED"),
    SchemaField("dataset_name", "STRING", mode="REQUIRED"),
    SchemaField("metrics", "JSON", mode="REQUIRED"),
    SchemaField("eval_time_ms", "INT64", mode="REQUIRED"),
    SchemaField("status", "STRING", mode="REQUIRED"),
    SchemaField("error_message", "STRING", mode="NULLABLE"),
    SchemaField("metadata", "JSON", mode="NULLABLE"),
    SchemaField("created_at", "TIMESTAMP", mode="REQUIRED"),
    SchemaField("updated_at", "TIMESTAMP", mode="REQUIRED"),
]

DATASETS = {
    "predictions": "predictions",
    "models": "models",
    "eval_results": "eval_results",
}