"""Data ingestion service for AI Data Pipeline Platform."""

import json
import os
import uuid
from datetime import datetime, timedelta
from typing import Any, Optional

from google.cloud import bigquery, storage
from google.cloud.bigquery import SchemaField

from src.services.bigquery import BigQueryClient, PREDICTIONS_SCHEMA


class IngestionService:
    """Service for ingesting data from various sources into BigQuery."""
    
    def __init__(self, bq_client: Optional[BigQueryClient] = None):
        """Initialize ingestion service."""
        self.bq_client = bq_client or BigQueryClient()
        self.gcs_client = storage.Client(project=self.bq_client.project_id)
        self.dataset = os.getenv("BQ_DATASET", "ai_pipeline")
    
    def ingest_from_gcs(
        self,
        bucket: str,
        blob_path: str,
        table_name: str,
        file_format: str = "jsonl",
        partition_field: Optional[str] = None,
    ) -> dict[str, Any]:
        """
        Load data from GCS into BigQuery table.
        
        Args:
            bucket: GCS bucket name
            blob_path: Path to the blob in the bucket
            table_name: Target BigQuery table name
            file_format: File format (jsonl, csv, parquet)
            partition_field: Field to partition by
            
        Returns:
            Job statistics
        """
        uri = f"gs://{bucket}/{blob_path}"
        
        table_ref = f"{self.bq_client.project_id}.{self.dataset}.{table_name}"
        
        load_job_config = bigquery.LoadJobConfig()
        
        if file_format == "jsonl":
            load_job_config.source_format = bigquery.SourceFormat.NEWLINE_DELIMITED_JSON
        elif file_format == "csv":
            load_job_config.source_format = bigquery.SourceFormat.CSV
            load_job_config.skip_leading_rows = 1
        elif file_format == "parquet":
            load_job_config.source_format = bigquery.SourceFormat.PARQUET
        else:
            raise ValueError(f"Unsupported file format: {file_format}")
        
        if partition_field:
            load_job_config.time_partitioning = bigquery.TimePartitioning(
                type_=bigquery.TimePartitioningType.DAY,
                field=partition_field,
            )
        
        load_job = self.bq_client.client.load_table_from_uri(
            uri,
            table_ref,
            job_config=load_job_config,
        )
        
        load_job.result()
        
        table = self.bq_client.client.get_table(table_ref)
        
        return {
            "job_id": load_job.job_id,
            "destination_table": table.full_table_id,
            "input_rows": table.num_rows,
            "input_bytes": table.num_bytes,
            "state": "completed",
        }
    
    def ingest_streaming(
        self,
        table_name: str,
        records: list[dict[str, Any]],
    ) -> dict[str, Any]:
        """
        Stream records directly into BigQuery.
        
        Args:
            table_name: Target BigQuery table name
            records: List of records to insert
            
        Returns:
            Insert statistics
        """
        for i, record in enumerate(records):
            if "id" not in record:
                record["id"] = str(uuid.uuid4())
            if "created_at" not in record:
                record["created_at"] = datetime.utcnow().isoformat()
            if "updated_at" not in record:
                record["updated_at"] = datetime.utcnow().isoformat()
        
        errors = self.bq_client.insert_rows(self.dataset, table_name, records)
        
        return {
            "inserted_count": len(records) - len(errors) if errors else len(records),
            "error_count": len(errors) if errors else 0,
            "errors": errors if errors else [],
        }
    
    def create_prediction_record(
        self,
        model_id: str,
        input_data: dict[str, Any],
        output_data: Optional[dict[str, Any]] = None,
        confidence: Optional[float] = None,
        status: str = "completed",
        latency_ms: Optional[int] = None,
        error_message: Optional[str] = None,
        user_id: Optional[str] = None,
        metadata: Optional[dict[str, Any]] = None,
    ) -> dict[str, Any]:
        """Create a prediction record in BigQuery."""
        prediction_id = str(uuid.uuid4())
        now = datetime.utcnow()
        
        record = {
            "id": prediction_id,
            "model_id": model_id,
            "user_id": user_id,
            "input_data": input_data,
            "output_data": output_data,
            "confidence": confidence,
            "status": status,
            "latency_ms": latency_ms,
            "error_message": error_message,
            "metadata": metadata or {},
            "created_at": now.isoformat(),
            "updated_at": now.isoformat(),
        }
        
        errors = self.bq_client.insert_rows(self.dataset, "predictions", [record])
        if errors:
            raise Exception(f"Failed to insert prediction: {errors}")
        
        return record
    
    def batch_ingest_predictions(
        self,
        predictions: list[dict[str, Any]],
    ) -> dict[str, Any]:
        """Batch ingest prediction records."""
        now = datetime.utcnow()
        
        records = []
        for pred in predictions:
            record = {
                "id": pred.get("id", str(uuid.uuid4())),
                "model_id": pred["model_id"],
                "user_id": pred.get("user_id"),
                "input_data": pred["input_data"],
                "output_data": pred.get("output_data"),
                "confidence": pred.get("confidence"),
                "status": pred.get("status", "completed"),
                "latency_ms": pred.get("latency_ms"),
                "error_message": pred.get("error_message"),
                "metadata": pred.get("metadata", {}),
                "created_at": pred.get("created_at", now.isoformat()),
                "updated_at": pred.get("updated_at", now.isoformat()),
            }
            records.append(record)
        
        errors = self.bq_client.insert_rows(self.dataset, "predictions", records)
        
        return {
            "inserted_count": len(records) - len(errors) if errors else len(records),
            "error_count": len(errors) if errors else 0,
            "errors": errors if errors else [],
        }
    
    def get_watermark(self, source_name: str) -> Optional[str]:
        """Get the last processed watermark for a source."""
        query = """
            SELECT watermark FROM `{project}.{dataset}.watermarks`
            WHERE source_name = @source_name
        """.format(project=self.bq_client.project_id, dataset=self.dataset)
        
        params = [bigquery.StructQueryParameter("source_name", "STRING", source_name)]
        results = self.bq_client.query_results(query, params=params)
        
        return results[0]["watermark"] if results else None
    
    def update_watermark(self, source_name: str, watermark: str) -> None:
        """Update the watermark for a source."""
        now = datetime.utcnow()
        
        query = """
            MERGE `{project}.{dataset}.watermarks` T
            USING (SELECT @source_name as source_name, @watermark as watermark, @updated_at as updated_at) S
            ON T.source_name = S.source_name
            WHEN NOT MATCHED THEN
                INSERT (source_name, watermark, updated_at) VALUES (S.source_name, S.watermark, S.updated_at)
            WHEN MATCHED THEN
                UPDATE SET watermark = S.watermark, updated_at = S.updated_at
        """.format(project=self.bq_client.project_id, dataset=self.dataset)
        
        params = [
            bigquery.StructQueryParameter("source_name", "STRING", source_name),
            bigquery.StructQueryParameter("watermark", "STRING", watermark),
            bigquery.StructQueryParameter("updated_at", "TIMESTAMP", now.isoformat()),
        ]
        
        self.bq_client.query(query, params=params)
    
    def process_cdc_batch(
        self,
        source_name: str,
        records: list[dict[str, Any]],
        id_field: str = "id",
        operation_field: str = "operation",
    ) -> dict[str, Any]:
        """
        Process a batch of CDC records with upsert logic.
        
        Args:
            source_name: Name of the data source
            records: List of CDC records
            id_field: Field name for record identifier
            operation_field: Field name for operation type (insert, update, delete)
            
        Returns:
            Processing statistics
        """
        if not records:
            return {"processed": 0, "inserted": 0, "updated": 0, "deleted": 0}
        
        processed = 0
        inserted = 0
        updated = 0
        deleted = 0
        
        records_to_insert = []
        records_to_update = []
        ids_to_delete = []
        
        for record in records:
            operation = record.get(operation_field, "insert").lower()
            processed += 1
            
            if operation == "delete":
                ids_to_delete.append(record[id_field])
                deleted += 1
            elif operation == "insert":
                records_to_insert.append(record)
                inserted += 1
            elif operation in ("update", "upsert"):
                records_to_update.append(record)
                updated += 1
        
        if records_to_insert:
            self.ingest_streaming("predictions", records_to_insert)
        
        if records_to_update:
            for record in records_to_update:
                record["updated_at"] = datetime.utcnow().isoformat()
            self.ingest_streaming("predictions", records_to_update)
        
        if ids_to_delete:
            query = """
                DELETE FROM `{project}.{dataset}.predictions`
                WHERE {id_field} IN ({ids})
            """.format(
                project=self.bq_client.project_id,
                dataset=self.dataset,
                id_field=id_field,
                ids=",".join([f"'{id}'" for id in ids_to_delete]),
            )
            self.bq_client.query(query)
        
        return {
            "processed": processed,
            "inserted": inserted,
            "updated": updated,
            "deleted": deleted,
        }


WATERMARKS_SCHEMA = [
    SchemaField("source_name", "STRING", mode="REQUIRED"),
    SchemaField("watermark", "STRING", mode="REQUIRED"),
    SchemaField("updated_at", "TIMESTAMP", mode="REQUIRED"),
]


def get_default_ingestion_service() -> IngestionService:
    """Get default ingestion service instance."""
    return IngestionService()