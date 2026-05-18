"""Cloud Function: Data Ingestion Batch - GCS Trigger.

This Cloud Function is triggered when new data files are uploaded to GCS.
It loads the data into BigQuery for processing.
"""

import json
import logging
import os
from datetime import datetime

from google.cloud import bigquery
from google.cloud import storage


logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


PROJECT_ID = os.getenv("GCP_PROJECT_ID", "your-project-id")
BQ_DATASET = os.getenv("BQ_DATASET", "ai_pipeline")
BQ_LOCATION = os.getenv("BQ_LOCATION", "US")


def get_bq_client():
    """Get BigQuery client."""
    return bigquery.Client(project=PROJECT_ID, location=BQ_LOCATION)


def get_gcs_client():
    """Get GCS client."""
    return storage.Client(project=PROJECT_ID)


def infer_table_name_from_gcs(blob_path: str) -> str:
    """Infer BigQuery table name from GCS blob path."""
    path_parts = blob_path.strip("/").split("/")
    if len(path_parts) >= 2:
        return path_parts[-2]
    elif len(path_parts) == 1:
        return path_parts[0].replace(".jsonl", "").replace(".csv", "")
    return "unknown_table"


def get_file_format(blob_path: str) -> str:
    """Determine file format from blob path."""
    if blob_path.endswith(".jsonl"):
        return "jsonl"
    elif blob_path.endswith(".csv"):
        return "csv"
    elif blob_path.endswith(".parquet"):
        return "parquet"
    return "jsonl"


def process_gcs_file(data, context):
    """
    Cloud Function triggered by GCS file upload.
    
    Args:
        data: GCS event payload
        context: Cloud Function event context
    """
    bucket_name = data["bucket"]
    blob_path = data["name"]
    
    logger.info(f"Processing file: gs://{bucket_name}/{blob_path}")
    
    if context.event_type == "google.cloud.storage.object.v1.finalized":
        logger.info(f"New file uploaded: {blob_path}")
    else:
        logger.info(f"File event: {context.event_type}")
        return
    
    if blob_path.startswith("raw/") or blob_path.startswith("staging/"):
        table_name = infer_table_name_from_gcs(blob_path)
    elif blob_path.startswith("predictions/"):
        table_name = "predictions"
    elif blob_path.startswith("eval_results/"):
        table_name = "eval_results"
    else:
        table_name = infer_table_name_from_gcs(blob_path)
    
    uri = f"gs://{bucket_name}/{blob_path}"
    
    bq_client = get_bq_client()
    table_ref = f"{PROJECT_ID}.{BQ_DATASET}.{table_name}"
    
    file_format = get_file_format(blob_path)
    
    job_config = bigquery.LoadJobConfig()
    
    if file_format == "jsonl":
        job_config.source_format = bigquery.SourceFormat.NEWLINE_DELIMITED_JSON
    elif file_format == "csv":
        job_config.source_format = bigquery.SourceFormat.CSV
        job_config.skip_leading_rows = 1
    elif file_format == "parquet":
        job_config.source_format = bigquery.SourceFormat.PARQUET
    
    try:
        load_job = bq_client.load_table_from_uri(
            uri,
            table_ref,
            job_config=job_config,
        )
        
        load_job.result()
        
        table = bq_client.get_table(table_ref)
        
        logger.info(
            f"Loaded {table.num_rows} rows into {table_ref}. "
            f"Size: {table.num_bytes} bytes."
        )
        
        return {
            "status": "success",
            "table": table_ref,
            "rows_loaded": table.num_rows,
            "bytes_loaded": table.num_bytes,
        }
    
    except Exception as e:
        logger.error(f"Error loading data: {str(e)}")
        raise


def main(event, context):
    """Entry point for Cloud Function."""
    del context
    data = json.loads(event['data']) if isinstance(event.get('data'), str) else event.get('data', {})
    return process_gcs_file(data, context)


if __name__ == "__main__":
    test_event = {
        "bucket": "test-bucket",
        "name": "predictions/data.jsonl",
    }
    main(test_event, None)