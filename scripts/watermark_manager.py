#!/usr/bin/env python3
"""Watermark Manager - CDC (Change Data Capture) CLI Tool.

This script manages watermarks for CDC-based data ingestion,
tracking the last processed position for each data source.
"""

import argparse
import json
import logging
import os
import sys
from datetime import datetime
from typing import Optional

from google.cloud import bigquery


logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)


PROJECT_ID = os.getenv("GCP_PROJECT_ID", "your-project-id")
DATASET = os.getenv("BQ_DATASET", "ai_pipeline")
LOCATION = os.getenv("BQ_LOCATION", "US")


def get_bq_client():
    """Get BigQuery client."""
    return bigquery.Client(project=PROJECT_ID, location=LOCATION)


def get_watermark(source_name: str) -> Optional[dict]:
    """
    Get watermark for a data source.
    
    Args:
        source_name: Name of the data source
        
    Returns:
        Watermark dict or None if not found
    """
    client = get_bq_client()
    
    query = f"""
        SELECT source_name, watermark, updated_at
        FROM `{PROJECT_ID}.{DATASET}.watermarks`
        WHERE source_name = @source_name
    """
    
    params = [bigquery.StructQueryParameter("source_name", "STRING", source_name)]
    results = list(client.query(query, job_config=bigquery.QueryJobConfig(query_parameters=params)).result())
    
    if results:
        row = results[0]
        return {
            "source_name": row.source_name,
            "watermark": row.watermark,
            "updated_at": row.updated_at.isoformat() if row.updated_at else None,
        }
    
    return None


def list_watermarks() -> list[dict]:
    """List all watermarks."""
    client = get_bq_client()
    
    query = f"""
        SELECT source_name, watermark, updated_at
        FROM `{PROJECT_ID}.{DATASET}.watermarks`
        ORDER BY source_name
    """
    
    results = list(client.query(query).result())
    
    return [
        {
            "source_name": row.source_name,
            "watermark": row.watermark,
            "updated_at": row.updated_at.isoformat() if row.updated_at else None,
        }
        for row in results
    ]


def update_watermark(source_name: str, watermark: str) -> dict:
    """
    Update watermark for a data source.
    
    Uses MERGE to insert or update the watermark.
    
    Args:
        source_name: Name of the data source
        watermark: New watermark value
        
    Returns:
        Updated watermark dict
    """
    client = get_bq_client()
    now = datetime.utcnow()
    
    query = f"""
        MERGE `{PROJECT_ID}.{DATASET}.watermarks` T
        USING (SELECT @source_name as source_name, @watermark as watermark, @updated_at as updated_at) S
        ON T.source_name = S.source_name
        WHEN NOT MATCHED THEN
            INSERT (source_name, watermark, updated_at) VALUES (S.source_name, S.watermark, S.updated_at)
        WHEN MATCHED THEN
            UPDATE SET watermark = S.watermark, updated_at = S.updated_at
    """
    
    params = [
        bigquery.StructQueryParameter("source_name", "STRING", source_name),
        bigquery.StructQueryParameter("watermark", "STRING", watermark),
        bigquery.StructQueryParameter("updated_at", "TIMESTAMP", now.isoformat()),
    ]
    
    client.query(query, job_config=bigquery.QueryJobConfig(query_parameters=params))
    
    return {
        "source_name": source_name,
        "watermark": watermark,
        "updated_at": now.isoformat(),
    }


def delete_watermark(source_name: str) -> bool:
    """
    Delete watermark for a data source.
    
    Args:
        source_name: Name of the data source
        
    Returns:
        True if deleted, False if not found
    """
    client = get_bq_client()
    
    query = f"""
        DELETE FROM `{PROJECT_ID}.{DATASET}.watermarks`
        WHERE source_name = @source_name
    """
    
    params = [bigquery.StructQueryParameter("source_name", "STRING", source_name)]
    
    query_job = client.query(query, job_config=bigquery.QueryJobConfig(query_parameters=params))
    query_job.result()
    
    return query_job.num_dml_affected_rows > 0 if hasattr(query_job, "num_dml_affected_rows") else True


def process_since_watermark(
    source_name: str,
    processor_func,
    batch_size: int = 1000,
) -> dict:
    """
    Process records since the last watermark.
    
    Args:
        source_name: Name of the data source
        processor_func: Function to process each batch of records
        batch_size: Number of records to process per batch
        
    Returns:
        Processing statistics
    """
    watermark = get_watermark(source_name)
    
    if not watermark:
        logger.warning(f"No watermark found for source {source_name}")
        return {"processed": 0, "watermark": None}
    
    last_watermark = watermark["watermark"]
    logger.info(f"Processing since watermark: {last_watermark}")
    
    total_processed = 0
    
    client = get_bq_client()
    
    query = f"""
        SELECT * FROM `{PROJECT_ID}.{DATASET}.predictions`
        WHERE created_at > @watermark
        ORDER BY created_at
        LIMIT @batch_size
    """
    
    params = [
        bigquery.StructQueryParameter("watermark", "TIMESTAMP", last_watermark),
        bigquery.StructQueryParameter("batch_size", "INT64", batch_size),
    ]
    
    results = list(client.query(query, job_config=bigquery.QueryJobConfig(query_parameters=params)).result())
    
    while results:
        batch = [dict(row) for row in results]
        processor_func(batch)
        
        total_processed += len(batch)
        
        if batch:
            last_record_time = batch[-1].get("created_at")
            if last_record_time:
                update_watermark(source_name, last_record_time.isoformat())
        
        results = list(client.query(query, job_config=bigquery.QueryJobConfig(query_parameters=params)).result())
    
    return {
        "processed": total_processed,
        "watermark": last_watermark,
    }


def main():
    """Main CLI entry point."""
    parser = argparse.ArgumentParser(
        description="Watermark Manager - CDC CLI Tool",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    
    subparsers = parser.add_subparsers(dest="command", help="Available commands")
    
    get_parser = subparsers.add_parser("get", help="Get watermark for a source")
    get_parser.add_argument("source_name", help="Name of the data source")
    
    list_parser = subparsers.add_parser("list", help="List all watermarks")
    
    update_parser = subparsers.add_parser("update", help="Update watermark for a source")
    update_parser.add_argument("source_name", help="Name of the data source")
    update_parser.add_argument("watermark", help="New watermark value")
    
    delete_parser = subparsers.add_parser("delete", help="Delete watermark for a source")
    delete_parser.add_argument("source_name", help="Name of the data source")
    
    args = parser.parse_args()
    
    if not args.command:
        parser.print_help()
        sys.exit(1)
    
    if args.command == "get":
        result = get_watermark(args.source_name)
        if result:
            print(json.dumps(result, indent=2))
        else:
            print(f"No watermark found for source: {args.source_name}")
            sys.exit(1)
    
    elif args.command == "list":
        results = list_watermarks()
        print(json.dumps(results, indent=2))
    
    elif args.command == "update":
        result = update_watermark(args.source_name, args.watermark)
        print(f"Updated watermark: {json.dumps(result, indent=2)}")
    
    elif args.command == "delete":
        if delete_watermark(args.source_name):
            print(f"Deleted watermark for source: {args.source_name}")
        else:
            print(f"Watermark not found for source: {args.source_name}")
            sys.exit(1)


if __name__ == "__main__":
    main()