"""Cloud Function: Data Ingestion Streaming - Pub/Sub Trigger.

This Cloud Function processes streaming data from Pub/Sub
and writes it to BigQuery in real-time.
"""

import json
import logging
import os
from datetime import datetime
from typing import Any

from google.cloud import bigquery
from google.cloud import pubsub_v1


logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


PROJECT_ID = os.getenv("GCP_PROJECT_ID", "your-project-id")
BQ_DATASET = os.getenv("BQ_DATASET", "ai_pipeline")
BQ_LOCATION = os.getenv("BQ_LOCATION", "US")
PUBSUB_SUBSCRIPTION = os.getenv("PUBSUB_SUBSCRIPTION", "ai-pipeline-ingestion-sub")


bq_client = None


def get_bq_client():
    """Get BigQuery client (cached)."""
    global bq_client
    if bq_client is None:
        bq_client = bigquery.Client(project=PROJECT_ID, location=BQ_LOCATION)
    return bq_client


def process_message(message: pubsub_v1.subscriber.message.Message) -> None:
    """
    Process a single Pub/Sub message.
    
    Args:
        message: Pub/Sub message to process
    """
    try:
        data = json.loads(message.data.decode("utf-8"))
        
        logger.info(f"Processing message: {data.get('id', 'unknown')}")
        
        record_type = data.get("type", "prediction")
        
        if record_type == "prediction":
            table_name = "predictions"
        elif record_type == "eval_result":
            table_name = "eval_results"
        elif record_type == "model":
            table_name = "models"
        else:
            table_name = "predictions"
        
        if "created_at" not in data:
            data["created_at"] = datetime.utcnow().isoformat()
        if "updated_at" not in data:
            data["updated_at"] = datetime.utcnow().isoformat()
        
        errors = get_bq_client().insert_rows(
            f"{PROJECT_ID}.{BQ_DATASET}.{table_name}",
            [data],
        )
        
        if errors:
            logger.error(f"Error inserting row: {errors}")
            message.nack()
        else:
            logger.info(f"Successfully processed message: {data.get('id')}")
            message.ack()
    
    except json.JSONDecodeError as e:
        logger.error(f"Invalid JSON in message: {e}")
        message.nack()
    except Exception as e:
        logger.error(f"Error processing message: {e}")
        message.nack()


def subscribe(messages: list) -> dict[str, Any]:
    """
    Process a batch of messages.
    
    Args:
        messages: List of message dicts from Pub/Sub
        
    Returns:
        Processing statistics
    """
    bq_client = get_bq_client()
    
    records = []
    for msg in messages:
        try:
            data = json.loads(msg.get("data", "{}").decode("utf-8") if isinstance(msg.get("data"), bytes) else msg.get("data", "{}"))
            records.append(data)
        except Exception:
            continue
    
    if not records:
        return {"processed": 0, "inserted": 0, "errors": 0}
    
    table_ref = f"{PROJECT_ID}.{BQ_DATASET}.predictions"
    
    errors = bq_client.insert_rows_json(table_ref, records)
    
    return {
        "processed": len(records),
        "inserted": len(records) - len(errors) if errors else len(records),
        "errors": len(errors) if errors else 0,
    }


def main(event, context):
    """
    Entry point for Cloud Function.
    
    Handles both push subscriptions and event-driven triggers.
    """
    if isinstance(event, dict) and "messages" in event:
        messages = event["messages"]
        return subscribe(messages)
    
    if hasattr(context, "event_id"):
        data = event.get("data", {})
        if isinstance(data, str):
            data = json.loads(data)
        
        message = type("Message", (), {
            "data": json.dumps(data).encode("utf-8"),
            "ack": lambda self: None,
            "nack": lambda self: None,
        })()
        process_message(message)
        return {"status": "processed"}
    
    return {"status": "no messages"}


if __name__ == "__main__":
    test_message = {
        "data": json.dumps({
            "id": "test-123",
            "type": "prediction",
            "model_id": "model-1",
            "input_data": {"text": "test"},
        }).encode("utf-8")
    }
    main(test_message, None)