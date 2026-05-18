"""Model serving service for AI Data Pipeline Platform."""

import os
import time
import uuid
from datetime import datetime
from typing import Any, Optional

from google.cloud import aiplatform
from google.cloud.aiplatform.models import Endpoint
from google.cloud.aiplatform_v1 import PredictResponse
from google.cloud.monitoring_v3 import MetricServiceClient

from src.services.bigquery import BigQueryClient


class ModelServingService:
    """Service for Vertex AI model serving operations."""
    
    def __init__(
        self,
        project_id: Optional[str] = None,
        location: Optional[str] = None,
        bq_client: Optional[BigQueryClient] = None,
    ):
        """Initialize model serving service."""
        self.project_id = project_id or os.getenv("GCP_PROJECT_ID", "your-project-id")
        self.location = location or os.getenv("VERTEX_LOCATION", "us-central1")
        self.endpoint_id = os.getenv("VERTEX_ENDPOINT_ID")
        
        aiplatform.init(project=self.project_id, location=self.location)
        
        self.bq_client = bq_client or BigQueryClient()
        self.dataset = os.getenv("BQ_DATASET", "ai_pipeline")
        
        self._endpoint: Optional[Endpoint] = None
    
    @property
    def endpoint(self) -> Endpoint:
        """Get the Vertex AI endpoint."""
        if self._endpoint is None:
            if self.endpoint_id:
                self._endpoint = aiplatform.Endpoint(self.endpoint_id)
            else:
                raise ValueError("VERTEX_ENDPOINT_ID not configured")
        return self._endpoint
    
    def predict(
        self,
        instances: list[dict[str, Any]],
        model_id: Optional[str] = None,
        user_id: Optional[str] = None,
        store_prediction: bool = True,
    ) -> dict[str, Any]:
        """
        Make a prediction using Vertex AI endpoint.
        
        Args:
            instances: List of input instances for prediction
            model_id: Optional model identifier for tracking
            user_id: Optional user identifier for tracking
            store_prediction: Whether to store prediction in BigQuery
            
        Returns:
            Prediction response with output and metadata
        """
        start_time = time.time()
        prediction_id = str(uuid.uuid4())
        
        try:
            response = self.endpoint.predict(instances=instances)
            
            predictions = response.predictions
            
            output_data = {"predictions": predictions}
            confidence = None
            if predictions and isinstance(predictions[0], dict):
                confidence = predictions[0].get("confidence")
            
            latency_ms = int((time.time() - start_time) * 1000)
            status = "completed"
            error_message = None
            
        except Exception as e:
            output_data = None
            confidence = None
            latency_ms = int((time.time() - start_time) * 1000)
            status = "failed"
            error_message = str(e)
        
        if store_prediction:
            try:
                record = {
                    "id": prediction_id,
                    "model_id": model_id or self.endpoint.resource_name,
                    "user_id": user_id,
                    "input_data": {"instances": instances},
                    "output_data": output_data,
                    "confidence": confidence,
                    "status": status,
                    "latency_ms": latency_ms,
                    "error_message": error_message,
                    "metadata": {},
                    "created_at": datetime.utcnow().isoformat(),
                    "updated_at": datetime.utcnow().isoformat(),
                }
                self.bq_client.insert_rows(self.dataset, "predictions", [record])
            except Exception as e:
                pass
        
        return {
            "id": prediction_id,
            "predictions": predictions if status == "completed" else None,
            "confidence": confidence,
            "latency_ms": latency_ms,
            "status": status,
            "error": error_message,
        }
    
    def batch_predict(
        self,
        input_gcs_uri: str,
        output_gcs_uri: str,
        model_name: Optional[str] = None,
    ) -> dict[str, Any]:
        """
        Submit a batch prediction job.
        
        Args:
            input_gcs_uri: GCS URI for input data
            output_gcs_uri: GCS URI for output destination
            model_name: Optional model resource name
            
        Returns:
            Batch job information
        """
        from google.cloud import aiplatform as aip
        
        aip.init(project=self.project_id, location=self.location)
        
        batch_prediction_job = aip.BatchPredictionJob.create(
            display_name=f"batch-pred-{uuid.uuid4().hex[:8]}",
            model_name=model_name or self.endpoint.model_name,
            instances_format="jsonl",
            predictions_format="jsonl",
            gcs_source=input_gcs_uri,
            gcs_destination=output_gcs_uri,
            project=self.project_id,
            location=self.location,
        )
        
        return {
            "job_id": batch_prediction_job.resource_name,
            "state": batch_prediction_job.state.name,
            "display_name": batch_prediction_job.display_name,
        }
    
    def get_prediction_from_bq(
        self,
        prediction_id: str,
    ) -> Optional[dict[str, Any]]:
        """Retrieve a prediction record from BigQuery."""
        query = """
            SELECT * FROM `{project}.{dataset}.predictions`
            WHERE id = @prediction_id
        """.format(project=self.bq_client.project_id, dataset=self.dataset)
        
        params = [
            bigquery.StructQueryParameter("prediction_id", "STRING", prediction_id)
        ]
        
        results = self.bq_client.query_results(query, params=params)
        return results[0] if results else None
    
    def list_predictions(
        self,
        model_id: Optional[str] = None,
        user_id: Optional[str] = None,
        status: Optional[str] = None,
        limit: int = 100,
        offset: int = 0,
    ) -> list[dict[str, Any]]:
        """List predictions from BigQuery with filters."""
        conditions = ["1=1"]
        params = []
        
        if model_id:
            conditions.append("model_id = @model_id")
            params.append(bigquery.StructQueryParameter("model_id", "STRING", model_id))
        
        if user_id:
            conditions.append("user_id = @user_id")
            params.append(bigquery.StructQueryParameter("user_id", "STRING", user_id))
        
        if status:
            conditions.append("status = @status")
            params.append(bigquery.StructQueryParameter("status", "STRING", status))
        
        where_clause = " AND ".join(conditions)
        
        query = """
            SELECT * FROM `{project}.{dataset}.predictions`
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
    
    def get_model_endpoint(self, model_id: str) -> Optional[Endpoint]:
        """Get the endpoint associated with a model."""
        query = """
            SELECT endpoint FROM `{project}.{dataset}.models`
            WHERE id = @model_id AND is_active = TRUE
        """.format(project=self.bq_client.project_id, dataset=self.dataset)
        
        params = [bigquery.StructQueryParameter("model_id", "STRING", model_id)]
        results = self.bq_client.query_results(query, params=params)
        
        if results and results[0].get("endpoint"):
            return aiplatform.Endpoint(results[0]["endpoint"])
        
        return None


def get_default_model_serving_service() -> ModelServingService:
    """Get default model serving service instance."""
    return ModelServingService()