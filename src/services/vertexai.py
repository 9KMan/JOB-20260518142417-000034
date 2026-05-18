"""Vertex AI client service for AI Data Pipeline Platform."""

import os
from typing import Any, Optional

from google.cloud import aiplatform
from google.cloud.aiplatform.models import Endpoint
from google.cloud.aiplatform_v1 import PredictResponse
from google.cloud.monitoring_v3 import MetricServiceClient


class VertexAIClient:
    """Vertex AI client wrapper for model serving and predictions."""
    
    def __init__(
        self,
        project_id: Optional[str] = None,
        location: Optional[str] = None,
    ):
        """Initialize Vertex AI client."""
        self.project_id = project_id or os.getenv("GCP_PROJECT_ID", "your-project-id")
        self.location = location or os.getenv("VERTEX_LOCATION", "us-central1")
        self.aiplatform.init(project=self.project_id, location=self.location)
    
    def get_endpoint(self, endpoint_name: str) -> Endpoint:
        """Get an endpoint by name or resource name."""
        return aiplatform.Endpoint(endpoint_name)
    
    def create_endpoint(
        self,
        display_name: str,
        description: Optional[str] = None,
    ) -> Endpoint:
        """Create a new endpoint."""
        endpoint = aiplatform.Endpoint.create(
            display_name=display_name,
            description=description,
            project=self.project_id,
            location=self.location,
        )
        return endpoint
    
    def deploy_model(
        self,
        endpoint: Endpoint,
        model: Any,
        deployed_model_display_name: Optional[str] = None,
        machine_type: str = "n1-standard-2",
        min_replica_count: int = 1,
        max_replica_count: int = 1,
    ) -> str:
        """Deploy a model to an endpoint."""
        deployed_model = endpoint.deploy(
            model=model,
            deployed_model_display_name=deployed_model_display_name,
            machine_type=machine_type,
            min_replica_count=min_replica_count,
            max_replica_count=max_replica_count,
        )
        return deployed_model.resource_name
    
    def predict(
        self,
        endpoint: Endpoint,
        instances: list[dict[str, Any]],
    ) -> PredictResponse:
        """Make predictions using an endpoint."""
        return endpoint.predict(instances=instances)
    
    def batch_predict(
        self,
        model_resource_name: str,
        input_gcs_source: str,
        output_gcs_destination: str,
        machine_type: str = "n1-standard-2",
    ) -> Any:
        """Run batch prediction job."""
        batch_prediction_job = aiplatform.BatchPredictionJob.create(
            display_name=f"batch-prediction-{model_resource_name}",
            model_name=model_resource_name,
            input_source=input_gcs_source,
            output_destination=output_gcs_destination,
            machine_type=machine_type,
            project=self.project_id,
            location=self.location,
        )
        return batch_prediction_job
    
    def get_model(self, model_name: str) -> Any:
        """Get a model by name or resource name."""
        return aiplatform.Model(model_name)
    
    def list_endpoints(self) -> list[Endpoint]:
        """List all endpoints in the project."""
        return aiplatform.Endpoint.list(
            project=self.project_id,
            location=self.location,
        )
    
    def undeploy_model(
        self,
        endpoint: Endpoint,
        deployed_model_id: str,
    ) -> None:
        """Undeploy a model from an endpoint."""
        endpoint.undeploy(deployed_model_id=deployed_model_id)
    
    def delete_endpoint(self, endpoint: Endpoint) -> None:
        """Delete an endpoint."""
        endpoint.delete()


def get_default_client() -> VertexAIClient:
    """Get default Vertex AI client instance."""
    return VertexAIClient()


class MonitoringClient:
    """Client for Vertex AI model monitoring."""
    
    def __init__(self, project_id: Optional[str] = None):
        """Initialize monitoring client."""
        self.project_id = project_id or os.getenv("GCP_PROJECT_ID", "your-project-id")
        self.metric_client = MetricServiceClient()
    
    def get_prediction_counts(
        self,
        endpoint: str,
        days: int = 1,
    ) -> dict[str, int]:
        """Get prediction counts for an endpoint."""
        from datetime import datetime, timedelta
        from google.cloud.monitoring_v3 import ListTimeSeriesRequest
        from google.cloud.monitoring_v3.enums import Alignment
        
        now = datetime.now()
        start_time = now - timedelta(days=days)
        
        project_name = f"projects/{self.project_id}"
        
        filter_str = f'resource.type="aiplatform_endpoint" AND resource.labels.endpoint_id="{endpoint}"'
        
        request = ListTimeSeriesRequest(
            name=project_name,
            filter=filter_str,
            interval=types.TimeInterval(
                start_time=start_time,
                end_time=now,
            ),
            aggregation=types.Aggregation(
                alignment_period=timedelta(hours=1),
                per_series_aligner=Alignment.ALIGN_RATE,
            ),
        )
        
        time_series = self.metric_client.list_time_series(request=request)
        
        counts = {"total": 0, "successful": 0, "failed": 0}
        for series in time_series:
            for point in series.points:
                counts["total"] += int(point.value.double_value)
        
        return counts