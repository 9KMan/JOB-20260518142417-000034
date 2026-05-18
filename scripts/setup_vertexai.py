#!/usr/bin/env python3
"""Setup Vertex AI resources for AI Data Pipeline Platform.

This script creates the necessary Vertex AI model endpoints
for the AI Data Pipeline Platform.
"""

import logging
import os
import sys

from google.cloud import aiplatform


logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)


PROJECT_ID = os.getenv("GCP_PROJECT_ID", "your-project-id")
LOCATION = os.getenv("VERTEX_LOCATION", "us-central1")
REGION = os.getenv("VERTEX_REGION", "us-central1")

aiplatform.init(project=PROJECT_ID, location=LOCATION)


def create_endpoint(
    display_name: str,
    description: str = "",
    labels: dict = None,
) -> aiplatform.Endpoint:
    """
    Create a Vertex AI endpoint.
    
    Args:
        display_name: Display name for the endpoint
        description: Description of the endpoint
        labels: Optional labels for the endpoint
        
    Returns:
        Created endpoint resource
    """
    endpoint = aiplatform.Endpoint.create(
        display_name=display_name,
        description=description,
        labels=labels or {},
        project=PROJECT_ID,
        location=LOCATION,
    )
    
    logger.info(f"Created endpoint: {endpoint.resource_name}")
    return endpoint


def deploy_model_to_endpoint(
    endpoint: aiplatform.Endpoint,
    model_resource_name: str,
    deployed_model_display_name: str = None,
    machine_type: str = "n1-standard-2",
    min_replica_count: int = 1,
    max_replica_count: int = 1,
) -> str:
    """
    Deploy a model to a Vertex AI endpoint.
    
    Args:
        endpoint: Vertex AI endpoint
        model_resource_name: Resource name of the model to deploy
        deployed_model_display_name: Display name for deployed model
        machine_type: Machine type for deployment
        min_replica_count: Minimum number of replicas
        max_replica_count: Maximum number of replicas
        
    Returns:
        Deployed model resource name
    """
    model = aiplatform.Model(model_resource_name)
    
    deployed_model = endpoint.deploy(
        model=model,
        deployed_model_display_name=deployed_model_display_name or model.display_name,
        machine_type=machine_type,
        min_replica_count=min_replica_count,
        max_replica_count=max_replica_count,
    )
    
    logger.info(f"Deployed model to endpoint: {deployed_model.resource_name}")
    return deployed_model.resource_name


def list_endpoints() -> list[aiplatform.Endpoint]:
    """List all Vertex AI endpoints in the project."""
    endpoints = aiplatform.Endpoint.list(
        project=PROJECT_ID,
        location=LOCATION,
    )
    
    for endpoint in endpoints:
        logger.info(f"Endpoint: {endpoint.display_name} - {endpoint.resource_name}")
    
    return endpoints


def main():
    """Main setup function."""
    logger.info(f"Setting up Vertex AI in project {PROJECT_ID}, location {LOCATION}")
    
    logger.info("Listing existing endpoints...")
    list_endpoints()
    
    logger.info("Vertex AI setup check complete!")
    logger.info("Note: Use the Vertex AI console or gcloud CLI to register and deploy models")


if __name__ == "__main__":
    main()