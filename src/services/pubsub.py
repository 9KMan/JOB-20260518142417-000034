"""Pub/Sub client service for AI Data Pipeline Platform."""

import json
import os
from typing import Any, Callable, Optional

from google.cloud import pubsub_v1
from google.cloud.pubsub_v1 import types
from google.cloud.pubsub_v1.subscriber.message import Message


class PubSubClient:
    """Pub/Sub client wrapper for publishing and subscribing."""
    
    def __init__(self, project_id: Optional[str] = None):
        """Initialize Pub/Sub client."""
        self.project_id = project_id or os.getenv("GCP_PROJECT_ID", "your-project-id")
        self.publisher = pubsub_v1.PublisherClient()
        self.subscriber = pubsub_v1.SubscriberClient()
    
    def publish(
        self,
        topic: str,
        data: dict[str, Any],
        attributes: Optional[dict[str, str]] = None,
    ) -> str:
        """
        Publish a message to a topic.
        
        Returns the message ID.
        """
        topic_path = self.publisher.topic_path(self.project_id, topic)
        
        message_data = json.dumps(data).encode("utf-8")
        
        future = self.publisher.publish(
            topic_path,
            message_data,
            **(attributes or {}),
        )
        
        return future.result()
    
    def subscribe(
        self,
        subscription: str,
        callback: Callable[[Message], None],
        timeout: Optional[float] = None,
    ) -> None:
        """Subscribe to a subscription and process messages."""
        subscription_path = self.subscriber.subscription_path(self.project_id, subscription)
        
        future = self.subscriber.subscribe(
            subscription_path,
            callback=callback,
        )
        
        try:
            future.result(timeout=timeout)
        except TimeoutError:
            future.cancel()
            raise
    
    def create_topic(self, topic: str) -> None:
        """Create a Pub/Sub topic if it doesn't exist."""
        topic_path = self.publisher.topic_path(self.project_id, topic)
        try:
            self.publisher.create_topic(topic_path)
        except Exception:
            pass
    
    def create_subscription(
        self,
        topic: str,
        subscription: str,
        push_endpoint: Optional[str] = None,
    ) -> None:
        """Create a subscription for a topic."""
        topic_path = self.publisher.topic_path(self.project_id, topic)
        subscription_path = self.subscriber.subscription_path(self.project_id, subscription)
        
        config = types.Subscription(
            topic=topic_path,
            push_config=types.PushConfig(push_endpoint=push_endpoint) if push_endpoint else None,
        )
        
        try:
            self.subscriber.create_subscription(subscription_path, config)
        except Exception:
            pass
    
    def delete_subscription(self, subscription: str) -> None:
        """Delete a subscription."""
        subscription_path = self.subscriber.subscription_path(self.project_id, subscription)
        self.subscriber.delete_subscription(subscription_path)
    
    def ack(self, subscription: str, ack_ids: list[str]) -> None:
        """Acknowledge messages."""
        subscription_path = self.subscriber.subscription_path(self.project_id, subscription)
        self.subscriber.acknowledge(subscription_path, ack_ids)


def get_default_client() -> PubSubClient:
    """Get default Pub/Sub client instance."""
    return PubSubClient()


TOPICS = {
    "predictions": "ai-pipeline-predictions",
    "evaluation": "ai-pipeline-evaluation",
    "ingestion": "ai-pipeline-ingestion",
    "notifications": "ai-pipeline-notifications",
}

SUBSCRIPTIONS = {
    "predictions": "ai-pipeline-predictions-sub",
    "evaluation": "ai-pipeline-evaluation-sub",
    "ingestion": "ai-pipeline-ingestion-sub",
    "notifications": "ai-pipeline-notifications-sub",
}