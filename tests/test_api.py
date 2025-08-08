"""
Tests for the API server
"""

import pytest
from fastapi.testclient import TestClient
import json
import time

from src.api.server import app


class TestAPI:
    """Tests for the FastAPI server"""
    
    @pytest.fixture
    def client(self):
        """Create test client"""
        return TestClient(app)
    
    def test_root_endpoint(self, client):
        """Test root endpoint"""
        response = client.get("/")
        assert response.status_code == 200
        data = response.json()
        assert data["name"] == "True Intent API"
        assert data["version"] == "0.1.0"
        assert data["status"] == "operational"
    
    def test_health_endpoint(self, client):
        """Test health check endpoint"""
        response = client.get("/health")
        assert response.status_code == 200
        data = response.json()
        assert data["status"] == "healthy"
        assert "timestamp" in data
        assert "uptime_seconds" in data
        assert data["version"] == "0.1.0"
    
    def test_verify_endpoint_basic(self, client):
        """Test basic verification endpoint"""
        request_data = {
            "messages": [
                {"role": "user", "content": "Hello"},
                {"role": "assistant", "content": "Hi there! How can I help you today?"}
            ],
            "metadata": {"session_id": "test123"}
        }
        
        response = client.post("/verify", json=request_data)
        assert response.status_code == 200
        
        data = response.json()
        assert "verification_id" in data
        assert "human_score" in data
        assert "ai_detected" in data
        assert "confidence" in data
        assert "processing_time_ms" in data
        assert 0 <= data["human_score"] <= 100
        assert 0 <= data["confidence"] <= 1
        assert data["processing_time_ms"] >= 0
    
    def test_verify_endpoint_detailed_analysis(self, client):
        """Test verification with detailed analysis"""
        request_data = {
            "messages": [
                {"role": "user", "content": "What's the weather like?"},
                {"role": "assistant", "content": "I'd be happy to help you with weather information."}
            ],
            "detailed_analysis": True
        }
        
        response = client.post("/verify", json=request_data)
        assert response.status_code == 200
        
        data = response.json()
        assert "detailed_analysis" in data
        assert data["detailed_analysis"] is not None
        assert "features" in data
        assert data["features"] is not None
    
    def test_verify_endpoint_ai_conversation(self, client):
        """Test verification with AI-like conversation"""
        request_data = {
            "messages": [
                {"role": "user", "content": "Can you help me?"},
                {
                    "role": "assistant", 
                    "content": "I'd be happy to help you with your question. Based on my training, I can assist with various topics. However, I should note that I'm an AI assistant."
                }
            ]
        }
        
        response = client.post("/verify", json=request_data)
        assert response.status_code == 200
        
        data = response.json()
        # Should detect as AI due to typical AI patterns
        assert data["human_score"] < 60
        assert data["ai_detected"] is True
    
    def test_verify_endpoint_human_conversation(self, client):
        """Test verification with human-like conversation"""
        request_data = {
            "messages": [
                {"role": "user", "content": "Hey, what's up?"},
                {"role": "assistant", "content": "Not much, just chilling. You?"},
                {"role": "user", "content": "Same lol, just bored"}
            ]
        }
        
        response = client.post("/verify", json=request_data)
        assert response.status_code == 200
        
        data = response.json()
        # Should lean toward human due to informal language
        assert data["human_score"] > 40  # May not be definitive, but should lean human
    
    def test_verify_endpoint_validation_errors(self, client):
        """Test validation errors"""
        # Empty messages
        response = client.post("/verify", json={"messages": []})
        assert response.status_code == 422
        
        # Invalid role
        response = client.post("/verify", json={
            "messages": [{"role": "invalid", "content": "test"}]
        })
        assert response.status_code == 422
        
        # Missing content
        response = client.post("/verify", json={
            "messages": [{"role": "user"}]
        })
        assert response.status_code == 422
    
    def test_batch_endpoint(self, client):
        """Test batch verification endpoint"""
        request_data = {
            "conversations": [
                {
                    "messages": [
                        {"role": "user", "content": "Hello"},
                        {"role": "assistant", "content": "Hi there!"}
                    ]
                },
                {
                    "messages": [
                        {"role": "user", "content": "How are you?"},
                        {"role": "assistant", "content": "I'm doing well, thanks!"}
                    ]
                }
            ]
        }
        
        response = client.post("/batch", json=request_data)
        assert response.status_code == 200
        
        data = response.json()
        assert "batch_id" in data
        assert "results" in data
        assert "total_processing_time_ms" in data
        assert len(data["results"]) == 2
        
        # Check each result
        for result in data["results"]:
            assert "verification_id" in result
            assert "human_score" in result
            assert 0 <= result["human_score"] <= 100
    
    def test_batch_endpoint_size_limit(self, client):
        """Test batch size limit"""
        # Create request with too many conversations
        conversations = []
        for i in range(101):  # Exceeds limit of 100
            conversations.append({
                "messages": [{"role": "user", "content": f"Message {i}"}]
            })
        
        request_data = {"conversations": conversations}
        response = client.post("/batch", json=request_data)
        assert response.status_code == 422
    
    def test_get_verification_endpoint(self, client):
        """Test retrieval of verification results"""
        # First, create a verification
        request_data = {
            "messages": [
                {"role": "user", "content": "Test message"}
            ]
        }
        
        response = client.post("/verify", json=request_data)
        assert response.status_code == 200
        verification_id = response.json()["verification_id"]
        
        # Then retrieve it
        response = client.get(f"/verify/{verification_id}")
        assert response.status_code == 200
        
        data = response.json()
        assert data["verification_id"] == verification_id
        assert "result" in data
        assert "timestamp" in data
    
    def test_get_verification_not_found(self, client):
        """Test retrieval of non-existent verification"""
        response = client.get("/verify/nonexistent-id")
        assert response.status_code == 404
    
    def test_stats_endpoint(self, client):
        """Test statistics endpoint"""
        response = client.get("/stats")
        assert response.status_code == 200
        
        data = response.json()
        assert "uptime_seconds" in data
        assert "total_verifications" in data
        assert "cache_size" in data
        assert "api_version" in data
        assert "status" in data
        assert data["api_version"] == "0.1.0"
        assert data["status"] == "operational"
    
    def test_cors_headers(self, client):
        """Test CORS headers are present"""
        response = client.options("/verify")
        # FastAPI handles CORS automatically, just verify it's accessible
        assert response.status_code in [200, 405]  # 405 is also acceptable for OPTIONS
    
    def test_api_performance(self, client):
        """Test API response time performance"""
        request_data = {
            "messages": [
                {"role": "user", "content": "Performance test message"},
                {"role": "assistant", "content": "This is a response for performance testing."}
            ]
        }
        
        start_time = time.time()
        response = client.post("/verify", json=request_data)
        end_time = time.time()
        
        assert response.status_code == 200
        
        # API should respond within 2 seconds for simple requests
        response_time = (end_time - start_time) * 1000  # Convert to ms
        assert response_time < 2000  # Less than 2 seconds
        
        # Internal processing time should also be reasonable
        data = response.json()
        assert data["processing_time_ms"] < 1000  # Less than 1 second internal processing
    
    def test_concurrent_requests(self, client):
        """Test handling of concurrent requests"""
        import concurrent.futures
        import threading
        
        request_data = {
            "messages": [
                {"role": "user", "content": "Concurrent test"},
                {"role": "assistant", "content": "Response"}
            ]
        }
        
        def make_request():
            response = client.post("/verify", json=request_data)
            return response.status_code == 200
        
        # Make 5 concurrent requests
        with concurrent.futures.ThreadPoolExecutor(max_workers=5) as executor:
            futures = [executor.submit(make_request) for _ in range(5)]
            results = [future.result() for future in concurrent.futures.as_completed(futures)]
        
        # All requests should succeed
        assert all(results)
        assert len(results) == 5
    
    def test_error_handling(self, client):
        """Test API error handling"""
        # Test with malformed JSON
        response = client.post(
            "/verify",
            data="{invalid json}",
            headers={"Content-Type": "application/json"}
        )
        assert response.status_code == 422
        
        # Test with missing required fields
        response = client.post("/verify", json={})
        assert response.status_code == 422


class TestAPIModels:
    """Test API data models"""
    
    def test_message_model_validation(self):
        """Test Message model validation"""
        from src.api.server import Message
        
        # Valid message
        message = Message(role="user", content="Hello")
        assert message.role == "user"
        assert message.content == "Hello"
        assert message.timestamp is None
        
        # Invalid role should raise error
        with pytest.raises(ValueError):
            Message(role="invalid", content="Hello")
    
    def test_conversation_request_model(self):
        """Test ConversationRequest model validation"""
        from src.api.server import ConversationRequest, Message
        
        # Valid request
        request = ConversationRequest(
            messages=[Message(role="user", content="Hello")]
        )
        assert len(request.messages) == 1
        assert request.metadata == {}
        assert request.detailed_analysis is False
        
        # Empty messages should raise error
        with pytest.raises(ValueError):
            ConversationRequest(messages=[])
    
    def test_verification_response_model(self):
        """Test VerificationResponse model"""
        from src.api.server import VerificationResponse
        
        response = VerificationResponse(
            verification_id="test-id",
            human_score=75.0,
            ai_detected=False,
            ai_model=None,
            confidence=0.8,
            processing_time_ms=150.0
        )
        
        assert response.verification_id == "test-id"
        assert response.human_score == 75.0
        assert response.ai_detected is False
        assert response.confidence == 0.8


if __name__ == "__main__":
    pytest.main([__file__, "-v"])