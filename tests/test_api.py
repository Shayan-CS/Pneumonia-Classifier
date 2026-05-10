"""
Unit tests for the Pneumonia Classifier API
"""

import pytest
from fastapi.testclient import TestClient
from PIL import Image
import io
import numpy as np

from main import app

# Create test client
client = TestClient(app)

# Fixtures
@pytest.fixture
def sample_image():
    """Create a sample test image"""
    # Create a simple 224x224 RGB image
    img_array = np.random.randint(0, 255, (224, 224, 3), dtype=np.uint8)
    img = Image.fromarray(img_array)
    
    # Convert to bytes
    img_bytes = io.BytesIO()
    img.save(img_bytes, format='PNG')
    img_bytes.seek(0)
    return img_bytes

# Tests
class TestHealthEndpoint:
    def test_health_check(self):
        """Test health check endpoint"""
        response = client.get("/api/v1/health")
        assert response.status_code == 200
        data = response.json()
        assert data["status"] == "healthy"
        assert "model_loaded" in data
        assert "timestamp" in data

class TestRootEndpoints:
    def test_root(self):
        """Test root endpoint"""
        response = client.get("/")
        assert response.status_code == 200
        data = response.json()
        assert "message" in data
        assert data["message"] == "🫁 Pneumonia Classifier API"
    
    def test_api_root(self):
        """Test API root endpoint"""
        response = client.get("/api/v1")
        assert response.status_code == 200
        data = response.json()
        assert data["version"] == "1.0.0"
        assert "endpoints" in data

class TestModelInfoEndpoint:
    def test_model_info(self):
        """Test model info endpoint"""
        response = client.get("/api/v1/model-info")
        assert response.status_code == 200
        data = response.json()
        assert data["name"] == "ResNet18 Pneumonia Classifier"
        assert data["input_size"] == [224, 224]
        assert data["num_classes"] == 2
        assert set(data["classes"]) == {"NORMAL", "PNEUMONIA"}

class TestStatsEndpoint:
    def test_stats(self):
        """Test API stats endpoint"""
        response = client.get("/api/v1/stats")
        assert response.status_code == 200
        data = response.json()
        assert "version" in data
        assert "uptime" in data
        assert "endpoints" in data

class TestPredictEndpoint:
    def test_predict_missing_file(self):
        """Test predict without file"""
        response = client.post("/api/v1/predict")
        assert response.status_code == 422  # Unprocessable Entity
    
    def test_predict_invalid_file_type(self, sample_image):
        """Test predict with invalid file type"""
        response = client.post(
            "/api/v1/predict",
            files={"file": ("test.txt", b"not an image", "text/plain")}
        )
        assert response.status_code == 400
    
    def test_predict_with_valid_image(self, sample_image):
        """Test predict with valid image"""
        response = client.post(
            "/api/v1/predict",
            files={"file": ("test.png", sample_image, "image/png")}
        )
        assert response.status_code == 200
        data = response.json()
        assert "label" in data
        assert data["label"] in ["NORMAL", "PNEUMONIA"]
        assert "confidence" in data
        assert 0 <= data["confidence"] <= 100
        assert "scores" in data
        assert isinstance(data["scores"], dict)
        assert "timestamp" in data

class TestBatchPredictEndpoint:
    def test_batch_predict_empty(self):
        """Test batch predict without files"""
        response = client.post("/api/v1/batch-predict")
        assert response.status_code == 422
    
    def test_batch_predict_multiple_files(self, sample_image):
        """Test batch predict with multiple files"""
        files = [
            ("files", ("test1.png", io.BytesIO(sample_image.getvalue()), "image/png")),
            ("files", ("test2.png", io.BytesIO(sample_image.getvalue()), "image/png")),
        ]
        response = client.post("/api/v1/batch-predict", files=files)
        assert response.status_code == 200
        data = response.json()
        assert data["total"] == 2
        assert data["processed"] == 2
        assert len(data["results"]) == 2
    
    def test_batch_predict_too_many_files(self, sample_image):
        """Test batch predict with too many files (>100)"""
        files = [
            ("files", ("test.png", io.BytesIO(sample_image.getvalue()), "image/png"))
            for _ in range(101)
        ]
        response = client.post("/api/v1/batch-predict", files=files)
        assert response.status_code == 400

class TestErrorHandling:
    def test_404_endpoint(self):
        """Test 404 error"""
        response = client.get("/api/v1/nonexistent")
        assert response.status_code == 404
    
    def test_method_not_allowed(self):
        """Test method not allowed"""
        response = client.get("/api/v1/predict")
        assert response.status_code == 405

# Run tests
if __name__ == "__main__":
    pytest.main([__file__, "-v"])
