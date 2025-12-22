import os
import configparser
import torch
import shutil
import numpy as np
from sakt_core.models import SAKT

# --- 1. Environment and Constants ---
CONFIG_DIR = 'config'
ARTIFACTS_DIR = 'artifacts' # Use standard artifacts dir to match ModelRunner
TRAIN_CONFIG_PATH = os.path.join(CONFIG_DIR, 'train_config.ini')
DISTILLATION_CONFIG_PATH = os.path.join(CONFIG_DIR, 'distillation_config.ini')

if not os.path.exists(CONFIG_DIR):
    os.makedirs(CONFIG_DIR)
if not os.path.exists(ARTIFACTS_DIR):
    os.makedirs(ARTIFACTS_DIR)

# --- 2. Dummy Configuration Setup ---
_test_train_config = configparser.ConfigParser()
_test_train_config["train_config"] = {
    "batch_size": "1",
    "number_epochs": "1",
    "train_ratio": "0.5",
    "learning_rate": "0.001",
    "optimizer": "adam",
    "sequence_length": "1"
}
_test_train_config["sakt"] = {
    "n": "100",
    "d": "128",
    "number_attention_heads": "8",
    "dropout": "0.1",
    "number_questions": "100"
}
with open(TRAIN_CONFIG_PATH, 'w') as f:
    _test_train_config.write(f)

# .npy files needed by ModelRunner
np.save(os.path.join(ARTIFACTS_DIR, 'train_config.npy'), dict(_test_train_config["train_config"]))
model_config_dict = {
    "n": 100, "d": 128, "number_attention_heads": 8,
    "dropout": 0.1, "number_questions": 100
}
np.save(os.path.join(ARTIFACTS_DIR, 'model_config.npy'), model_config_dict)
question_to_index = {str(i): i for i in range(100)}
np.save(os.path.join(ARTIFACTS_DIR, 'question_to_index.npy'), question_to_index)

# --- 3. Dummy Teacher Model ---
teacher = SAKT(100, 100, 128, 8, 0.1)
torch.save(teacher.state_dict(), os.path.join(ARTIFACTS_DIR, "teacher_model.pth"))
torch.save(teacher.state_dict(), os.path.join(ARTIFACTS_DIR, "sakt_model.pth"))

# --- 4. Dataset setup ---
if not os.path.exists('dataset/ai_hub_sample.csv'):
    os.makedirs('dataset', exist_ok=True)
    with open('dataset/ai_hub_sample.csv', 'w') as f:
        f.write("learnerID,assessmentItemID,answerCode\n")
        f.write("user1,q1,1\nuser1,q2,0\nuser2,q1,0\nuser2,q2,1\n")

if not os.path.exists('dataset/test_data.csv'):
    with open('dataset/test_data.csv', 'w') as f:
        f.write("inputs,labels\n")
        f.write('"[0,1,2]","[0,1,1]"\n')

# --- 5. Finally Import App ---
from fastapi.testclient import TestClient
from api.rest import app

client = TestClient(app)

class TestAPI:
    """Test class for the API."""

    def test_read_root(self):
        """Test the root endpoint."""
        response = client.get("/")
        assert response.status_code == 200
        assert response.json() == {"message": "Welcome to the SAKT Service"}

    def test_predict_scores_endpoint(self):
        """Test the predict_scores endpoint."""
        # Use strings to match str keys in question_to_index
        questions = ["1", "2"]
        answers = [1, 0]
        response = client.post(
            "/predict_scores",
            json={"questions": questions, "answers": answers}
        )
        assert response.status_code == 200
        assert "prediction_scores" in response.json()

    def test_train_endpoint(self):
        """Test the /train endpoint."""
        response = client.post("/train", json={"device": "cpu"})
        assert response.status_code == 200
        assert response.json() == {"message": "SAKT model training started in background."}

    def test_distill_endpoint(self):
        """Test the /distill endpoint."""
        response = client.post("/distill", json={"device": "cpu", "teacher_model": "teacher_model.pth"})
        assert response.status_code == 200
        assert response.json() == {"message": "Knowledge distillation started in background."}

    def test_predict_scores_invalid_questions(self):
        """Test the predict_scores endpoint with invalid questions."""
        response = client.post(
            "/predict_scores",
            json={"questions": ["invalid_q"], "answers": [1]}
        )
        assert response.status_code == 400
        assert "No valid questions found" in response.json()["detail"]
        assert "Invalid questions: ['invalid_q']" in response.json()["detail"]