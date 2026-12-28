import sys
import asyncio
from contextlib import asynccontextmanager
from fastapi import FastAPI, BackgroundTasks, HTTPException
from pydantic import BaseModel, Field
from sakt_core.utils import set_logging
from sakt_core.train import RunModel
from sakt_core.distillation import Knowledge_Distillation
from sakt_core.data_loader import AIHUB, Test as TestDataset
from sakt_core.model_service import ModelRunner
import os
import configparser
import torch
from typing import List

try:
    logger, _ = set_logging("sakt_service", "api")

    app = FastAPI()


    # --- Constants and Configuration Setup ---
    CONFIG_DIR = 'config'
    TRAIN_CONFIG_PATH = os.path.join(CONFIG_DIR, 'train_config.ini')
    DISTILLATION_CONFIG_PATH = os.path.join(CONFIG_DIR, 'distillation_config.ini')
    ARTIFACTS_DIR = 'artifacts' # Define artifacts directory

    if not os.path.exists(CONFIG_DIR):
        os.makedirs(CONFIG_DIR)

    if not os.path.exists(ARTIFACTS_DIR): # Ensure artifacts directory exists
        os.makedirs(ARTIFACTS_DIR)

    # --- Helper functions for config and data setup ---
    def setup_train_config(config_path):
        config = configparser.ConfigParser()
        config["train_config"] = {
            "batch_size": "64",
            "number_epochs": "1", # Reduced epochs for quick demo
            "train_ratio": "0.8",
            "learning_rate": "0.001",
            "optimizer": "adam",
            "sequence_length": "100"
        }
        config["sakt"] = {
            "n": "100",
            "d": "128",
            "number_attention_heads": "8",
            "dropout": "0.1",
            "number_questions": "1000" # Dummy value, will be updated by dataloader
        }
        with open(config_path, 'w') as configfile:
            config.write(configfile)

    def setup_distillation_config(config_path):
        config = configparser.ConfigParser()
        config["distillation"] = {
            "device": "cpu", # Default device
            "epochs": "1", # Reduced epochs for quick demo
            "train_ratio": "0.8",
            "batch_size": "32",
            "learning_rate": "0.001"
        }
        config["teacher_model"] = {
            "n": "100",
            "d": "128",
            "number_attention_heads": "8",
            "dropout": "0.1",
            "number_questions": "1000",
            "checkpoint_path": "teacher_model.pth"
        }
        config["student_model"] = {
            "n": "100",
            "d": "128",
            "number_attention_heads": "8",
            "dropout": "0.1",
            "number_questions": "1000"
        }
        with open(config_path, 'w') as configfile:
            config.write(configfile)

    # Pydantic models for API requests
    class TrainingRequest(BaseModel):
        device: str = Field("cpu", description="The device to use for training (e.g., 'cpu', 'cuda:0').")
        ddp_enabled: bool = Field(False, description="Enable Distributed Data Parallel (DDP) training.")
        train_data: str = Field("ai_hub", description="The dataset to use for training (default: 'ai_hub').")

    class DistillationRequest(BaseModel):
        device: str = "cpu"
        teacher_model: str = Field("teacher_model.pth", description="The teacher model checkpoint file.")
        save_dir: str = ARTIFACTS_DIR

    class PredictScoresRequest(BaseModel):
        questions: List[object] # Use object to allow both int and str
        answers: List[int]

        model_config = {
            "json_schema_extra": {
                "example": {
                    "questions": ["q1", "q2"],
                    "answers": [1, 0]
                }
            }
        }

    # Write config files if they don't exist
    if not os.path.exists(TRAIN_CONFIG_PATH):
        setup_train_config(TRAIN_CONFIG_PATH)
    
    _train_config = configparser.ConfigParser()
    _train_config.read(TRAIN_CONFIG_PATH)
    if not _train_config.has_section("sakt"):
        _train_config["sakt"] = {}
    _train_config["sakt"]["number_questions"] = "1000"

    if not os.path.exists(DISTILLATION_CONFIG_PATH):
        setup_distillation_config(DISTILLATION_CONFIG_PATH)

    # Global ModelRunner initialization (Lazy)
    predict_model_global = ModelRunner("sakt")
    app.state.predict_model = predict_model_global

    # Dummy data setup
    if not os.path.exists('dataset/ai_hub_sample.csv'):
        os.makedirs('dataset', exist_ok=True)
        with open('dataset/ai_hub_sample.csv', 'w') as f:
            f.write("learnerID,assessmentItemID,answerCode\n")
            f.write("user1,q1,1\n")
            f.write("user1,q2,0\n")
            f.write("user1,q3,1\n")
            f.write("user2,q1,0\n")
            f.write("user2,q2,1\n")
            f.write("user2,q3,0\n")
            f.write("user3,q1,1\n")
            f.write("user3,q2,1\n")
            f.write("user3,q3,1\n")
            f.write("user4,q1,0\n")
            f.write("user4,q2,0\n")
            f.write("user4,q3,0\n")
            
    if not os.path.exists('dataset/test_data.csv'):
        with open('dataset/test_data.csv', 'w') as f:
            f.write("inputs,labels\n")
            f.write('"[0,1,2]","[0,1,1]"\n')
            f.write('"[1,2,3]","[1,1,1]"\n')
            f.write('"[0,2,4]","[0,1,0]"\n')

    # Dummy teacher model
    from sakt_core.models import SAKT
    distillation_config_parser = configparser.ConfigParser()
    distillation_config_parser.read(DISTILLATION_CONFIG_PATH)
    teacher_model_config = dict(distillation_config_parser.items("teacher_model"))

    num_q = int(teacher_model_config.get("number_questions", "10"))
    n_val = int(teacher_model_config.get("n", "1"))
    d_val = int(teacher_model_config.get("d", "1"))
    num_heads = int(teacher_model_config.get("number_attention_heads", "1"))
    dropout_val = float(teacher_model_config.get("dropout", "0.0"))

    teacher = SAKT(
        number_questions=num_q,
        n=n_val,
        d=d_val,
        number_attention_heads=num_heads,
        dropout=dropout_val
    )
    torch.save(teacher.state_dict(), os.path.join(ARTIFACTS_DIR, "teacher_model.pth"))

except Exception as startup_exception:
    print(f"FATAL ERROR during API startup: {startup_exception}", file=sys.stderr)
    import traceback
    traceback.print_exc(file=sys.stderr)
    raise

@app.get("/")
def read_root():
    return {"message": "Welcome to the SAKT Service"}

@app.get("/status")
def get_status():
    """Returns the status of the prediction model."""
    if app.state.predict_model and app.state.predict_model.model is not None:
        return {"status": "Ready", "model": "SAKT"}
    return {"status": "No model loaded", "message": "Please run a training job via /train first."}

@app.post("/predict_scores")
async def get_prediction_scores(request_data: PredictScoresRequest):
    if app.state.predict_model is None:
        raise HTTPException(status_code=503, detail="Prediction model is not loaded. Please run a training job first.")

    try:
        prediction_scores = app.state.predict_model.run(
            request_data.questions,
            request_data.answers
        )
    except ValueError as e:
        logger.warning(f"Invalid input questions: {e}")
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        logger.error(f"Error during model prediction: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=f"Model prediction failed: {e}")
    return {"prediction_scores": prediction_scores}

@app.post("/train")
async def start_training(request: TrainingRequest, background_tasks: BackgroundTasks):
    logger.info(f"Normal training API called. Device: {request.device}")
    try:
        dataset_map = {"ai_hub": AIHUB}
        data_class = dataset_map.get(request.train_data.lower(), AIHUB)
        
        runner = RunModel(config_path=TRAIN_CONFIG_PATH, dataset_class=data_class, device=request.device, save_dir=ARTIFACTS_DIR, ddp_enabled=request.ddp_enabled)
        background_tasks.add_task(runner.run_model)
        return {"message": "SAKT model training started in background."}
    except Exception as e:
        logger.error(f"Error starting training: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=f"Failed to start training: {e}")

@app.post("/distill")
async def start_distillation(request: DistillationRequest, background_tasks: BackgroundTasks):
    logger.info(f"Lightweight training (Knowledge Distillation) API called. Device: {request.device}")
    try:
        kd = Knowledge_Distillation(
            config_path=DISTILLATION_CONFIG_PATH, 
            dataset_class=TestDataset, 
            device=request.device, 
            save_dir=ARTIFACTS_DIR,
            teacher_checkpoint=request.teacher_model
        )
        background_tasks.add_task(kd.train)
        return {"message": "Knowledge distillation started in background."}
    except Exception as e:
        logger.error(f"Error starting distillation: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=f"Failed to start distillation: {e}")