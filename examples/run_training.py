from sakt_core.train import RunModel
from sakt_core.data_loader import AIHUB
import configparser
import os

def setup_config(config_path):
    config = configparser.ConfigParser()
    config["train_config"] = {
        "batch_size": "64",
        "number_epochs": "10",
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
        "number_questions": "0" # This will be updated by the dataloader
    }
    with open(config_path, 'w') as configfile:
        config.write(configfile)

def run_training_example():
    """
    An example of how to run the training process.
    """
    config_dir = 'config'
    artifacts_dir = 'artifacts' # Define artifacts directory
    
    if not os.path.exists(config_dir):
        os.makedirs(config_dir)

    if not os.path.exists(artifacts_dir): # Ensure artifacts directory exists
        os.makedirs(artifacts_dir)
        
    config_path = os.path.join(config_dir, 'train_config.ini')
    setup_config(config_path)
    
    # The AIHUB dataloader expects 'dataset/ai_hub_sample.csv' to exist.
    # Make sure you have the data in the correct path.
    # For this example, we'll assume the data is present.
    if not os.path.exists('dataset/ai_hub_sample.csv'):
        print("Please download the AI HUB sample dataset and place it in 'dataset/ai_hub_sample.csv'")
        # As a placeholder, let's create a dummy file.
        os.makedirs('dataset', exist_ok=True)
        with open('dataset/ai_hub_sample.csv', 'w') as f:
            f.write("learnerID,assessmentItemID,answerCode\n")
            f.write("user1,q1,1\n")
            f.write("user1,q2,0\n")
            f.write("user2,q1,0\n")
            f.write("user2,q2,1\n")

    print("Running training example...")
    runner = RunModel(config_path=config_path, dataset_class=AIHUB, save_dir=artifacts_dir)
    runner.run_model()
    print("Training example finished.")

if __name__ == '__main__':
    run_training_example()
