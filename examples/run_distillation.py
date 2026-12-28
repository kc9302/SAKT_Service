from sakt_core.distillation import Knowledge_Distillation
from sakt_core.data_loader import Test
import configparser
import os
import torch

def setup_config(config_path):
    config = configparser.ConfigParser()
    config["distillation"] = {
        "device": "cpu",
        "epochs": "2",
        "train_ratio": "0.8",
        "batch_size": "32",
        "learning_rate": "0.001"
    }
    config["teacher_model"] = {
        "n": "100",
        "d": "128",
        "number_attention_heads": "8",
        "dropout": "0.1",
        "number_questions": "1000", # Example value
        "checkpoint_path": "teacher_model.pth"
    }
    config["student_model"] = {
        "n": "100",
        "d": "64",
        "number_attention_heads": "4",
        "dropout": "0.1",
        "number_questions": "1000" # Example value
    }
    with open(config_path, 'w') as configfile:
        config.write(configfile)

def run_distillation_example():
    """
    An example of how to run the knowledge distillation process.
    """
    config_dir = 'config'
    artifacts_dir = 'artifacts' # Define artifacts directory
    
    if not os.path.exists(config_dir):
        os.makedirs(config_dir)

    if not os.path.exists(artifacts_dir): # Ensure artifacts directory exists
        os.makedirs(artifacts_dir)
        
    config_path = os.path.join(config_dir, 'distillation_config.ini')
    setup_config(config_path)

    # This example requires a pre-trained teacher model.
    # We will create a dummy teacher model checkpoint for this example.
    from sakt_core.models import SAKT
    teacher = SAKT(
        number_questions=1000,
        n=100,
        d=128,
        number_attention_heads=8,
        dropout=0.1
    )
    torch.save(teacher.state_dict(), os.path.join(artifacts_dir, "teacher_model.pth"))
    
    # The Test dataloader expects 'dataset/test_data.csv' to exist.
    if not os.path.exists('dataset/test_data.csv'):
        with open('dataset/test_data.csv', 'w') as f:
            f.write("inputs,labels\n")
            f.write("[1,2,3],[0,1,1]\n")
            f.write("[4,5,6],[1,0,1]\n")

    print("Running distillation example...")
    kd = Knowledge_Distillation(
        config_path=config_path,
        dataset_class=Test,
        save_dir=artifacts_dir,
        teacher_checkpoint="teacher_model.pth",
    )
    kd.train()
    print("Distillation example finished.")

if __name__ == '__main__':
    run_distillation_example()
