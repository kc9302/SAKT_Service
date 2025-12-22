import numpy as np
import os

import logging
import torch
from torch.utils.data import DataLoader, random_split, DistributedSampler
from torch.optim import Adam
from torch.optim.lr_scheduler import ReduceLROnPlateau
from torch.nn.functional import binary_cross_entropy
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP


from sakt_core.data_loader import AIHUB
from sakt_core.utils import collate_fn_train as collate_fn
from sakt_core.models import SAKT
import torchmetrics
import configparser


torch.set_float32_matmul_precision('high')

class RunModel:

    def __init__(self, config_path: str, dataset_class, model_name: str = 'sakt', device: str = "cpu", save_dir: str = '.', ddp_enabled: bool = False):
        self.config = configparser.ConfigParser()
        self.config.read(config_path)

        self.model_name = model_name
        self.model_config = dict(self.config.items(self.model_name))
        self.train_config = dict(self.config.items("train_config"))

        self.batch_size = int(self.train_config["batch_size"])
        self.number_epochs = int(self.train_config["number_epochs"])
        self.train_ratio = float(self.train_config["train_ratio"])
        self.validate_rate = float(1 - self.train_ratio)
        self.learning_rate = float(self.train_config["learning_rate"])
        self.optimizer = self.train_config["optimizer"]
        self.sequence_length = int(self.train_config["sequence_length"])

        self.n = int(self.model_config["n"])
        self.d = int(self.model_config["d"])
        self.number_attention_heads = int(self.model_config["number_attention_heads"])
        self.dropout = float(self.model_config["dropout"])
        self.device = torch.device(device) # Store the device
        self.save_dir = save_dir # Store the save directory
        self.ddp_enabled = ddp_enabled

        self.rank = 0
        self.world_size = 1
        if self.ddp_enabled:
            # Initialize distributed environment
            dist.init_process_group(backend='nccl' if 'cuda' in device else 'gloo')
            self.rank = dist.get_rank()
            self.world_size = dist.get_world_size()
            self.device = torch.device(f"cuda:{self.rank}" if 'cuda' in device else f"cpu") # Assign specific device for DDP rank
            logging.info(f"DDP initialized: rank={self.rank}, world_size={self.world_size}, device={self.device}")

        self.dataset = dataset_class(sequence_length=self.sequence_length)
        self.model_config["number_questions"] = str(self.dataset.number_question)

        # Save the updated model_config to model_config.npy
        if self.save_dir.endswith("artifacts"):
            artifacts_path = self.save_dir
        else:
            artifacts_path = os.path.join(self.save_dir, "artifacts")
        os.makedirs(artifacts_path, exist_ok=True)
        
        logging.info(f"Attempting to save model_config.npy to: {os.path.join(artifacts_path, 'model_config.npy')}")
        try:
            np.save(os.path.join(artifacts_path, 'model_config.npy'), self.model_config)
            logging.info("model_config.npy saved successfully.")
        except Exception as e:
            logging.error(f"Failed to save model_config.npy: {e}", exc_info=True)

        dataset_size = len(self.dataset)
        train_size = int(dataset_size * self.train_ratio)
        remaining_size = dataset_size - train_size
        validation_size = int(remaining_size * 0.5)
        test_size = remaining_size - validation_size

        # For DDP, ensure that only the main process (rank 0) performs the random_split to avoid different splits across processes.
        # Then, each process creates its own DataLoader with DistributedSampler.
        if self.ddp_enabled and self.rank != 0:
            dist.barrier() # Wait for rank 0 to complete random_split

        if self.rank == 0:
            train_dataset, validation_dataset, test_dataset = random_split(
                self.dataset,
                [train_size, validation_size, test_size],
                generator=torch.Generator(device=self.device) # Use the specified device
            )
            # Share the split information with other processes if necessary (e.g., via broadcast)
            # For simplicity, here we'll assume the random seed for Generator is consistent or a fixed seed is used.
            # A more robust solution might involve broadcasting the generator's state or dataset indices.
            if self.ddp_enabled:
                dist.barrier() # Notify other ranks that split is done
        else:
            # Other ranks will receive the split information or recreate it with the same seed
            # For now, we'll assume consistent random_split due to fixed seed for generator.
            train_dataset, validation_dataset, test_dataset = random_split(
                self.dataset,
                [train_size, validation_size, test_size],
                generator=torch.Generator(device=self.device)
            )

        self.train_sampler = DistributedSampler(train_dataset, num_replicas=self.world_size, rank=self.rank) if self.ddp_enabled else None
        self.validation_sampler = DistributedSampler(validation_dataset, num_replicas=self.world_size, rank=self.rank) if self.ddp_enabled else None
        self.test_sampler = DistributedSampler(test_dataset, num_replicas=self.world_size, rank=self.rank) if self.ddp_enabled else None
        
        self.train_loader = DataLoader(train_dataset, collate_fn=collate_fn, batch_size=self.batch_size, sampler=self.train_sampler)
        self.validation_loader = DataLoader(validation_dataset, collate_fn=collate_fn, batch_size=self.batch_size, sampler=self.validation_sampler)
        self.test_loader = DataLoader(test_dataset, collate_fn=collate_fn, batch_size=self.batch_size, sampler=self.test_sampler)


    def run_model(self):
        sakt_model = SAKT(
            number_questions=int(self.dataset.number_question),
            n=self.n,
            d=self.d,
            number_attention_heads=self.number_attention_heads,
            dropout=self.dropout
        ).to(self.device)

        if self.ddp_enabled:
            # Check if device is CPU and backend is 'nccl', if so, change to 'gloo'
            # NCLL is for GPU based communication
            if 'cuda' not in str(self.device) and dist.get_backend() == 'nccl':
                dist.destroy_process_group()
                dist.init_process_group(backend='gloo') # Re-initialize with gloo for CPU
            sakt_model = DDP(sakt_model, device_ids=[self.device] if 'cuda' in str(self.device) else None)
        
        optimizer = Adam(sakt_model.parameters(), lr=self.learning_rate)
        scheduler = ReduceLROnPlateau(optimizer, mode='min', factor=0.1, patience=5, verbose=True)

        best_val_loss = float('inf')
        patience_counter = 0
        patience = 10 # Define patience for early stopping

        if self.rank == 0:
            logging.info("Starting custom PyTorch training loop...")

        for epoch in range(self.number_epochs):
            if self.ddp_enabled:
                self.train_sampler.set_epoch(epoch)
                self.validation_sampler.set_epoch(epoch)
                self.test_sampler.set_epoch(epoch) # Set epoch for test sampler as well
            
            sakt_model.train()
            total_train_loss = 0
            for batch_idx, (question, response, question_shift, response_shift, masked) in enumerate(self.train_loader):
                question, response, question_shift, response_shift, masked = \
                    question.to(self.device), response.to(self.device), question_shift.to(self.device), \
                    response_shift.to(self.device), masked.to(self.device)

                predict, _ = sakt_model(question.long(), response.long(), question_shift.long())
                
                predict = torch.masked_select(predict, masked).float()
                true_score = torch.masked_select(response_shift, masked).float()

                if true_score.numel() == 0:
                    train_loss = 0.0
                else:
                    train_loss = binary_cross_entropy(predict, true_score)
                
                optimizer.zero_grad()
                if train_loss != 0.0:
                    train_loss.backward()
                optimizer.step()
                total_train_loss += train_loss.item() if hasattr(train_loss, 'item') else train_loss
            
            # Calculate average train loss
            if len(self.train_loader) > 0:
                avg_train_loss = total_train_loss / len(self.train_loader)
                if self.ddp_enabled:
                    dist.reduce(torch.tensor(avg_train_loss).to(self.device), dst=0)
                    if self.rank == 0:
                        avg_train_loss = torch.tensor(avg_train_loss).item() / self.world_size
            else:
                avg_train_loss = 0.0
                if self.rank == 0:
                    logging.warning("Train loader is empty, avg_train_loss set to 0.0.")

            if self.rank == 0:
                logging.info(f"Epoch {epoch+1}/{self.number_epochs}, Train Loss: {avg_train_loss:.4f}")

            # Validation phase
            sakt_model.eval()
            total_val_loss = 0
            all_predicts = []
            all_true_scores = []
            with torch.no_grad():
                for batch_idx, (question, response, question_shift, response_shift, masked) in enumerate(self.validation_loader):
                    question, response, question_shift, response_shift, masked = \
                        question.to(self.device), response.to(self.device), question_shift.to(self.device), \
                        response_shift.to(self.device), masked.to(self.device)

                    predict, _ = sakt_model(question.long(), response.long(), question_shift.long())
                    
                    predict = torch.masked_select(predict, masked).float()
                    true_score = torch.masked_select(response_shift, masked).float()

                    if true_score.numel() == 0:
                        val_loss = 0.0
                    else:
                        val_loss = binary_cross_entropy(predict, true_score)
                    
                    total_val_loss += val_loss.item() if hasattr(val_loss, 'item') else val_loss
                    all_predicts.append(predict)
                    all_true_scores.append(true_score)

            # Calculate average validation loss
            if len(self.validation_loader) > 0:
                avg_val_loss = total_val_loss / len(self.validation_loader)
                if self.ddp_enabled:
                    dist.reduce(torch.tensor(avg_val_loss).to(self.device), dst=0)
                    if self.rank == 0:
                        avg_val_loss = torch.tensor(avg_val_loss).item() / self.world_size
            else:
                avg_val_loss = 0.0
                if self.rank == 0:
                    logging.warning("Validation loader is empty, avg_val_loss set to 0.0.")

            if self.rank == 0:
                logging.info(f"Epoch {epoch+1}/{self.number_epochs}, Val Loss: {avg_val_loss:.4f}")

                scheduler.step(avg_val_loss)

                # Early Stopping
                if avg_val_loss < best_val_loss:
                    best_val_loss = avg_val_loss
                    patience_counter = 0
                    # Save best model checkpoint
                    torch.save(sakt_model.state_dict(), os.path.join(self.save_dir, "sakt_model.pth"))
                    logging.info(f"Saved best model to {os.path.join(self.save_dir, 'sakt_model.pth')} with validation loss: {best_val_loss:.4f}")
                else:
                    patience_counter += 1
                    if patience_counter >= patience:
                        logging.info(f"Early stopping triggered after {epoch+1} epochs due to no improvement in validation loss.")
                        break
            
            if self.ddp_enabled:
                dist.barrier() # Ensure all processes wait for rank 0 to finish checkpointing/early stopping

        if self.rank == 0:
            logging.info("Training finished. Running final test phase...")

            # Load best model for testing
            if os.path.exists(os.path.join(self.save_dir, "sakt_model.pth")):
                sakt_model.load_state_dict(torch.load(os.path.join(self.save_dir, "sakt_model.pth"), map_location=self.device, weights_only=True))
                logging.info("Loaded best model for testing.")
            else:
                logging.warning("No best model checkpoint found. Using the last trained model for testing.")

        sakt_model.eval()
        total_test_loss = 0
        all_test_predicts = []
        all_test_true_scores = []
        with torch.no_grad():
            for batch_idx, (question, response, question_shift, response_shift, masked) in enumerate(self.test_loader):
                question, response, question_shift, response_shift, masked = \
                    question.to(self.device), response.to(self.device), question_shift.to(self.device), \
                    response_shift.to(self.device), masked.to(self.device)

                predict, _ = sakt_model(question.long(), response.long(), question_shift.long())
                
                predict = torch.masked_select(predict, masked).float()
                true_score = torch.masked_select(response_shift, masked).float()

                if true_score.numel() == 0:
                    test_loss = 0.0
                else:
                    test_loss = binary_cross_entropy(predict, true_score)

                total_test_loss += test_loss.item() if hasattr(test_loss, 'item') else test_loss
                all_test_predicts.append(predict)
                all_test_true_scores.append(true_score)
        
        # Calculate average test loss
        if len(self.test_loader) > 0:
            avg_test_loss = total_test_loss / len(self.test_loader)
            if self.ddp_enabled:
                dist.reduce(torch.tensor(avg_test_loss).to(self.device), dst=0)
                if self.rank == 0:
                    avg_test_loss = torch.tensor(avg_test_loss).item() / self.world_size
        else:
            avg_test_loss = 0.0
            if self.rank == 0:
                logging.warning("Test loader is empty, avg_test_loss set to 0.0.")
        
        if self.rank == 0:
            logging.info(f"Test Loss: {avg_test_loss:.4f}")

            # Calculate AUC for testing if possible
            try:
                # Flatten lists of tensors
                all_test_predicts_flat = torch.cat(all_test_predicts)
                all_test_true_scores_flat = torch.cat(all_test_true_scores)

                # Filter out batches with empty true_scores or single-class true_scores
                valid_indices = (all_test_true_scores_flat.numel() > 0) & \
                                (torch.unique(all_test_true_scores_flat).size(0) == 2)
                
                if valid_indices:
                    auc_metric = torchmetrics.AUROC(task="binary").to(self.device)
                    test_auc = auc_metric(all_test_predicts_flat, all_test_true_scores_flat.long())
                    logging.info(f"Test AUC: {test_auc:.4f}")
                else:
                    logging.warning("Could not calculate Test AUC: Not enough valid samples or single class in true scores.")

            except Exception as e:
                logging.error(f"Error calculating Test AUC: {e}", exc_info=True)
        
        if self.ddp_enabled:
            dist.destroy_process_group()


if __name__ == '__main__':
    # This is an example of how to run the training
    # Create a config file 'config/train_config.ini' with your settings
    # Example:
    # [train_config]
    # batch_size = 64
    # number_epochs = 10
    # train_ratio = 0.8
    # learning_rate = 0.001
    # optimizer = adam
    # sequence_length = 100
    #
    # [sakt]
    # n = 100
    # d = 128
    # number_attention_heads = 8
    # dropout = 0.1
    # number_questions = 0 # This will be updated by the dataloader

    # runner = RunModel(config_path='config/train_config.ini', dataset_class=AIHUB)
    # runner.run_model()
    pass