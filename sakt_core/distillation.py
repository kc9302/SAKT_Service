import torch
import os
import time
import logging
import psutil
import statistics as stats
import configparser
import torch.nn as nn
from torchmetrics.classification import BinaryAUROC
from torch.optim import Adam
from torch.optim.lr_scheduler import ReduceLROnPlateau

from sakt_core.utils import get_dataloaders, knowledge_distillation_loss
from sakt_core.models import SAKT, Student_SAKT

logger = logging.getLogger(__name__)

class KDLossBinary(nn.Module):
    """
    Knowledge Distillation for binary outputs:
    total = alpha * BCE_hard + (1-alpha) * BCE_soft(T) * T^2
    - logits_student, logits_teacher: raw logits (no sigmoid)
    - labels: 0/1 float tensor
    - mask: 0/1 or bool, same shape, True/1 = valid
    """
    def __init__(self, alpha: float = 0.5, T: float = 2.0, eps: float = 1e-6):
        super().__init__()
        assert 0.0 <= alpha <= 1.0
        assert T > 0.0
        self.alpha = alpha
        self.T = T
        self.eps = eps
        self.bce = nn.BCEWithLogitsLoss(reduction="none")

    def forward(self, logits_student, labels, logits_teacher, mask=None):
        # shapes: [B, L]
        if mask is None:
            mask = torch.ones_like(labels, dtype=torch.bool)
        else:
            mask = mask.bool()

        # hard label BCE
        labels = labels.to(logits_student.dtype)
        loss_hard = self.bce(logits_student, labels)  # [B, L]

        # soft targets from teacher with temperature
        with torch.no_grad():
            t_soft = torch.sigmoid(logits_teacher / self.T).clamp(self.eps, 1 - self.eps)

        loss_soft = self.bce(logits_student / self.T, t_soft)  # [B, L]
        loss_soft = loss_soft * (self.T * self.T)

        # masked mean
        mask_f = mask.float()
        denom = mask_f.sum().clamp_min(1.0)
        loss_hard = (loss_hard * mask_f).sum() / denom
        loss_soft = (loss_soft * mask_f).sum() / denom

        total = self.alpha * loss_hard + (1.0 - self.alpha) * loss_soft
        return total, loss_hard.detach(), loss_soft.detach()

def measure_usage(model, q_d, r_d, qy_d, device, name="model"):
    # Peak memory measurement (CUDA only)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
        with torch.no_grad():
            _ = model(q_d, r_d, qy_d, device)
        used = torch.cuda.max_memory_allocated() / 1024**2
        logger.info(f"[{name}] Peak memory: {used:.1f} MB")
    else:
        # For CPU, we just run it
        with torch.no_grad():
            _ = model(q_d, r_d, qy_d, device)

class Knowledge_Distillation:
    
    def __init__(self, config_path: str, dataset_class, device: str = "cpu", save_dir: str = '.', teacher_checkpoint: str = None):
        self.config = configparser.ConfigParser()
        self.config.read(config_path)

        self.distillation_config = dict(self.config.items("distillation"))
        self.teacher_config = dict(self.config.items("teacher_model"))
        self.student_config = dict(self.config.items("student_model"))
        self.dataset_class = dataset_class

        # Override teacher checkpoint if provided
        if teacher_checkpoint:
            from sakt_core.api_utils import find_datasets_path
            try:
                # We try to find the path relative to datasets or use as is
                p = find_datasets_path(teacher_checkpoint)
                if isinstance(p, tuple): p = p[1] # Compatibility with find_datasets_path returning tuple
                self.teacher_config["checkpoint_path"] = str(p)
            except Exception:
                # Fallback
                pass

        self.device = torch.device(device)
        self.save_dir = save_dir
        self.epochs = int(self.distillation_config.get("epochs", 100))
        
        self.train_loader, self.validation_loader, self.test_loader = get_dataloaders(
            dataset_class, 
            float(self.distillation_config.get("train_ratio", 0.8)),
            int(self.distillation_config.get("batch_size", 1024)),
            self.device
            )

        self.teacher_model = self._get_teacher_model()
        self.student_model = self._get_student_model()
        
        self.optimizer = Adam(self.student_model.parameters(), float(self.distillation_config.get("learning_rate", 0.001)))
        self.lr_scheduler = ReduceLROnPlateau(self.optimizer, mode='min', factor=0.1, patience=10)
           
        self.auroc = BinaryAUROC(thresholds=5).to(self.device)

    def _get_teacher_model(self):
        checkpoint_path = self.teacher_config["checkpoint_path"]
        logger.info(f"Loading teacher model from {checkpoint_path}")
        checkpoint = torch.load(checkpoint_path, map_location=self.device, weights_only=True)
        
        # State dict handling (prefix stripping)
        state_dict = checkpoint
        if any(k.startswith('model.') for k in checkpoint.keys()):
            logger.info("Detected 'model.' prefix in checkpoint keys. Stripping...")
            state_dict = {k[6:]: v for k, v in checkpoint.items() if k.startswith('model.')}

        # Infer dimensions
        inferred_num_questions = int(self.teacher_config["number_questions"])
        inferred_d = int(self.teacher_config["d"])
        inferred_n = int(self.teacher_config["n"])

        if "E.weight" in state_dict:
            inferred_num_questions = state_dict["E.weight"].shape[0]
            inferred_d = state_dict["E.weight"].shape[1]
            logger.info(f"Inferred teacher dimensions: number_questions={inferred_num_questions}, d={inferred_d}")
        
        if "P" in state_dict:
            inferred_n = state_dict["P"].shape[0]
            logger.info(f"Inferred teacher dimension: n={inferred_n}")

        num_heads = int(self.teacher_config["number_attention_heads"])
        logger.info(f"Creating teacher model: q={inferred_num_questions}, n={inferred_n}, d={inferred_d}, heads={num_heads}")
        model = SAKT(
            number_questions=inferred_num_questions,
            n=inferred_n,
            d=inferred_d,
            number_attention_heads=num_heads,
            dropout=float(self.teacher_config["dropout"])
        ).to(self.device)
        
        try:
            model.load_state_dict(state_dict)
        except RuntimeError as e:
            logger.error(f"Failed to load teacher state_dict: {e}")
            raise
        
        logger.info(f"Teacher Model Structure:\n{model}")
        return model

    def _get_student_model(self):
        model = Student_SAKT(
            number_questions=int(self.student_config["number_questions"]),
            n=int(self.student_config["n"]),
            d=int(self.student_config["d"]),
            number_attention_heads=int(self.student_config["number_attention_heads"]),
            dropout=float(self.student_config["dropout"])
        ).to(self.device)
        
        logger.info(f"Student Model Structure:\n{model}")
        return model

    def benchmark_inference(self, n_samples: int = 1000, runs: int = 10):
        """Modified version of diti's benchmark_inference adapted for sakt_service."""
        logger.info(f"[Benchmark] Starting sequence: samples={n_samples}, runs={runs}")
        
        # Collect samples from validation_loader
        with torch.no_grad():
            qs, rs, qys = [], [], []
            collected = 0
            loader_iter = iter(self.validation_loader)
            while collected < n_samples:
                try:
                    data = next(loader_iter)
                    # Support different collate_fn return formats
                    if len(data) == 5:
                        q, r, qy, r_shift, masked = data
                    else:
                        q, r, qy = data[:3]
                except StopIteration:
                    break

                remain = n_samples - collected
                take = min(remain, q.size(0))
                qs.append(q[:take].long())
                rs.append(r[:take].long())
                qys.append(qy[:take].long())
                collected += take
            
            if not qs:
                logger.warning("Empty validation loader. Cannot run benchmark.")
                return {}

            q_full = torch.cat(qs, dim=0)
            r_full = torch.cat(rs, dim=0)
            qy_full = torch.cat(qys, dim=0)

        # NVML check
        nvml = None
        nvml_ok = False
        if torch.cuda.is_available():
            try:
                import pynvml as nvml
                nvml.nvmlInit()
                nvml_ok = True
            except Exception:
                nvml = None

        def _nvml_get_proc_used_gb(nvml_handle, pid):
            used = 0
            try:
                for fn_name in ["nvmlDeviceGetComputeRunningProcesses", "nvmlDeviceGetGraphicsRunningProcesses"]:
                    if hasattr(nvml, fn_name):
                        for p in getattr(nvml, fn_name)(nvml_handle):
                            if getattr(p, "pid", None) == pid:
                                used = max(used, getattr(p, "usedGpuMemory", 0))
            except Exception: pass
            return used / (1024**3)

        proc = psutil.Process()
        
        def _run_bench(model, name, dev):
            model.eval().to(dev)
            qd, rd, qyd = q_full.to(dev), r_full.to(dev), qy_full.to(dev)
            
            # Warmup
            with torch.no_grad(): _ = model(qd.long(), rd.long(), qyd.long(), dev)
            if dev.type == "cuda": torch.cuda.synchronize()

            nvml_handle = None
            if dev.type == "cuda" and nvml_ok:
                try: nvml_handle = nvml.nvmlDeviceGetHandleByIndex(dev.index or 0)
                except Exception: pass

            times, cpu_mems = [], []
            gpu_proc_mems = []

            for _ in range(runs):
                start = time.perf_counter()
                with torch.no_grad(): _ = model(qd.long(), rd.long(), qyd.long(), dev)
                if dev.type == "cuda": torch.cuda.synchronize()
                times.append(time.perf_counter() - start)
                cpu_mems.append(proc.memory_info().rss / (1024**3))
                if nvml_handle: gpu_proc_mems.append(_nvml_get_proc_used_gb(nvml_handle, os.getpid()))

            avg_t = sum(times) / runs
            logger.info(f"[{name}][{dev.type}] Avg time: {avg_t:.6f}s, CPU Mem: {max(cpu_mems):.3f}GB")
            if gpu_proc_mems: logger.info(f"[{name}][{dev.type}] GPU Proc Mem: {max(gpu_proc_mems):.3f}GB")
            return avg_t

        results = {}
        results["teacher_cpu"] = _run_bench(self.teacher_model, "Teacher", torch.device("cpu"))
        results["student_cpu"] = _run_bench(self.student_model, "Student", torch.device("cpu"))
        
        if torch.cuda.is_available():
            results["teacher_cuda"] = _run_bench(self.teacher_model, "Teacher", self.device)
            results["student_cuda"] = _run_bench(self.student_model, "Student", self.device)

        if nvml: nvml.nvmlShutdown()
        return results

    def train(self):
        # Run benchmark first as in diti
        try:
            self.benchmark_inference()
        except Exception as e:
            logger.warning(f"Benchmark failed (possibly missing deps): {e}")

        max_val_auc = 0
        kd_criterion = KDLossBinary(alpha=0.5, T=2.0)
        
        for epoch in range(self.epochs):
            self.student_model.train()
            self.teacher_model.eval()
            train_losses = []

            for data in self.train_loader:
                q, r, q_shift, r_shift, masked = [d.to(self.device) for d in data]

                # forward (student)
                student_p, _ = self.student_model(q.long(), r.long(), q_shift.long(), self.device)
                student_logits = torch.log(student_p.clamp(1e-6, 1-1e-6)) - torch.log1p(-student_p.clamp(1e-6, 1-1e-6))

                # forward (teacher)
                with torch.no_grad():
                    teacher_p, _ = self.teacher_model(q.long(), r.long(), q_shift.long(), self.device)
                    teacher_logits = torch.log(teacher_p.clamp(1e-6, 1-1e-6)) - torch.log1p(-teacher_p.clamp(1e-6, 1-1e-6))

                loss, _, _ = kd_criterion(student_logits, r_shift.float(), teacher_logits, masked)
                
                self.optimizer.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.student_model.parameters(), max_norm=1.0)
                self.optimizer.step()
                train_losses.append(loss.item())
            
            val_auc = self.eval_epoch(self.validation_loader)
            avg_loss = sum(train_losses) / len(train_losses) if train_losses else 0
            logger.info(f"Epoch: {epoch}, Train Loss: {avg_loss:.4f}, Validation AUC: {val_auc:.4f}")
            
            if val_auc > max_val_auc:
                max_val_auc = val_auc
                logger.info("Validation AUC improved, saving model.")
                torch.save(self.student_model.state_dict(), os.path.join(self.save_dir, "student_model.pth"))
                
        test_auc = self.eval_epoch(self.test_loader)
        logger.info(f"Test AUC: {test_auc:.4f}")

    def eval_epoch(self, loader):
        self.student_model.eval()
        accuracies = []
        with torch.no_grad():
            for data in loader:
                q, r, q_shift, r_shift, masked = [d.to(self.device) for d in data]
                student_predict, _ = self.student_model(q.long(), r.long(), q_shift.long(), self.device)
                student_outputs = torch.masked_select(student_predict, masked)
                true_score = torch.masked_select(r_shift, masked).float()
                if len(torch.unique(true_score)) == 2:
                    accuracy = self.auroc(student_outputs, true_score)
                    accuracies.append(accuracy.item())
        return sum(accuracies) / len(accuracies) if accuracies else 0

if __name__ == '__main__':
    pass


if __name__ == '__main__':
    # This is an example of how to run the distillation
    # Create a config file 'config/distillation_config.ini' with your settings
    # from .data_loader import Test as TestDataset

    # kd = Knowledge_Distillation(config_path='config/distillation_config.ini', dataset_class=TestDataset)
    # kd.train()
    pass