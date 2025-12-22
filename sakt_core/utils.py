import numpy as np
import torch
from torch.nn.utils.rnn import pad_sequence
from torch.optim import SGD, Adam
import atexit
import datetime
import logging
import os
import glob
import torch.nn.functional as F
import torch.nn as nn
from torch.optim.lr_scheduler import ReduceLROnPlateau
from torch.utils.data import DataLoader, random_split

from sakt_core.models import SAKT, Student_SAKT



if torch.cuda.is_available():
    from torch.cuda import FloatTensor
    torch.torch.set_default_dtype(torch.float32)
else:
    from torch import FloatTensor

# =================================================================================================
# From SAKT_TRAIN/common/utils.py and sakt_knowledge_distillation/common.py
# =================================================================================================




# =================================================================================================
# From SAKT_TRAIN/common/utils.py
# =================================================================================================

def collate_fn_train(
        batch,
        padding_value=-1
):
    """The collate function for torch.utils.data.DataLoader

    Args:
        batch: data batch.
        padding_value: Value of padding.

    Returns:
        Dataloader elements for model training.

    Note:
        Return detail.

        - question_sequences: the question(KC) sequences.
            - question_sequences_shape: [batch_size, maximum_sequence_length_in_the_batch].

        - response_sequences: the response sequences.
            - response_sequences_shape: [batch_size, maximum_sequence_length_in_the_batch].

        - question_shift_sequences: the question(KC) sequences which were shifted one step to the right.
            - question_shift_sequences_shape: [batch_size, maximum_sequence_length_in_the_batch].

        - response_shift_sequences: the response sequences which were shifted one step to the right.
            - response_shift_sequences_shape: [batch_size, maximum_sequence_length_in_the_batch].

        - mask_sequences: the mask sequences indicating where the padded entry.
            - mask_sequences_shape: [batch_size, maximum_sequence_length_in_the_batch].
    """
    question_sequences = []
    response_sequences = []
    question_shift_sequences = []
    response_shift_sequences = []

    for q_seq, r_seq in batch:
        q_seq = list(q_seq)
        r_seq = list(r_seq)
        question_sequences.append(torch.tensor(q_seq[:-1], dtype=torch.float32, device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')))
        response_sequences.append(torch.tensor(r_seq[:-1], dtype=torch.float32, device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')))
        question_shift_sequences.append(torch.tensor(q_seq[1:], dtype=torch.float32, device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')))
        response_shift_sequences.append(torch.tensor(r_seq[1:], dtype=torch.float32, device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')))

    question_sequences = pad_sequence(
        question_sequences, batch_first=True, padding_value=padding_value
    )

    response_sequences = pad_sequence(
        response_sequences, batch_first=True, padding_value=padding_value
    )
    question_shift_sequences = pad_sequence(
        question_shift_sequences, batch_first=True, padding_value=padding_value
    )
    response_shift_sequences = pad_sequence(
        response_shift_sequences, batch_first=True, padding_value=padding_value
    )

    mask_sequences = (question_sequences != padding_value) * (question_shift_sequences != padding_value)

    question_sequences, response_sequences, question_shift_sequences, response_shift_sequences = \
        question_sequences * mask_sequences, response_sequences * mask_sequences, question_shift_sequences * mask_sequences, \
        response_shift_sequences * mask_sequences

    return question_sequences, response_sequences, question_shift_sequences, response_shift_sequences, mask_sequences


def collate_fn_cpu(
        batch,
        padding_value=-1
):
    """The collate function for torch.utils.data.DataLoader

    Args:
        batch: data batch.
        padding_value: Value of padding.

    Returns:
        Dataloader elements for model training.

    Note:
        Return detail.

        - question_sequences: the question(KC) sequences.
            - question_sequences_shape: [batch_size, maximum_sequence_length_in_the_batch].

        - response_sequences: the response sequences.
            - response_sequences_shape: [batch_size, maximum_sequence_length_in_the_batch].

        - question_shift_sequences: the question(KC) sequences which were shifted one step to the right.
            - question_shift_sequences_shape: [batch_size, maximum_sequence_length_in_the_batch].

        - response_shift_sequences: the response sequences which were shifted one step to the right.
            - response_shift_sequences_shape: [batch_size, maximum_sequence_length_in_the_batch].

        - mask_sequences: the mask sequences indicating where the padded entry.
            - mask_sequences_shape: [batch_size, maximum_sequence_length_in_the_batch].
    """
    question_sequences = []
    response_sequences = []
    question_shift_sequences = []
    response_shift_sequences = []

    for q_seq, r_seq in batch:
        question_sequences.append(FloatTensor(q_seq[:-1]))
        response_sequences.append(FloatTensor(r_seq[:-1]))
        question_shift_sequences.append(FloatTensor(q_seq[1:]))
        response_shift_sequences.append(FloatTensor(r_seq[1:]))

    question_sequences = pad_sequence(
        question_sequences, batch_first=True, padding_value=padding_value
    )

    response_sequences = pad_sequence(
        response_sequences, batch_first=True, padding_value=padding_value
    )
    question_shift_sequences = pad_sequence(
        question_shift_sequences, batch_first=True, padding_value=padding_value
    )
    response_shift_sequences = pad_sequence(
        response_shift_sequences, batch_first=True, padding_value=padding_value
    )

    mask_sequences = (question_sequences != padding_value) * (question_shift_sequences != padding_value)

    question_sequences, response_sequences, question_shift_sequences, response_shift_sequences = \
        question_sequences * mask_sequences, response_sequences * mask_sequences, question_shift_sequences * mask_sequences, \
        response_shift_sequences * mask_sequences

    return question_sequences, response_sequences, question_shift_sequences, response_shift_sequences, mask_sequences


def set_optimizer(
        optimizer: str,
        model_parameters=torch.nn.Parameter,
        learning_rate=float
):
    """A function that creates an optimizer.

    Args:
        optimizer: Optimization function you want to set.
        model_parameters: Parameters of the model.
        learning_rate: learning rate.

    Returns:
        Optimization function.

    Note:
        Return detail.

        - Optimization_function : Optimization function.

    Examples:
        >>> set_optimizer(optimizer="adam",
        >>>               model_parameters=model_parameters,
        >>>               learning_rate=float)
        torch.optim.adam.Adam
    """
    if optimizer == "sgd":
        optimization_function = SGD(model_parameters, float(learning_rate), momentum=0.9)
        return optimization_function
    elif optimizer == "adam":
        optimization_function = Adam(model_parameters, float(learning_rate))
        return optimization_function


def set_logging(model_name: str,
                dataset_name: str):
    """set lgging.

    Args:
        model_name: The model name.
        dataset_name: The dataset name.

    Returns:
        logging and date time.
    """
    if not os.path.isdir("./logs"):
        os.mkdir('logs')

    date_info = datetime.datetime.now()
    log_file_name = f"./logs/{model_name}_{dataset_name}_log_{date_info.strftime('%y%m%d_%H_%M_%S')}.log"

    # Get the root logger
    root_logger = logging.getLogger()
    root_logger.setLevel(logging.DEBUG)

    # Remove existing handlers to prevent duplicates
    for handler in root_logger.handlers[:]: # Iterate over a copy to modify in place
        root_logger.removeHandler(handler)

    # File Handler
    file_handler = logging.FileHandler(log_file_name)
    file_handler.setLevel(logging.DEBUG) # Log all messages to file
    formatter = logging.Formatter("%(asctime)s %(levelname)s %(filename)s :%(message)s")
    file_handler.setFormatter(formatter)
    root_logger.addHandler(file_handler)

    # Console Handler
    console_handler = logging.StreamHandler()
    console_handler.setLevel(logging.DEBUG) # Console shows DEBUG and above
    console_handler.setFormatter(formatter)
    root_logger.addHandler(console_handler)

    import atexit
    atexit.register(logging.shutdown)

    return root_logger, date_info # Return the root logger

# =================================================================================================
# From SAKT_TRAIN/common/file_setting.py
# =================================================================================================

def make_check_points(model_name=str, dataset_name=str, date_info=str):

    logging.debug("model_name :" + str(model_name))
    logging.debug("dataset_name :" + str(dataset_name))
    logging.debug("datetime :" + date_info.strftime("%y%m%d_%H_%M_%S"))

    # check_points 폴더 존재 여부
    if not os.path.isdir("check_points"):
        os.mkdir("check_points")
    # check_points/model 폴더 존재 여부
    check_points_model_path = str(os.path.join("check_points", str(model_name)))
    if not os.path.isdir(check_points_model_path):
        os.mkdir(check_points_model_path)
    # check_points/model/dataset 폴더 존재 여부
    check_points_model_data_path = os.path.join(check_points_model_path, str(dataset_name))
    logging.debug(check_points_model_data_path)
    if not os.path.isdir(check_points_model_data_path):
        os.mkdir(check_points_model_data_path)
    # # check_points/model/dataset/datetime 폴더 존재 여부
    # check_points_model_data_datetime_path = os.path.join(check_points_model_data_path,
    #                                                      date_info.strftime("%y%m%d_%H_%M_%S"))
    # if not os.path.isdir(check_points_model_data_datetime_path):
    #     os.mkdir(check_points_model_data_datetime_path)
    return check_points_model_data_path


def find_datasets_path(file_name=str):

    join_dataset_name = "**/"+ str(file_name) + "*"
    # 인자로 받은 패턴과 이름이 일치하는 모든 파일과 디렉토리의 리스트를 반환
    # recursive=True로 설정하고 "**"를 사용하면 모든 하위 디렉토리까지 탐색한다.
    if len(glob.glob(join_dataset_name, recursive=True)) > 1:
        dataset_path = glob.glob(join_dataset_name, recursive=True)[1]
    if len(glob.glob(join_dataset_name, recursive=True)) == 1:
        dataset_path = glob.glob(join_dataset_name, recursive=True)[0]
    last_index = dataset_path.rfind("/")    
    dataset_directory = dataset_path[:last_index+1]
    return dataset_directory, dataset_path


# =================================================================================================
# From sakt_knowledge_distillation/common.py
# =================================================================================================

def get_dataloaders(dataset_class, train_ratio: float, batch_size: int, device: torch.device = torch.device('cpu')):
    # load dataset
    dataset = dataset_class()

    # data split
    # 총 데이터 수   
    dataset_size = len(dataset.questions.index)

    # Ensure sizes are at least 1 if dataset is large enough
    train_size = max(1, int(dataset_size * train_ratio))
    validation_size = max(1, int(dataset_size * (1 - train_ratio) / 2))
    test_size = max(1, dataset_size - train_size - validation_size)
    
    # Adjust to match dataset_size exactly
    if train_size + validation_size + test_size != dataset_size:
        # Simplest adjustment: put everything remaining into train_size, 
        # but ensure other sizes are at least 1 if possible.
        if dataset_size >= 3:
             # Already guaranteed at least 1 each by max(1, ...)
             train_size = dataset_size - validation_size - test_size
        else:
             # Very small dataset: can't have 3 non-empty splits.
             # This might still fail random_split if we don't handle it, 
             # but at least we try to make them sum up.
             train_size = dataset_size
             validation_size = 0
             test_size = 0
             
    # Filter out zero sizes for random_split
    lengths = [l for l in [train_size, validation_size, test_size] if l > 0]
    splits = random_split(dataset, lengths) if lengths else []
    
    # Pad with empty Subsets if needed to return exactly 3 loaders
    from torch.utils.data import Subset
    ret_datasets = []
    idx = 0
    for l in [train_size, validation_size, test_size]:
        if l > 0:
            ret_datasets.append(splits[idx])
            idx += 1
        else:
            ret_datasets.append(Subset(dataset, []))
    
    train_dataset, validation_dataset, test_dataset = ret_datasets

    # 훈련 데이터 로더
    train_loader = DataLoader(        
        dataset=train_dataset,
        num_workers=0, # Changed to 0 for better compatibility in test environments
        shuffle=True,
        collate_fn=lambda x: collate_fn_distillation(x, device=device), # Use distillation collate_fn
        batch_size=max(1, batch_size), # Ensure positive batch size
        drop_last=False # Keep all samples
    ) 
 
    # 검증 데이터 로더는
    validation_loader = DataLoader(
        dataset=validation_dataset,
        num_workers=0, # Changed to 0
        shuffle=False,
        collate_fn=lambda x: collate_fn_distillation(x, device=device), # Use distillation collate_fn
        batch_size=max(1, len(validation_dataset)), # Ensure positive batch size
        drop_last=False # Keep all samples
    )
   
    test_loader = DataLoader(
        dataset=test_dataset,
        num_workers=0, # Changed to 0
        shuffle=False,
        collate_fn=lambda x: collate_fn_distillation(x, device=device), # Use distillation collate_fn
        batch_size=max(1, len(test_dataset)), # Ensure positive batch size
        drop_last=False # Keep all samples
    )

    return train_loader, validation_loader, test_loader


def get_teacher_model():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model_config = np.load("./artifacts/model_config.npy", allow_pickle=True).item()
      
    # set model
    teacher_model =  SAKT(
        number_questions=int(model_config["number_questions"]),
        n=int(model_config["n"]),
        d=int(model_config["d"]),
        number_attention_heads=int(model_config["number_attention_heads"]),
        dropout=float(model_config["dropout"])
    ).to(device)

    ckeckpoint = torch.load("./data/model.pth", weights_only=True)
    teacher_model.load_state_dict(ckeckpoint)    
    
    return teacher_model


def get_student_model():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model_config = np.load("./artifacts/model_config.npy", allow_pickle=True).item()

    # set model
    test = int(model_config["number_questions"])
    student_model =  Student_SAKT(
        number_questions=test,
        n=int(model_config["n"]),
        d=int(model_config["d"]),
        number_attention_heads=int(model_config["number_attention_heads"]),
        dropout=float(model_config["dropout"])
    ).to(device)
    
    return student_model


def get_Adam_optimizer(model):
    return Adam(model.parameters(), float(0.001))


def get_lr_scheduler(optimizer):
    return ReduceLROnPlateau(optimizer, mode='min', factor=0.1, patience=10)


def knowledge_distillation_loss(logits, labels, teacher_logits):
        alpha = 0.1
        T = 10
        true_score = torch.squeeze(labels)
        true_score = torch.tensor(true_score, dtype=torch.float32)
        student_loss = nn.functional.binary_cross_entropy(input=logits, target=true_score)
        distillation_loss = nn.KLDivLoss(reduction='batchmean')(F.log_softmax(logits/T, dim=0), F.softmax(teacher_logits/T, dim=0)) * (T * T)
        total_loss =  alpha*student_loss + (1-alpha)*distillation_loss

        return total_loss
    
    
def collate_fn_distillation(
    batch,
    padding_value=-1,
    device: torch.device = torch.device('cpu')
):
    """The collate function for torch.utils.data.DataLoader

    Args:
        batch: data batch.
        padding_value: Value of padding.

    Returns:
        Dataloader elements for model training.

    Note:
        Return detail.

        - question_sequences: the question(KC) sequences.
            - question_sequences_shape: [batch_size, maximum_sequence_length_in_the_batch].

        - response_sequences: the response sequences.
            - response_sequences_shape: [batch_size, maximum_sequence_length_in_the_batch].

        - question_shift_sequences: the question(KC) sequences which were shifted one step to the right.
            - question_shift_sequences_shape: [batch_size, maximum_sequence_length_in_the_batch].

        - response_shift_sequences: the response sequences which were shifted one step to the right.
            - response_shift_sequences_shape: [batch_size, maximum_sequence_length_in_the_batch].

        - mask_sequences: the mask sequences indicating where the padded entry.
            - mask_sequences_shape: [batch_size, maximum_sequence_length_in_the_batch].
    """
    question_sequences = []
    response_sequences = []
    question_shift_sequences = []
    response_shift_sequences = []

    for q_seq, r_seq in batch:        
        question_sequences.append(q_seq[:-1].clone().detach().to(device))
        response_sequences.append(r_seq[:-1].clone().detach().to(device))
        question_shift_sequences.append(q_seq[1:].clone().detach().to(device))
        response_shift_sequences.append(r_seq[1:].clone().detach().to(device))

    question_sequences = pad_sequence(
        question_sequences, batch_first=True, padding_value=padding_value
    )
    response_sequences = pad_sequence(
        response_sequences, batch_first=True, padding_value=padding_value
    )
    question_shift_sequences = pad_sequence(
        question_shift_sequences, batch_first=True, padding_value=padding_value
    )
    response_shift_sequences = pad_sequence(
        response_shift_sequences, batch_first=True, padding_value=padding_value
    )

    mask_sequences = (question_sequences != padding_value) * (question_shift_sequences != padding_value)

    question_sequences, response_sequences, question_shift_sequences, response_shift_sequences = \
        question_sequences * mask_sequences, response_sequences * mask_sequences, question_shift_sequences * mask_sequences, \
        response_shift_sequences * mask_sequences

    return question_sequences, response_sequences, question_shift_sequences, response_shift_sequences, mask_sequences
