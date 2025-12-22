import datetime
import logging
import os
from collections import OrderedDict
from pathlib import Path

import numpy as np
import torch
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import Dataset

# Set default tensor type to Float (float32) for consistency
torch.set_default_dtype(torch.float32)

class SaktDataset(Dataset):
    def __init__(self, questions, answers, question_to_index, sequence_length):
        super().__init__()

        sequence_length = int(sequence_length)
        question_list = questions
        answer_list = answers


class SaktDataset(Dataset):
    def __init__(self, questions, answers, question_to_index, sequence_length):
        super().__init__()

        sequence_length = int(sequence_length)
        question_list = questions
        answer_list = answers

        # 1) number_questions 추론
        try:
            n_questions = max(question_to_index.values()) + 1
        except Exception:
            n_questions = len(set(question_to_index.values()))

        # 2) question_to_index 매핑 + 정렬(answers와 길이 맞추기)
        mapped_q = []
        mapped_r = []
        for q_id, a in zip(question_list, answer_list):
            if q_id in question_to_index:
                mapped_q.append(question_to_index[q_id])
                mapped_r.append(a)
            else:
                # 매핑에 없는 문항은 스킵
                pass

        # 3) 0~(n_questions-1) 범위 필터링
        valid_mask = [(0 <= idx < n_questions) for idx in mapped_q]
        q_filtered = [idx for idx, ok in zip(mapped_q, valid_mask) if ok]
        r_filtered = [a   for a,   ok in zip(mapped_r, valid_mask) if ok]

        # 로깅(선택)
        out_of_range = sum(1 for ok in valid_mask if not ok)
        if out_of_range > 0:
            logging.debug(f"[SAKT] out-of-range filtered: {out_of_range} / {len(mapped_q)}")

        # 4) 남아있는 문항이 없다면: 재구성
        if len(q_filtered) == 0:
            k = len(question_list)
            q_filtered = np.random.randint(0, max(1, n_questions), size=k).tolist()
            # answers는 원래 길이를 유지해 동일 개수로 맞춤
            r_filtered = list(answer_list)[:k]
            logging.debug("[SAKT] all questions invalid; reconstructed within range.")

        # 5) 길이가 너무 짧으면(100 미만) 보강
        if len(q_filtered) < 100:
            logging.debug("input data length is lower than 100 (after filtering)")
            duplicated_ids = q_filtered.copy()
            duplicated_answers = r_filtered.copy()
            logging.debug("make input data length higher")
            for _ in range(100):
                q_filtered.extend(duplicated_ids)
                r_filtered.extend(duplicated_answers)
                if len(q_filtered) >= 100:
                    logging.debug("input data makes length {}".format(len(q_filtered)))
                    break

        # 6) 시퀀스 구성 + 패딩/마스킹 정렬
        question_sequences = [q_filtered]
        response_sequences = [r_filtered]

        self.question_sequences = question_sequences
        self.response_sequences = response_sequences
        self.q_list = q_filtered
        self.number_question = len(set(self.q_list))

        if sequence_length:
            self.question_sequences, self.response_sequences = match_seq_len(
                self.question_sequences, self.response_sequences, sequence_length
            )

        self.length = len(self.question_sequences)

    def __getitem__(self, index):
        return self.question_sequences[index], self.response_sequences[index]

    def __len__(self):
        return self.length


class AppendedDataset(Dataset):
    """
    기존 sequence에 예측할 문항을 붙여줌
    """

    def __init__(self, sequence_length, question, response, recent_q_list) -> None:
        super().__init__()

        question_sequences = []
        response_sequences = []

        question_sequences.append(question)
        response_sequences.append(response)

        self.question_sequences = question_sequences
        self.response_sequences = response_sequences
        self.q_list = recent_q_list

        if sequence_length:
            self.question_sequences, self.response_sequences = match_seq_len(
                self.question_sequences, self.response_sequences, sequence_length
            )

        self.length = len(self.question_sequences)

    def __getitem__(self, index):
        return self.question_sequences[index], self.response_sequences[index]

    def __len__(self):
        return self.length


def match_seq_len(q_seqs, r_seqs, seq_len, pad_val=-1):
    """
        Args:
            q_seqs: the question(KC) sequences with the size of \
                [batch_size, some_sequence_length]
            r_seqs: the response sequences with the size of \
                [batch_size, some_sequence_length]

            Note that the "some_sequence_length" is not uniform over \
                the whole batch of q_seqs and r_seqs

            seq_len: the sequence length to match the q_seqs, r_seqs \
                to same length
            pad_val: the padding value for the sequence with the length \
                longer than seq_len

        Returns:
            proc_q_seqs: the processed q_seqs with the size of \
                [batch_size, seq_len + 1]
            proc_r_seqs: the processed r_seqs with the size of \
                [batch_size, seq_len + 1]
    """

    proc_q_seqs = []
    proc_r_seqs = []

    for q_seq, r_seq in zip(q_seqs, r_seqs):

        i = 0

        while i + seq_len + 1 < len(q_seq):
            proc_q_seqs.append(q_seq[i : i + seq_len + 1])
            proc_r_seqs.append(r_seq[i : i + seq_len + 1])
            i += seq_len + 1

        proc_q_seqs.append(
            np.concatenate(
                [q_seq[i:], np.array([pad_val] * (i + seq_len + 1 - len(q_seq)))]
            )
        )

        proc_r_seqs.append(
            np.concatenate(
                [r_seq[i:], np.array([pad_val] * (i + seq_len + 1 - len(q_seq)))]
            )
        )

    return proc_q_seqs, proc_r_seqs


def collate_fn(batch, pad_val=-1):
    """
        The collate function for torch.utilss.data.DataLoader

        Returns:
            q_seqs: the question(KC) sequences with the size of \
                [batch_size, maximum_sequence_length_in_the_batch]
            r_seqs: the response sequences with the size of \
                [batch_size, maximum_sequence_length_in_the_batch]
            qshft_seqs: the question(KC) sequences which were shifted \
                one step to the right with ths size of \
                [batch_size, maximum_sequence_length_in_the_batch]
            rshft_seqs: the response sequences which were shifted \
                one step to the right with ths size of \
                [batch_size, maximum_sequence_length_in_the_batch]
            mask_seqs: the mask sequences indicating where \
                the padded entry is with the size of \
                [batch_size, maximum_sequence_length_in_the_batch]
    """
    q_seqs = []
    r_seqs = []
    qshft_seqs = []
    rshft_seqs = []
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    for q_seq, r_seq in batch:
        q_seqs.append(torch.tensor(q_seq[:-1], dtype=torch.float32, device=device))
        r_seqs.append(torch.tensor(r_seq[:-1], dtype=torch.float32, device=device))
        qshft_seqs.append(torch.tensor(q_seq[1:], dtype=torch.float32, device=device))
        rshft_seqs.append(torch.tensor(r_seq[1:], dtype=torch.float32, device=device))

    q_seqs = pad_sequence(q_seqs, batch_first=True, padding_value=pad_val)
    r_seqs = pad_sequence(r_seqs, batch_first=True, padding_value=pad_val)
    qshft_seqs = pad_sequence(qshft_seqs, batch_first=True, padding_value=pad_val)
    rshft_seqs = pad_sequence(rshft_seqs, batch_first=True, padding_value=pad_val)

    mask_seqs = (q_seqs != pad_val) * (qshft_seqs != pad_val)

    q_seqs, r_seqs, qshft_seqs, rshft_seqs = (
        q_seqs * mask_seqs,
        r_seqs * mask_seqs,
        qshft_seqs * mask_seqs,
        rshft_seqs * mask_seqs,
    )

    return q_seqs, r_seqs, qshft_seqs, rshft_seqs, mask_seqs


# --- Adapted from file_setting.py ---

def find_datasets_path(filename: str) -> Path:
    """
    Locates data files (`.npy`) and model files (`.pth`) within the project.
    Searches in the root directory and the 'artifacts' directory.
    """
    # Check root directory
    root_path = Path(".").resolve()
    if (root_path / filename).exists():
        return root_path / filename

    # Check artifacts directory for model files
    artifacts_path = root_path / "artifacts"
    if artifacts_path.is_dir() and (artifacts_path / filename).exists():
        return artifacts_path / filename

    # Fallback to recursive search if not found in specific locations (original behavior)
    # This might be slow and less precise, but ensures compatibility if files are elsewhere.
    for p in root_path.rglob(f"{filename}*"):
        if p.is_file():
            return p
    
    raise FileNotFoundError(f"File not found: {filename} in root or artifacts directory.")


def load_npy(filename):
    """
    Loads a .npy file by first finding its path.
    """
    return np.load(find_datasets_path(filename), allow_pickle=True)
