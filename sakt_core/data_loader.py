import os
import torch
import pandas as pd
import numpy as np
from torch.utils.data import Dataset
import logging
import polars as pl

artifacts_path = "./artifacts"
os.makedirs(artifacts_path, exist_ok=True)

# =================================================================================================
# From SAKT_TRAIN/dataloader/dataloader_aihub.py
# This dataloader is for the AIHUB dataset and performs significant preprocessing.
# =================================================================================================

# 패키지 초기화 함수 불러오기
# This will need to be adjusted to the new package structure
# from common.utils import match_sequence_length 
# For now, I will comment it out and assume the function is available in sakt_core.utils
from sakt_core.data_utils import match_sequence_length

final_dict = {
    'user': [],
    'question_sequences': [],
    'response_sequences': []
}


class AIHUB(Dataset):

    def __init__(self, sequence_length) -> None:
        super().__init__()        
        self.dataset_path = None
        self.proc_user_list = None
        self.number_question = None
        self.question_sequences, \
        self.response_sequences, \
        self.question_list, \
        self.user_list, \
        self.question_to_index, \
        self.user_to_index = self.preprocess()

        self.number_user = self.user_list.shape[0]

        if sequence_length:
            self.proc_user_list, \
            self.question_sequences, \
            self.response_sequences = match_sequence_length(user_list=self.user_list, \
                                                            question_sequences=self.question_sequences, \
                                                            response_sequences=self.response_sequences, \
                                                            sequence_length=sequence_length)

        self.length = len(self.question_sequences)

        """
        전처리한 모든 데이터 저장.
        """
        for user, question, response in zip(self.proc_user_list, self.question_sequences, self.response_sequences):
            final_dict["user"].append(user)
            final_dict["question_sequences"].append(question)
            final_dict["response_sequences"].append(response)

    def __getitem__(self, index):
        return self.question_sequences[index], self.response_sequences[index]

    def __len__(self):
        return self.length

    def preprocess(self):
        logging.debug(
            "\n" + "\n" + " ###################### " + \
            "\n" + " #### get raw data #### " + \
            "\n" + " ###################### " + "\n"
        )

        aihub_df = pl.read_csv(os.path.join(".", "dataset", "ai_hub_sample.csv"))

        logging.debug("target grade record count : {}".format(str(len(aihub_df))))

        # check record data question id
        record_question_id = aihub_df.select(pl.col("assessmentItemID").unique())
        logging.debug("record_question_id_count : {}".format(str(len(record_question_id))))

        self.number_question = len(record_question_id)

        user_list = aihub_df.select(pl.col("learnerID").unique()).to_pandas()["learnerID"]
        question_list = aihub_df.select(pl.col("assessmentItemID").unique()).to_pandas()["assessmentItemID"]

        logging.debug("user_list : {}".format(str(len(user_list))))
        logging.debug("question_list : {}".format(str(len(question_list))))
        user_to_index = {user: index for index, user in enumerate(user_list)}
        question_to_index = {question: index for index, question in enumerate(question_list)}

        question_sequences = []
        response_sequences = []
        user_sequences = []

        for user in user_list:
            df_u = aihub_df.filter(pl.col("learnerID") == user)
            response_sequence = df_u.select(pl.col("answerCode")).to_pandas()["answerCode"]
            question_sequence = np.array([question_to_index[question] for question in df_u["assessmentItemID"]])
            user_sequences.append(df_u.select(pl.col("learnerID")).to_pandas()["learnerID"])
            question_sequences.append(question_sequence)
            response_sequences.append(response_sequence)

        # save file
        np.save(os.path.join(artifacts_path, 'question_sequences.npy'), np.array(question_sequences, dtype=object))
        np.save(os.path.join(artifacts_path, 'response_sequences.npy'), np.array(response_sequences, dtype=object))
        np.save(os.path.join(artifacts_path, 'question_list.npy'), np.array(question_list, dtype=object))
        np.save(os.path.join(artifacts_path, 'user_list.npy'), np.array(user_list, dtype=object))
        np.save(os.path.join(artifacts_path, 'question_to_index.npy'), np.array(question_to_index, dtype=object))
        np.save(os.path.join(artifacts_path, 'user_to_index.npy'), np.array(user_to_index, dtype=object))

        return question_sequences, response_sequences, question_list, user_list, question_to_index, user_to_index


# =================================================================================================
# From sakt_knowledge_distillation/data_loader/dataloader.py
# This is a simpler dataloader for preprocessed test data.
# =================================================================================================

class Test(Dataset):

    def __init__(self) -> None:
        super().__init__()  
        
        logging.debug(
            "\n" + "\n" + " ###################### " + \
            "\n" + " #### get raw data #### " + \
            "\n" + " ###################### " + "\n"
        )
        
        df = pd.read_csv("./dataset/test_data.csv", on_bad_lines="skip", dtype={"inputs": str, "labels": str})

        logging.debug(
            "\n" + "\n" + " ######################## " + \
            "\n" + " #### run preprocess #### " + \
            "\n" + " ######################## " + "\n"
        )

        df["inputs"] = df["inputs"].str.replace('[', '', regex=False)
        df["inputs"] = df["inputs"].str.replace(']', '', regex=False)
       
        df["labels"] = df["labels"].str.replace('[', '', regex=False)
        df["labels"] = df["labels"].str.replace(']', '', regex=False)
        
        self.questions = df["inputs"].str.split(',', expand=True)
        self.responses = df["labels"].str.split(',', expand=True)
        
        self.questions.index = range(0, len(self.questions))
        self.responses.index = range(0, len(self.responses))

        self.length = len(self.questions)
        
    def __getitem__(self, index):
        question = np.array(self.questions.loc[index]).astype(np.float32)
        response = np.array(self.responses.loc[index]).astype(np.float32)
        
        return torch.tensor(question, dtype=torch.float32), torch.tensor(response, dtype=torch.float32)

    def __len__(self):
        return self.length
