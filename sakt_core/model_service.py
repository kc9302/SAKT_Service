from collections import OrderedDict
import os
import configparser
import logging

from torch.utils.data import DataLoader
import torch
from torch.nn.functional import binary_cross_entropy
from torch.optim import Adam

from sakt_core.models import SAKT
from sakt_core.api_utils import collate_fn, SaktDataset, AppendedDataset, load_npy, find_datasets_path


class ModelRunner:
    def __init__(self, model_name):
        self.model_config, self.train_config, self.question_to_index = (
            self._load_config()
        )
        self.device = "cuda:0" if torch.cuda.is_available() else "cpu"
        self.model = None # Deferred loading

    def _load_config(self):
        logging.debug("#######################")
        logging.debug("### get config data ###")
        logging.debug("#######################")

        # Load train_config.ini using configparser
        train_config_parser = configparser.ConfigParser()
        train_config_path = os.path.join("config", "train_config.ini")
        train_config_parser.read(train_config_path)

        return (
            load_npy("model_config").item(), # This should be model_config.npy
            dict(train_config_parser["train_config"]), # Read 'train_config' section as dict
            load_npy("question_to_index").item(), # This should be question_to_index.npy
        )

    def _load_model(self):
        logging.debug("##################")
        logging.debug("### init model ###")
        logging.debug("##################")

        model = SAKT(
            number_questions=int(self.model_config["number_questions"]),
            n=int(self.model_config["n"]),
            d=int(self.model_config["d"]),
            number_attention_heads=int(self.model_config["number_attention_heads"]),
            dropout=float(self.model_config["dropout"]),
        ).to(self.device)

        # The original code used "model.pth". Let's verify which one to use
        # The project root has sakt_model.pth and teacher_model.pth
        # The artifacts folder has sakt_model.pth and teacher_model.pth
        # I will assume "sakt_model.pth" for now as it aligns with SAKT model name.
        ckeckpoint = torch.load(
            find_datasets_path("sakt_model.pth"), map_location=self.device, weights_only=True
        )
        
        # Strip 'model.' prefix if present (from old SAKTModel wrapper)
        new_state_dict = OrderedDict()
        for k, v in ckeckpoint.items():
            if k.startswith('model.'):
                new_state_dict[k[6:]] = v
            else:
                new_state_dict[k] = v
        
        model.load_state_dict(new_state_dict)

        return model

    def _ensure_model_loaded(self):
        """Ensures the model is loaded before prediction."""
        if self.model is None:
            logging.info("Model not loaded. Attempting to load model weights...")
            try:
                self.model = self._load_model()
                logging.info("Model weights loaded successfully.")
            except Exception as e:
                logging.error(f"Failed to load model weights: {e}")
                self.model = None

    def run(self, questions, answers):
        self._ensure_model_loaded()
        if self.model is None:
            raise RuntimeError("Model is not ready. Please train the model first.")

        logging.debug("questions {}".format(questions))
        logging.debug("answers {}".format(answers))

        # questions에 모델 훈련 당시에 없는 문항 번호가 들어올 경우 제외시키는 로직 추가
        q_list = []
        a_list = []
        # predictions 제거: 전체 문항(question_to_index)에 대해 예측 점수를 뽑음
        p_list = list(self.question_to_index.keys())

        # 1) questions, answers 처리
        if len(questions) == len(answers):
            for idx, question in enumerate(questions):
                if self.question_to_index.get(question) is not None:
                    q_list.append(question)
                    a_list.append(answers[idx])

        if not q_list:
            invalid_qs = [q for q in questions if self.question_to_index.get(q) is None]
            logging.warning(f"None of the provided questions were found in the model's vocabulary: {questions}")
            raise ValueError(f"No valid questions found in request. Invalid questions: {invalid_qs[:10]}... Known questions: {list(self.question_to_index.keys())[:10]}...")

        self.dataset = self._get_dataset(q_list, a_list)
        return self.execute_predict_score(p_list, q_list, self.dataset)

    def _get_dataset(self, questions, answers):
        return SaktDataset(
            questions,
            answers,
            question_to_index=self.question_to_index,
            sequence_length=int(self.train_config["sequence_length"]),
        )

    def execute_predict_score(self, predict_list, questions, dataset):
        # 예측 문항 리스트의 순서를 바꿔준다. pop() 활용을 위함.
        # predict_list.reverse()

        # 문항 인덱스 변환을 위한 임시 리스트
        predict_q_list = []

        # 문항 인덱스 정로를 담은 딕셔너리
        indexing_to_question_dict = {}

        # question to index.
        for question in predict_list:
            predict_q_list.append(self.question_to_index[question])
            indexing_to_question_dict[self.question_to_index[question]] = question

        predict_list = predict_q_list
        logging.debug("question_to_indexing predict_list {}".format(predict_list))
        logging.debug("indexing_to_question_dict {}".format(indexing_to_question_dict))

        # 새로 넣을 데이터 생성
        recent_q = dataset.question_sequences[0]
        recent_r = dataset.response_sequences[0]

        if -1 in recent_q:
            recent_q = recent_q.tolist()[:recent_q.tolist().index(-1)]
            recent_r = recent_r.tolist()[:recent_r.tolist().index(-1)]
        else:
            # train_loader
            new_train_loader = DataLoader(
                dataset,
                batch_size=1,
                shuffle=True,
                collate_fn=collate_fn,
                generator=torch.Generator(device=self.device),
            )

            # 예측 점수
            optimizer = Adam(self.model.parameters(), 0.001)
            for i in range(5):
                self.model.train()
                for data in new_train_loader:
                    question, response, question_shift, response_shift, masked = data
                    predict, _ = self.model(
                        question.long(), response.long(), question_shift.long()
                    )
                    predict = torch.masked_select(predict, masked)
                    true_score = torch.masked_select(response_shift, masked)
                    optimizer.zero_grad()
                    loss = binary_cross_entropy(predict, true_score)
                    loss.backward()
                    optimizer.step()

        # 예측 결과를 담는 딕셔너리
        result_dict = {}

        for predict_q in predict_list:
            if result_dict:  # 두번째 이터레이션부터
                # 최근 이력에 예측 문항을 붙임.
                r = recent_r[1:]
                predicted_r = result_dict[prev_predict_q]

                # 조건 설정 가능/ 모델에 입력되는 r_seq 를 위함.
                r.append(int(predicted_r > 0.7))

                # 데이터 갱신
                recent_r = r

            # 최근 이력에 예측 문항을 붙임.
            q = recent_q[1:]
            # 예측 문항 한개
            # predict_q = predict_list.pop()
            q.append(predict_q)

            # 문항 이어붙이기
            new_data = AppendedDataset(
                sequence_length=int(self.train_config["sequence_length"]),
                question=q,
                response=recent_r,
                recent_q_list=questions,
            )

            # 데이터 갱신
            recent_q = q

            # data_loader
            data_loader = DataLoader(
                new_data,
                batch_size=1 if result_dict else 8,  # 최초 이터레이션의 경우만 8
                shuffle=True,
                collate_fn=collate_fn,
                generator=torch.Generator(device=self.device),
            )

            # 예측 점수
            for data in data_loader:
                self.model.eval()
                question, response, question_shift, response_shift, masked = data
                predict, att = self.model(
                    question.long(), response.long(), question_shift.long()
                )
                predict = torch.masked_select(predict, masked)
                result_dict[predict_q] = predict[-1].item()

            prev_predict_q = predict_q

        logging.debug(f"{result_dict = }")
        logging.debug("RESULT_KC {}".format({
            indexing_to_question_dict[key]: value for key, value in result_dict.items()
        }))
        # 문항 번호 변환, 수치 변환
        return {
            indexing_to_question_dict[key]: value for key, value in result_dict.items()
        }
