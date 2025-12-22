import torch
from sakt_core.data_utils import match_sequence_length
import numpy as np

class TestUtils:
    """Test class for the utility functions."""

    def test_match_sequence_length(self):
        """Test the match_sequence_length function."""
        user_list = ['user1', 'user2']
        question_sequences = [np.array([1, 2, 3]), np.array([4, 5, 6, 7])]
        response_sequences = [np.array([1, 0, 1]), np.array([0, 1, 0, 1])]
        sequence_length = 2

        proc_user_list, proc_question_sequences, proc_response_sequences = match_sequence_length(
            user_list, question_sequences, response_sequences, sequence_length
        )

        assert len(proc_user_list) == 3
        assert len(proc_question_sequences) == 3
        assert len(proc_response_sequences) == 3

