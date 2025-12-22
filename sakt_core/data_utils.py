import numpy as np

def match_sequence_length(
        user_list: list, 
        question_sequences: list,
        response_sequences: list,
        sequence_length: int,
        padding_value=-1
):
    """Function that matches the length of question_sequences and response_sequences to the length of sequence_length.

    Args:
        question_sequences: A list of question solutions for each student.
        response_sequences: A list of questions and answers for each student.
        sequence_length: Length of sequence.
        padding_value: Value of padding.

    Returns:
        length-matched parameters.

    Note:
        Return detail.

        - proc_question_sequences : length-matched question_sequences.
        - proc_response_sequences : length-matched response_sequences.

    Examples:
        >>> match_sequence_length(question_sequences=[[67 18 67 18 67 18 18 67 67 18 18 35 18 32 18]...],
        >>>                       response_sequence=[[0 0 1 1 0 0 0 0 0 0 0 0 0 0 0 0 0 1 1 1 0 0]...],
        >>>                       sequence_length=50,
        >>>                       padding_value=-1)
        ([[67 18 67 18 67 18 18 67 67 18 18 35 18 32 18 -1 -1 -1 ... -1 -1 -1]...],
        [[0 0 1 1 0 0 0 0 0 0 0 0 0 0 0 0 0 1 1 1 0 0 -1 -1 -1 ... -1 -1 -1]...])
    """
    proc_question_sequences = []
    proc_response_sequences = []
    proc_user_list = []
    
    for user, question_sequence, response_sequence in zip(user_list, question_sequences, response_sequences):

        i = 0

        while i + sequence_length + 1 < len(question_sequence):
            proc_user_list.append(user)
            proc_question_sequences.append(question_sequence[i:i + sequence_length + 1])
            proc_response_sequences.append(response_sequence[i:i + sequence_length + 1])
            i += sequence_length + 1
        
        proc_user_list.append(user)
        proc_question_sequences.append(
            np.concatenate(
                [
                    question_sequence[i:],
                    np.array([padding_value] * (i + sequence_length + 1 - len(question_sequence)))
                ]
            )
        )

        proc_response_sequences.append(
            np.concatenate(
                [
                    response_sequence[i:],
                    np.array([padding_value] * (i + sequence_length + 1 - len(question_sequence)))
                ]
            )
        )

    return proc_user_list, proc_question_sequences, proc_response_sequences
