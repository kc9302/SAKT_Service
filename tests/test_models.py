import configparser
import os

import torch
from sakt_core.models import SAKT, Student_SAKT
import pytest

class TestModels:
    """Test class for the model classes."""

    def test_sakt_base_model(self):
        """Test the SAKT base model creation and forward pass."""
        number_questions = 100
        n = 50
        d = 128
        number_attention_heads = 8
        dropout = 0.1
        
        model = SAKT(number_questions, n, d, number_attention_heads, dropout)
        
        q = torch.randint(0, number_questions, (8, n))
        r = torch.randint(0, 2, (8, n))
        qry = torch.randint(0, number_questions, (8, n))
        
        p, attn_weights = model(q, r, qry) # No rank argument
        
        assert p.shape == (8, n)
        # The original model's forward returns attn_weights.shape as (seq_len, batch_size, seq_len)
        # After permute in forward, it becomes (batch_size, seq_len, seq_len)
        assert attn_weights.shape == (8, n, n) # Adjusted for the new forward method behavior

    def test_student_sakt_model(self):
        """Test the Student_SAKT model creation and forward pass."""
        number_questions = 100
        n = 50
        d = 64 # Smaller dimension for student model
        number_attention_heads = 4
        dropout = 0.1
        
        model = Student_SAKT(number_questions, n, d, number_attention_heads, dropout)
        
        q = torch.randint(0, number_questions, (8, n))
        r = torch.randint(0, 2, (8, n))
        qry = torch.randint(0, number_questions, (8, n))
        
        p, attn_weights = model(q, r, qry, 'cpu')
        
        assert p.shape == (8, n)
        assert attn_weights.shape == (8, n, n)

    def test_sakt_robustness_shorter_sequence(self):
        """Test SAKT with a sequence shorter than its max length n."""
        n_model = 50
        n_short = 10
        model = SAKT(100, n_model, 64, 4, 0.1)
        
        q = torch.randint(0, 100, (2, n_short))
        r = torch.randint(0, 2, (2, n_short))
        qry = torch.randint(0, 100, (2, n_short))
        
        # This used to crash before the slicing fix
        p, _ = model(q, r, qry)
        assert p.shape == (2, n_short)

    def test_student_config_is_smaller_than_teacher(self):
        """The shipped distillation config must actually compress the model."""
        config = configparser.ConfigParser()
        config.read(os.path.join(os.path.dirname(__file__), "..", "config", "distillation_config.ini"))

        def count(cls, section):
            c = config[section]
            model = cls(
                c.getint("number_questions"), c.getint("n"), c.getint("d"),
                c.getint("number_attention_heads"), c.getfloat("dropout"),
            )
            return sum(p.numel() for p in model.parameters())

        assert count(Student_SAKT, "student_model") < count(SAKT, "teacher_model")
