import pytest
import torch
import argparse
from unittest.mock import MagicMock

from src.recognizers.neural_networks.model_interface import RecognitionModelInterface, ModelInput

class MockVocab:
    def __init__(self):
        self.bos_index = 1
        self.eos_index = 2
    def __len__(self):
        return 50

def mock_get_vocabularies(vocab_data, use_bos, use_eos, builder=None):
    return MockVocab(), MockVocab()

@pytest.mark.parametrize("pos_enc", ["sinusoidal", "none", "rope", "alibi", "txl"])
def test_custom_transformer_variants(pos_enc, monkeypatch):
    monkeypatch.setattr(
        "src.recognizers.neural_networks.model_interface.get_vocabularies", 
        mock_get_vocabularies
    )

    interface = RecognitionModelInterface()

    args = argparse.Namespace(
        architecture='transformer',
        num_layers=1,
        d_model=16,
        num_heads=2,
        feedforward_size=32,
        dropout=0.1,
        hidden_units=None,
        use_language_modeling_head=True,
        use_next_symbols_head=False,
        pos_enc=pos_enc
    )

    kwargs = interface.get_kwargs(args, vocabulary_data=None)
    model = interface.construct_model(**kwargs)
    assert isinstance(model, torch.nn.Module)

    mock_input = ModelInput(
        input_sequence=torch.randint(3, 40, (2, 4)),
        last_index=torch.tensor([3, 2], dtype=torch.long),
        positive_mask=torch.tensor([True, False], dtype=torch.bool)
    )

    class DummySaver:
        kwargs = {
            'bos_index': 1, 
            'eos_index': 2, 
            'use_language_modeling_head': True, 
            'use_next_symbols_head': False, 
            'output_vocabulary_size': 50
        }
    interface.on_saver_constructed(args, DummySaver())

    logits = interface.get_logits(model, mock_input)
    recognition_logits, lm_logits, _ = logits

    assert recognition_logits.shape == (2,)
