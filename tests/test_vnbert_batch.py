"""Each vnBERT prediction must depend only on its own sample."""

import unittest

import torch
from transformers import BertConfig

from clinical_transformer import vnBertPretrainedModelForMVP


class VnBertBatchTest(unittest.TestCase):
    def test_batch_matches_individual_predictions(self):
        torch.manual_seed(112)
        config = BertConfig(
            vocab_size=16, hidden_size=32, intermediate_size=64,
            num_attention_heads=4, num_hidden_layers=2, pad_token_id=0,
        )
        model = vnBertPretrainedModelForMVP(config).eval()
        tokens = torch.tensor([[2, 4, 5], [2, 6, 7], [2, 4, 0]])
        values = torch.tensor([[1., -1., .2], [1., 3., -1.], [1., -10., 0.]])
        with torch.no_grad():
            batch = model(tokens, values)
            for i in range(len(tokens)):
                single = model(tokens[i:i+1], values[i:i+1])
                torch.testing.assert_close(batch.last_hidden_state[i], single.last_hidden_state[0])
                torch.testing.assert_close(batch.value_predictions[i], single.value_predictions[0])
        self.assertFalse(torch.equal(batch.last_hidden_state[0], batch.last_hidden_state[1]))
