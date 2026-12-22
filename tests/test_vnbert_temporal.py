"""Synthetic longitudinal examples for vnBERT."""

import tempfile
import unittest

import torch
from transformers import BertConfig

from clinical_transformer import TemporalCollator, vnBertPretrainedModelForMVP
from clinical_transformer.vnbert import LightningTrainerModel


def make_config(**overrides):
    params = dict(
        vocab_size=32, hidden_size=32, intermediate_size=64, num_attention_heads=4,
        num_hidden_layers=2, pad_token_id=0, optimizer="torch.optim.AdamW", learning_rate=1e-4,
    )
    return BertConfig(**{**params, **overrides})


class TemporalTest(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(79)
        self.config = make_config(use_time_embeddings=True)
        self.model = vnBertPretrainedModelForMVP(self.config).eval()
        self.items = [
            dict(tokens=[4, 4, 5], values=[-1., 1., .1], times=[0., 84., -300.5],
                 end_times=[torch.nan, torch.nan, -60.]),
            dict(tokens=[7], values=[0.]),
        ]
        self.batch = TemporalCollator(0)(self.items)

    def test_old_weights_and_undated_inputs(self):
        old = vnBertPretrainedModelForMVP(make_config()).eval()
        self.assertFalse(any("time_embeddings" in k for k in old.state_dict()))
        diff = self.model.load_state_dict(old.state_dict(), strict=False)
        self.assertEqual(diff.missing_keys, ["embedder.time_embeddings.projection.weight"])
        self.assertFalse(diff.unexpected_keys)
        t, v = self.batch["tokens"], self.batch["values"]
        old_output = old(t, v).value_predictions
        for times in (None, torch.full_like(v, torch.nan)):
            actual = self.model(t, v, times=times).value_predictions
            torch.testing.assert_close(old_output, actual, atol=0, rtol=0)
        with self.assertRaisesRegex(ValueError, 'use_time_embeddings'):
            old(**self.batch)

    def test_date_assignment_matters_but_row_order_does_not(self):
        original = self.model(**self.batch).last_hidden_state[:, 0]
        perm = [0, 2, 1, 3]
        shuffled = {k: x[:, perm] for k, x in self.batch.items()}
        torch.testing.assert_close(original, self.model(**shuffled).last_hidden_state[:, 0])
        swapped = {**self.batch, "times": self.batch["times"][:, perm]}
        changed = self.model(**swapped).last_hidden_state[:, 0]
        self.assertGreater((original[0] - changed[0]).abs().max().item(), 1e-6)
        torch.testing.assert_close(original[1], changed[1])

    def test_missing_zero_fractional_and_interval_end(self):
        enc = self.model.embedder.time_embeddings
        t = torch.tensor([[3, 3, 3, 3, 3, 3, 0]])
        days = torch.tensor([[torch.nan, 0., -.5, .5, 0., 0., 42.]])
        end = torch.tensor([[torch.nan]*4 + [1., 9., 2.]])
        h = enc(t, days, end)[0]
        torch.testing.assert_close(h[0], torch.zeros_like(h[0]))
        torch.testing.assert_close(h[6], h[0])
        self.assertEqual(len(torch.unique(h[:6], dim=0)), 6)
        self.assertTrue(torch.isfinite(h).all())
        with self.assertRaisesRegex(ValueError, 'match tokens'):
            enc(t, days[:, :-1], end)

    def test_padding_and_no_cross_patient_effect(self):
        one = TemporalCollator(0)(self.items[1:])
        expected = self.model(**one).last_hidden_state[0]
        out = self.model(**self.batch).last_hidden_state
        torch.testing.assert_close(out[1, :2], expected)
        torch.testing.assert_close(out[1, 2:], torch.zeros_like(out[1, 2:]))
        self.batch["times"][1, 2:] = 100.
        torch.testing.assert_close(out, self.model(**self.batch).last_hidden_state)

    def test_whole_visit_mask_keeps_dates_and_hides_values(self):
        collate = TemporalCollator()
        record = dict(self.items[0], mask=[True, True, False])
        batch = collate([record, self.items[1]])
        self.assertEqual(batch["tokens"].tolist(), [[2, 4, 4, 5], [2, 7, 0, 0]])
        self.assertEqual(batch["values"][0, 1:3].tolist(), [-10., -10.])
        self.assertEqual(batch["labels"][0, 1:3].tolist(), [-1., 1.])
        self.assertEqual(batch["times"][0, 1:].tolist(), [0., 84., -300.5])
        self.assertEqual(batch["end_times"][0, 3].item(), -60.)
        self.assertTrue(torch.isnan(batch["times"][:, 0]).all())
        self.assertTrue(torch.isnan(batch["times"][1]).all())
        self.assertNotIn("labels", self.batch)
        changed = collate([dict(record, values=[9., 4., .1])])
        self.assertTrue(torch.equal(batch["values"][0], changed["values"][0]))
        # Masked tokens are queries only. Their dates cannot affect visible states.
        h = self.model(**batch).last_hidden_state
        batch["times"][0, 1] = 120.
        other = self.model(**batch).last_hidden_state
        torch.testing.assert_close(h[0, [0, 3]], other[0, [0, 3]])
        self.assertFalse(torch.allclose(h[0, 1], other[0, 1]))

    def test_invalid_data_and_random_masks(self):
        for change in [dict(tokens=[0]), dict(times=[1., 2.]), dict(values=[-10.]),
                       dict(values=[torch.nan]), dict(end_times=[torch.inf])]:
            with self.assertRaises(ValueError):
                TemporalCollator()([{**self.items[1], **change}])
        batch = TemporalCollator(.5)(self.items)
        self.assertEqual((batch["values"] == -10).sum(1).tolist(), [2, 1])
        self.assertFalse((batch["values"][:, 0] == -10).any())
        self.assertFalse((batch["values"][batch["tokens"] == 0] == -10).any())

    def test_lightning_mvp_trains_time_projection(self):
        trainer = LightningTrainerModel(self.config)
        batch = TemporalCollator(.5)(self.items)
        loss = trainer.training_step(batch, 0)
        loss.backward()
        grad = trainer.model.embedder.time_embeddings.projection.weight.grad
        self.assertTrue(torch.isfinite(grad).all() and grad.norm() > 0)

    def test_save_and_reload(self):
        with tempfile.TemporaryDirectory() as path:
            self.model.save_pretrained(path)
            loaded = vnBertPretrainedModelForMVP.from_pretrained(path).eval()
        self.assertTrue(loaded.config.use_time_embeddings)
        torch.testing.assert_close(self.model(**self.batch).value_predictions,
                                   loaded(**self.batch).value_predictions)
