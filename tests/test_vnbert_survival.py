"""Test the risk direction, censoring, and transfer from a masked-value checkpoint."""

import tempfile
import unittest

import torch
from transformers import BertConfig

from clinical_transformer import (
    TemporalCollator,
    smooth_cindex_loss,
    vnBertForSurvival,
    vnBertPretrainedModelForMVP,
)
from clinical_transformer._legacy.losses.survival.cindex import cindex_loss, cindex_loss_squared


class ConcordanceTest(unittest.TestCase):
    def test_tied_events_and_censoring(self):
        y = torch.tensor([[2., 1.], [2., 1.], [2., 0.], [4., 0.], [1., 0.]])
        r = torch.tensor([1., 2., 0., -1., 9.], requires_grad=True)
        loss = smooth_cindex_loss(r, y, sigma=.5)
        pairs = [(0, 2), (0, 3), (1, 2), (1, 3)]
        expected = torch.stack([torch.sigmoid((r[j] - r[i]) / .5) for i, j in pairs]).mean()
        torch.testing.assert_close(loss, expected)
        self.assertLess(loss.item(), .5)
        self.assertGreater(smooth_cindex_loss(-r, y).item(), .5)
        self.assertEqual(smooth_cindex_loss(r * 0, y).item(), .5)
        loss.backward()
        self.assertTrue((r.grad[:2] < 0).all() and (r.grad[2:4] > 0).all())
        self.assertEqual(r.grad[-1].item(), 0.)

    def test_legacy_signature_and_mixed_precision(self):
        y = torch.tensor([[1., 1.], [2., 0.]])
        r = torch.tensor([[3.], [-2.]], dtype=torch.bfloat16)
        expected = torch.sigmoid(torch.tensor(-5.))
        torch.testing.assert_close(cindex_loss(Target=y, y_pred=r), expected)
        torch.testing.assert_close(cindex_loss_squared(y, r), expected * (1 - expected))

    def test_no_pairs_is_a_differentiable_zero(self):
        y = torch.tensor([[1., 0.], [3., 0.]])
        r = torch.tensor([2., 1.], requires_grad=True)
        loss = smooth_cindex_loss(r, y)
        self.assertEqual(loss.item(), 0.)
        loss.backward()
        torch.testing.assert_close(r.grad, torch.zeros_like(r))

    def test_invalid_shapes_and_targets(self):
        r = torch.ones(2)
        for labels in (torch.zeros(2), torch.ones(3, 2), torch.tensor([[1, 2], [2, 0]])):
            with self.assertRaises(ValueError):
                smooth_cindex_loss(r, labels)
        with self.assertRaises(ValueError):
            smooth_cindex_loss(r, torch.ones(2, 2), sigma=0)


class SurvivalModelTest(unittest.TestCase):
    def test_pretrain_transfer_finetune_and_reload(self):
        torch.manual_seed(93)
        config = BertConfig(
            vocab_size=32, hidden_size=32, num_hidden_layers=2, intermediate_size=64,
            num_attention_heads=4, pad_token_id=0, use_time_embeddings=True,
        )
        items = [
            dict(tokens=[4, 4, 5], values=[-1., 1., 0.], times=[0., 45., -17.]),
            dict(tokens=[6], values=[1.], times=[3.]),
            dict(tokens=[5, 7], values=[0., -1.], times=[1., 6.]),
        ]
        mvp = vnBertPretrainedModelForMVP(config)
        pretrain = TemporalCollator(.3)(items)
        target = pretrain.pop("labels")
        masked = pretrain["values"].eq(-10.)
        predicted = mvp(**pretrain).value_predictions
        loss = (predicted[masked] - target[masked]).square().mean()
        loss.backward()
        torch.optim.AdamW(mvp.parameters(), lr=.001).step()
        with tempfile.TemporaryDirectory() as path:
            mvp.save_pretrained(path)
            model = vnBertForSurvival.from_pretrained(path)
        for name, p in model.named_parameters():
            if not name.startswith("risk_head."):
                torch.testing.assert_close(p, mvp.get_parameter(name), rtol=0, atol=0)
        model.train()
        batch = TemporalCollator(0)(items)
        out = model(**batch, labels=torch.tensor([[1., 1.], [4., 0.], [3., 1.]]))
        self.assertEqual(out.logits.shape, (3, 1))
        out.loss.backward()
        for p in (model.risk_head.weight, model.embedder.time_embeddings.projection.weight):
            self.assertTrue(torch.isfinite(p.grad).all() and p.grad.norm() > 0)
        torch.optim.AdamW(model.parameters(), lr=.001).step()
        model.eval()
        with tempfile.TemporaryDirectory() as path:
            model.save_pretrained(path)
            loaded = vnBertForSurvival.from_pretrained(path).eval()
        scores = loaded(**batch).logits
        torch.testing.assert_close(scores, model(**batch, return_dict=False)[0])
        alone = loaded(**TemporalCollator(0)(items[1:2])).logits
        torch.testing.assert_close(alone[0], scores[1])
