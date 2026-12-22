"""Single-event, right-censored survival ranking with a vnBERT encoder."""

import math

import torch
from torch import nn
from transformers.modeling_outputs import SequenceClassifierOutput

from .modeling import nBERTPretrainedModel


def smooth_cindex_loss(risk, labels, sigma=1.0):
    """Mean smoothed discordance over comparable pairs in one batch.

    Labels are [observed time, event indicator]. Higher risk predicts an earlier
    event. An event and censoring at the same time form one comparable pair.
    No comparable pairs yields a differentiable zero. Batches should sample
    both events and patients followed beyond them.
    """
    if risk.ndim == 2 and risk.shape[1] == 1:
        risk = risk[:, 0]
    if risk.ndim != 1 or labels.shape != (risk.shape[0], 2):
        raise ValueError("Expected risk [N] or [N, 1] and labels [N, 2]")
    if not math.isfinite(sigma) or sigma <= 0:
        raise ValueError("sigma must be finite and positive")
    time, event = labels.to(risk.device).unbind(dim=1)
    if not (torch.isfinite(time) & ((event == 0) | (event == 1))).all():
        raise ValueError("Expected finite times and binary event indicators")
    event = event.bool()
    earlier = time[:, None] < time[None, :]
    tied_censor = (time[:, None] == time[None, :]) & ~event[None, :]
    comparable = event[:, None] & (earlier | tied_censor)
    if risk.dtype in (torch.float16, torch.bfloat16):
        risk = risk.float()
    discordance = torch.sigmoid((risk[None, :] - risk[:, None]) / sigma)
    return (discordance * comparable).sum() / comparable.sum().clamp_min(1)


class vnBertForSurvival(nBERTPretrainedModel):
    """Rank patients by risk using CLS and the mean of observed feature states."""

    def __init__(self, config):
        super().__init__(config)
        self.dropout = nn.Dropout(config.hidden_dropout_prob)
        self.risk_head = nn.Linear(2 * config.hidden_size, 1)
        self.sigma = getattr(config, "survival_sigma", 1.0)
        self.post_init()

    def forward(
        self, tokens, values, times=None, end_times=None, labels=None,
        output_hidden_states=False, output_attentions=False, return_dict=True,
    ):
        """Return one risk logit per patient and optional smooth concordance loss.

        Pass unmasked sequences with CLS in the first position. Each row of
        labels must contain the observed time and a 0/1 event indicator.
        """
        if not tokens[:, 0].eq(2).all():
            raise ValueError("Each sequence must start with vnBERT CLS token 2")
        out = super().forward(
            tokens, values, times=times, end_times=end_times,
            output_hidden_states=output_hidden_states,
            output_attentions=output_attentions,
        )
        h = out.last_hidden_state
        observed = (tokens[:, 1:] != 0) & (values[:, 1:] != -10.)
        total = (h[:, 1:] * observed.unsqueeze(-1)).sum(dim=1)
        mean = total / observed.sum(dim=1, keepdim=True).clamp_min(1)
        pooled = torch.cat((h[:, 0], mean), dim=-1)
        logits = self.risk_head(self.dropout(pooled))
        loss = None if labels is None else smooth_cindex_loss(logits, labels, self.sigma)
        result = SequenceClassifierOutput(
            loss=loss, logits=logits, hidden_states=out.hidden_states, attentions=out.attentions
        )
        return result if return_dict else result.to_tuple()
