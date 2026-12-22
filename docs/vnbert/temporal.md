# Longitudinal observations and survival ranking

For a repeated measurement, reuse its feature ID at every visit and supply the
time alongside each value. The same encoder can learn from measurements at
irregular intervals and from treatment courses with known or missing endpoints.

## Represent a timeline

Choose one time origin per record and the same unit across the dataset. This
example uses days from treatment initiation. Feature 4 is measured twice and
feature 5 describes a prior treatment. The numbers are synthetic.

```python
import torch
from transformers import BertConfig
from clinical_transformer import (
    TemporalCollator, vnBertPretrainedModelForMVP, vnBertForSurvival,
)

records = [
    dict(tokens=[4, 4, 5], values=[-0.4, 0.2, 1.0],
         times=[0, 28, -180], end_times=[torch.nan, torch.nan, -30]),
    dict(tokens=[4, 4], values=[0.1, -0.3], times=[0, 56]),
    dict(tokens=[4, 6], values=[0.9, 1.0], times=[7, torch.nan]),
]
```

Use `torch.nan` for each unknown time and omit an entire time vector when all
its entries are missing. Day zero is an observed time. A course with only an
end date can use an unknown start. Reuse the endpoints for fields that belong
to the same course. Give different measurement types distinct IDs. Keep
categorical encoding, value scaling and any prediction cutoff in your data
preparation. The encoder attends bidirectionally to the supplied observations.

The collator accepts one-dimensional arrays before padding. Feature IDs start
at 3. It adds CLS (2) and right padding (0), preserves the input order and
does not truncate. Omit unobserved measurements or encode missingness using a
dedicated feature. Supply finite values and reserve −10 for masking. Repeated
features require aligned arrays because a dictionary keyed by feature name
would overwrite earlier observations.

The encoder projects a signed `log1p(abs(offset))` and a presence flag for each
endpoint. Both missing endpoints contribute a zero vector. The temporal vector
is added to the field and value embeddings before final normalization. Moving a
measurement to another date can change its representation. Reordering complete
observations preserves the pooled representation in evaluation mode.

## Pretrain with masked values

```python
config = BertConfig(
    vocab_size=32, pad_token_id=0, hidden_size=64, num_hidden_layers=2,
    num_attention_heads=4, intermediate_size=128, use_time_embeddings=True,
)
mvp = vnBertPretrainedModelForMVP(config)
optimizer = torch.optim.AdamW(mvp.parameters(), lr=3e-4)
batch = TemporalCollator(mask_probability=0.2)(records)
targets = batch.pop("labels")
masked = batch["values"].eq(-10)
predictions = mvp(**batch).value_predictions
loss = (predictions[masked] - targets[masked]).square().mean()
optimizer.zero_grad()
loss.backward()
optimizer.step()
mvp.save_pretrained("temporal-mvp")
```

The snippet shows one update. Use the collator as the DataLoader's
`collate_fn` to resample masks each epoch. The built-in Lightning trainer also
forwards both time tensors. An optional boolean `mask` per record overrides
random masking, for example `[True, True, False]` to hide two values together.
Masking keeps the feature's time visible to its query. Use only context that is
available for the task and remove any dates that would reveal a target.

## Transfer the encoder to survival ranking

```python
model = vnBertForSurvival.from_pretrained("temporal-mvp")
model.train()
inputs = TemporalCollator(mask_probability=0)(records)
# Columns are observed duration and event indicator (1 event, 0 censored).
labels = torch.tensor([[100., 1.], [210., 0.], [180., 1.]])
opt = torch.optim.AdamW(model.parameters(), lr=2e-5)
opt.zero_grad()
output = model(**inputs, labels=labels)
output.loss.backward()
opt.step()
model.eval()
with torch.no_grad():
    risk = model(**inputs).logits.squeeze(-1)
```

Loading an MVP checkpoint replaces its value prediction head with a newly
initialized risk head. The encoder and time parameters transfer. For each
supervised fold, load a fresh copy and create a new optimizer. The survival
model pools CLS and the mean of unmasked, nonpadding features. Higher scores
rank earlier events first. These scores are uncalibrated.

The smooth concordance loss averages `sigmoid((risk_j - risk_i) / sigma)`
for observed events at i that precede j. An event tied with a censoring
time is comparable. Two events at the same time are excluded. Set
`config.survival_sigma` to a positive value to adjust the default of 1.
Comparisons are local to a batch. A batch without pairs returns zero with
zero gradients. Resample such batches or skip the optimizer step. Measure
exact concordance over the complete evaluation cohort.

## Compatibility

With the default configuration, vnBERT keeps its original parameter names and
requires no dates. Enable `use_time_embeddings=True` before passing time
tensors. To adapt an existing untimed checkpoint, load its BertConfig, set
the flag and pass that configuration to `from_pretrained`. Train the new time
projection before evaluating it. Omitting both time tensors bypasses the
projection. Checkpoint serialization retains the flag.
