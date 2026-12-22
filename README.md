# Clinical Transformer

A framework for training and deploying transformer-based foundation models on clinical, genomic, and tabular data. Built on HuggingFace Transformers with distributed training via DeepSpeed and PyTorch Lightning.

## Key Features

- **Value-based BERT (vnBERT)** -- transformer architecture that natively handles continuous numerical values alongside categorical tokens
- **Masked Value Prediction** -- self-supervised pretraining objective that learns feature relationships by predicting masked values from context
- **HuggingFace-compatible** -- trained models are saved in standard HuggingFace format for easy loading and sharing
- **Scalable training** -- multi-GPU distributed training with DeepSpeed ZeRO and mixed precision
- **Flexible tokenizers** -- separate tokenizers for gene expression data and mixed tabular data (numerical + categorical)

## Quick Start

### Installation

```bash
# Set up a virtual environment with uv
uv venv && source .venv/bin/activate
uv pip install -e .

# Or install directly from GitHub
uv pip install git+https://github.com/gaarangoa/ClinicalTransformer.git
```

### Inference

```python
from clinical_transformer import vnBertPretrainedModelForMVP, vnBertTokenizerTabular
import torch

device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

model_path = "/path/to/model_hub/"
tokenizer = vnBertTokenizerTabular.from_pretrained(model_path)
model = vnBertPretrainedModelForMVP.from_pretrained(
    model_path, attn_implementation="sdpa"
).to(device)
model.eval()

# Each sample is a dict mapping feature names to values
samples = [{"Age": 65.0, "BMI": 24.5, "Cancer_type": "NSCLC", "TMB": 12.0}]

processed = tokenizer(
    samples,
    return_attention_mask=False,
    return_minmax_values=True,
    return_tensors="pt",
)

tokens = processed["input_ids"].to(device)
values = processed["minmax_values"].to(device)

with torch.inference_mode():
    output = model(
        tokens=tokens, values=values,
        output_last_states=True, return_dict=True,
    )
```

## Longitudinal observations

vnBERT accepts optional observation times and interval endpoints. See the
[longitudinal tutorial](docs/vnbert/temporal.md) for variable-length batches,
masked value pretraining and fine-tuning a patient-level survival ranker.

## Training Pipeline

The full vnBERT pipeline has five steps:

| Step | Description |
|------|-------------|
| **1. Build Dataset** | Tokenize raw data (CSV/DataFrame) into an AnnData `.h5ad` file |
| **2. Configuration** | Write a `config.yaml` controlling model architecture, training, and data |
| **3. Training** | Launch distributed pretraining with `torchrun` and DeepSpeed |
| **4. Release Model** | Convert DeepSpeed checkpoints to HuggingFace format |
| **5. Inference** | Load the model and extract embeddings for downstream tasks |

```bash
# Training launch example (8 GPUs)
torchrun --nproc_per_node=8 train.py config.yaml
```

See the [full documentation](https://gaarangoa.github.io/ClinicalTransformer/) for detailed guides on each step.

## Pretrained Models

| Model | Parameters | Data | Application |
|-------|-----------|------|-------------|
| vnBERT RNA | TBD | TBD | TBD |


## Docker

```bash
# Build
docker build -t clinical-transformer .

# Run with GPU access
docker run --gpus all -it clinical-transformer

# Mount data and models
docker run --gpus all -v /path/to/data:/data -v /path/to/models:/models -it clinical-transformer
```

## Requirements

- Python 3.10+
- PyTorch 2.5+
- Lightning 2.5+
- DeepSpeed 0.16+
- CUDA-capable GPU (for training)

## License

See [LICENSE](LICENSE) for details.
