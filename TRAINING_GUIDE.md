# OmniGuard Fine-Tuning Guide

This guide shows you how to fine-tune the DeepSeek Coder model for data preprocessing tasks.

## Prerequisites

### Hardware Requirements
- **GPU with at least 16GB VRAM** (recommended for training)
  - 8GB VRAM: Possible with smaller batch sizes and sequence lengths
  - 16GB+ VRAM: Recommended for full training
- **CPU**: 4+ cores recommended
- **RAM**: 16GB+ recommended
- **Storage**: 20GB+ free space for model and training data

### Software Requirements
- Python 3.10+
- CUDA-capable GPU with appropriate drivers
- Hugging Face account

## Setup

### 1. Install Dependencies

```bash
cd OmniGuard
pip install -r requirements.txt
```

### 2. Login to Hugging Face

```bash
huggingface-cli login
# Enter your token from https://huggingface.co/settings/tokens
```

## Training

### Quick Start

Run the training script:

```bash
python -m src.train
```

### Configuration Options

Edit `src/config.py` to customize training:

```python
# Training Data
TRAINING_DATASETS_COUNT: int = 10000  # Number of synthetic datasets to generate

# Model Settings
BASE_LLM_MODEL_NAME: str = "deepseek-ai/DeepSeek-Coder-v1.5"
FINETUNED_LLM_MODEL_PATH: str = "./models/omniguard-coder"

# Quantization (4-bit for memory efficiency)
USE_4BIT: bool = True
```

### Custom Training Arguments

To modify training parameters, edit the `train_model()` call in `src/train.py`:

```python
train_model(
    train_dataset=train_dataset,
    model_name=config.BASE_LLM_MODEL_NAME,
    output_dir=config.FINETUNED_LLM_MODEL_PATH,
    num_train_epochs=5,              # Increase for longer training
    per_device_train_batch_size=2,   # Increase if you have more VRAM
    gradient_accumulation_steps=2,   # Adjust based on batch size
    learning_rate=1e-4,              # Higher learning rate for faster training
    logging_steps=50,
    save_steps=500,
)
```

### Training with Custom Data

If you have your own training data:

1. Format as JSONL (one JSON object per line):
```json
{"input": "Describe your data cleaning task...", "output": "```python\n# Your solution\n```"}
```

2. Save to `data/training/training_data.jsonl`

3. Run training:
```bash
python -m src.train
```

## Monitoring Training

Training logs will be saved to `./models/omniguard-coder/logs/`.

Key metrics to watch:
- `loss`: Should decrease over time
- `learning_rate`: Current learning rate
- `training_steps`: Progress through training

## After Training

### Using the Fine-Tuned Model

The fine-tuned model will be saved to `./models/omniguard-coder/`.

To use it in your application, update `config.py`:

```python
FINETUNED_LLM_MODEL_PATH: str = "./models/omniguard-coder"
```

Then load it in your code:

```python
from transformers import AutoModelForCausalLM, AutoTokenizer

model = AutoModelForCausalLM.from_pretrained("./models/omniguard-coder")
tokenizer = AutoTokenizer.from_pretrained("./models/omniguard-coder")
```

### Inference with LoRA Weights

Since training uses LoRA (Low-Rank Adaptation), the adapter weights are separate:

```python
from peft import PeftModel, PeftConfig
from transformers import AutoModelForCausalLM, AutoTokenizer

base_model = AutoModelForCausalLM.from_pretrained("deepseek-ai/DeepSeek-Coder-v1.5")
lora_config = PeftConfig.from_pretrained("./models/omniguard-coder")
model = PeftModel.from_pretrained(base_model, "./models/omniguard-coder")
tokenizer = AutoTokenizer.from_pretrained("deepseek-ai/DeepSeek-Coder-v1.5")
```

## Troubleshooting

### Out of Memory (OOM) Errors
- Reduce `per_device_train_batch_size` to 1
- Reduce `max_length` in `tokenize_inputs()`
- Enable 4-bit quantization (default)

### Slow Training
- Increase `per_device_train_batch_size` if VRAM allows
- Use gradient checkpointing
- Consider using a GPU with more VRAM

### Model Not Improving
- Increase `num_train_epochs`
- Increase `learning_rate` slightly
- Ensure training data is diverse and high quality

## Architecture

### Training Pipeline
1. **Data Generation**: Generates synthetic training data using `TrainingDataGenerator`
2. **Tokenization**: Converts text to model-ready format with proper formatting
3. **LoRA Fine-Tuning**: Trains only adapter weights (not full model)
4. **Model Saving**: Saves both base model and LoRA adapters

### LoRA Configuration
- **Rank (r)**: 8 - Balance between parameters and capability
- **Alpha**: 32 - Scaling factor for adapters
- **Target Modules**: All attention and feed-forward layers
- **Trainable Parameters**: ~8M (vs 7B in full model)

## Performance Expectations

- **Training Time**: ~2-6 hours for 3 epochs on A100 (24GB VRAM)
- **Model Size**: ~4GB (4-bit quantized) or ~28GB (full precision)
- **Inference Speed**: ~50-100 tokens/second on modern GPU

## Best Practices

1. **Start Small**: Begin with 100-1000 examples, scale up if needed
2. **Monitor Loss**: Watch for overfitting (loss stops decreasing)
3. **Save Checkpoints**: Use `save_steps` to avoid losing progress
4. **Test Frequently**: Run inference periodically to check quality
5. **Backup Data**: Keep original data safe before training
