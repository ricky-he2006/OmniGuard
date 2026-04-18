# Llama 3.1 8B Model Setup Instructions

## Important Notes
The Llama 3.1 8B model is a gated model on Hugging Face that requires:
1. Acceptance of Meta's license agreement
2. A Hugging Face account
3. Explicit access request approval

## Setup Steps

### 1. Request Access to the Model
1. Visit: https://huggingface.co/meta-llama/Llama-3.1-8B
2. Click "Request access" and follow the instructions
3. You'll need to agree to Meta's license terms
4. Access is typically granted within minutes to a few hours

### 2. Install Required Dependencies
```bash
pip install -r requirements.txt
```

### 3. Login to Hugging Face CLI
```bash
huggingface-cli login
```
You'll need to provide your Hugging Face access token (available at https://huggingface.co/settings/tokens)

### 4. Verify Model Access
After access is granted, you can verify with:
```bash
python -c "from transformers import AutoTokenizer; tokenizer = AutoTokenizer.from_pretrained('meta-llama/Meta-Llama-3.1-8B')"
```

### 5. Alternative: Use Quantized Version for Lower Resource Usage
For systems with limited VRAM, the 4-bit quantized version (used by default in OmniGuard) requires significantly less memory:
- Full model: ~16GB VRAM
- 4-bit quantized: ~4GB VRAM

## Model Download Process
When the LLMClient initializes, it will automatically:
1. Download the model from Hugging Face (if not cached)
2. Apply 4-bit quantization (bitsandbytes)
3. Load it into memory for inference

The model will be cached in your Hugging Face cache directory (usually `~/.cache/huggingface/hub/`)

## Troubleshooting
- **Access denied**: Ensure you've been granted access to the model on Hugging Face
- **Authentication errors**: Run `huggingface-cli login` again
- **Out of memory**: Ensure you have sufficient VRAM/RAM or reduce batch size
- **Missing dependencies**: Ensure all requirements are installed

## Notes on Model Usage
- The model is used solely for generating preprocessing scripts
- No user data is sent to external servers (everything runs locally)
- The model is loaded once and reused for multiple script generations
- First initialization may take several minutes as the model downloads and loads