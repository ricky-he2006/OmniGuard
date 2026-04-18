"""LLM client for script generation using fine-tuned Qwen2.5-Coder model with LoRA."""

import logging
import time
from typing import Optional

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from peft import PeftModel

from src.config import config
from src.models.dataset_info import DatasetInfo

logger = logging.getLogger(__name__)


class LLMClient:
    """Client for fine-tuned Qwen2.5-Coder model with LoRA adapter."""

    def __init__(self):
        self.logger = logging.getLogger(self.__class__.__name__)
        self.model: Optional[AutoModelForCausalLM] = None
        self.tokenizer: Optional[AutoTokenizer] = None
        self._model_loaded = False

    def load_model(self) -> None:
        """Load the base model and apply the fine-tuned LoRA adapter."""
        if self._model_loaded:
            return

        self.logger.info(f"Loading base model: {config.BASE_LLM_MODEL_NAME}")
        self.logger.info(f"Applying fine-tuned adapter from: {config.FINETUNED_LLM_MODEL_PATH}")

        try:
            # Setup quantization config
            if config.USE_4BIT:
                try:
                    compute_dtype = getattr(torch, config.BNB_4BIT_COMPUTE_DTYPE)
                except AttributeError:
                    compute_dtype = torch.float32
                    self.logger.warning(f"Compute dtype {config.BNB_4BIT_COMPUTE_DTYPE} not found, defaulting to float32")
                bnb_config = BitsAndBytesConfig(
                    load_in_4bit=True,
                    bnb_4bit_quant_type=config.BNB_4BIT_QUANT_TYPE,
                    bnb_4bit_compute_dtype=compute_dtype,
                    bnb_4bit_use_double_quant=config.BNB_4BIT_USE_DOUBLE_QUANT,
                )
            else:
                bnb_config = None

            # Load base tokenizer
            self.tokenizer = AutoTokenizer.from_pretrained(
                config.BASE_LLM_MODEL_NAME,
                trust_remote_code=True,
            )

            if self.tokenizer.pad_token is None:
                self.tokenizer.pad_token = self.tokenizer.eos_token

            # Load base model with quantization
            # Try to use GPU, fall back to CPU if not enough memory
            try:
                base_model = AutoModelForCausalLM.from_pretrained(
                    config.BASE_LLM_MODEL_NAME,
                    quantization_config=bnb_config,
                    device_map="auto",
                    torch_dtype=torch.bfloat16,
                    trust_remote_code=True,
                )
            except Exception as gpu_error:
                self.logger.warning(f"GPU loading failed ({gpu_error}), falling back to CPU")
                # Try without quantization for CPU
                base_model = AutoModelForCausalLM.from_pretrained(
                    config.BASE_LLM_MODEL_NAME,
                    device_map="cpu",
                    torch_dtype=torch.float32,
                    trust_remote_code=True,
                )

            # Load and apply the fine-tuned LoRA adapter if it exists
            self.logger.info("Loading fine-tuned LoRA adapter...")
            try:
                self.model = PeftModel.from_pretrained(
                    base_model,
                    config.FINETUNED_LLM_MODEL_PATH,
                    is_trainable=False,
                )
                self.logger.info("Fine-tuned LoRA adapter loaded successfully")
            except Exception as e:
                self.logger.warning(f"Failed to load fine-tuned adapter ({e}), using base model only")
                self.model = base_model

            self._model_loaded = True
            self.logger.info("Model loaded successfully")

        except Exception as e:
            self.logger.error(f"Failed to load model: {e}")
            raise

    def generate_sql(
        self,
        prompt: str,
        context: Optional[DatasetInfo] = None,
        max_retries: int = 3
    ) -> str:
        """
        Generate an SQL script using the LLM.

        Args:
            prompt: The prompt to send to the LLM
            context: Optional dataset context
            max_retries: Maximum number of retry attempts

        Returns:
            Generated SQL script content
        """
        if not self._model_loaded:
            self.load_model()

        full_prompt = self._build_full_prompt(prompt, context)

        for attempt in range(max_retries):
            try:
                self.logger.info(f"Generating script (attempt {attempt + 1}/{max_retries})")

                # Tokenize
                inputs = self.tokenizer(
                    full_prompt,
                    return_tensors="pt",
                    truncation=True,
                    max_length=config.LLM_MAX_TOKENS
                )
                inputs = {k: v.to(self.model.device) for k, v in inputs.items()}

                # Generate
                start_time = time.time()
                outputs = self.model.generate(
                    **inputs,
                    max_new_tokens=2048,
                    temperature=config.LLM_TEMPERATURE,
                    top_p=config.LLM_TOP_P,
                    repetition_penalty=config.LLM_REPETITION_PENALTY,
                    do_sample=True,
                    pad_token_id=self.tokenizer.eos_token_id,
                )
                elapsed = time.time() - start_time

                # Decode
                generated_text = self.tokenizer.decode(
                    outputs[0][inputs["input_ids"].shape[1]:],
                    skip_special_tokens=True
                )

                self.logger.info(f"SQL generation completed in {elapsed:.2f}s")
                return generated_text

            except Exception as e:
                self.logger.error(f"SQL generation failed (attempt {attempt + 1}): {e}")
                if attempt == max_retries - 1:
                    raise
                time.sleep(2 ** attempt)  # Exponential backoff

        raise RuntimeError(f"SQL generation failed after {max_retries} attempts")

    def _build_full_prompt(
        self,
        prompt: str,
        context: Optional[DatasetInfo]
    ) -> str:
        """Build the full prompt with system instructions."""
        system_prompt = """You are an expert SQL data engineering specialist specializing in PostgreSQL.
Your task is to generate clean, production-ready SQL scripts for data cleaning and preprocessing.

Guidelines:
- Write ANSI-compliant SQL with PostgreSQL extensions
- Use Common Table Expressions (CTEs) for composable pipelines
- Use window functions for deduplication and ranking
- Include COALESCE and NULL handling
- Handle type coercion with CAST and TRY_CAST
- Filter invalid data and remove duplicates
- Include comments explaining each transformation step
- Output ONLY pure SQL code inside triple backticks (```sql ... ```)."""

        if context:
            context_str = self._format_context(context)
            return f"{system_prompt}\n\nDataset Context:\n{context_str}\n\nTask:\n{prompt}"

        return f"{system_prompt}\n\nTask:\n{prompt}"

    def _format_context(self, context: DatasetInfo) -> str:
        """Format dataset context as a string."""
        lines = [
            f"Dataset has {context.row_count} rows and {len(context.columns)} columns:",
            "",
        ]

        for col in context.columns:
            lines.append(f"- {col.name} ({col.inferred_type}): {col.null_count} nulls ({col.null_percentage}%), {col.unique_count} unique")

        if context.detected_issues:
            lines.extend(["", "Detected Issues:"])
            for issue in context.detected_issues:
                lines.append(f"- {issue}")

        return "\n".join(lines)