"""Model fine-tuning service for SQL data cleaning tasks."""

import json
import logging
import os
from pathlib import Path
from typing import List, Dict, Any

import torch
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    TrainingArguments,
    Trainer,
    DataCollatorForLanguageModeling,
)
from datasets import Dataset, DatasetDict
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from trl import SFTTrainer

from src.config import config

logger = logging.getLogger(__name__)


class ModelFinetuner:
    """Fine-tunes LLM for SQL data cleaning tasks."""

    def __init__(self):
        self.logger = logging.getLogger(self.__class__.__name__)
        self.base_model_name = config.BASE_LLM_MODEL_NAME
        self.finetuned_model_path = config.FINETUNED_LLM_MODEL_PATH
        self.output_dir = Path(self.finetuned_model_path)
        self.output_dir.mkdir(parents=True, exist_ok=True)

        self.logger.info(f"ModelFinetuner initialized")
        self.logger.info(f"Base model: {self.base_model_name}")
        self.logger.info(f"Output path: {self.output_dir}")

    def load_training_data(self, data_path: str = None) -> List[Dict[str, str]]:
        """Load training data from JSONL file."""
        if data_path is None:
            data_path = config.TRAINING_DATA_DIR / "training_data.jsonl"
        else:
            data_path = Path(data_path)

        self.logger.info(f"Loading training data from {data_path}")

        examples = []
        with open(data_path, 'r') as f:
            for line in f:
                entry = json.loads(line.strip())
                examples.append({
                    "input": entry["input"],
                    "output": entry["output"],
                })

        self.logger.info(f"Loaded {len(examples)} training examples")
        return examples

    def format_training_example(self, example: Dict[str, str]) -> str:
        """Format a single training example for instruction tuning."""
        return f"""<|begin_of_text|><|start_header_id|>system<|end_header_id|>

You are a SQL expert that cleans messy data. Given a dataset schema and issues, generate a PostgreSQL-compatible SQL pipeline to clean the data.

<|eot_id|><|start_header_id|>user<|end_header_id|>

{example['input']}

<|eot_id|><|start_header_id|>assistant<|end_header_id|>

{example['output']}<|eot_id|>"""

    def prepare_dataset(self, examples: List[Dict[str, str]]) -> Dataset:
        """Prepare dataset for training."""
        self.logger.info("Preparing training dataset...")

        formatted_examples = [
            {"text": self.format_training_example(ex)}
            for ex in examples
        ]

        dataset = Dataset.from_list(formatted_examples)
        self.logger.info(f"Dataset prepared with {len(dataset)} examples")

        return dataset

    def load_model_and_tokenizer(self) -> tuple:
        """Load base model and tokenizer with quantization."""
        self.logger.info(f"Loading base model: {self.base_model_name}")

        # Load tokenizer
        tokenizer = AutoTokenizer.from_pretrained(
            self.base_model_name,
            trust_remote_code=True,
        )
        tokenizer.pad_token = tokenizer.eos_token

        # Load model with quantization
        model = AutoModelForCausalLM.from_pretrained(
            self.base_model_name,
            trust_remote_code=True,
            torch_dtype=torch.float16,
            device_map="auto",
            load_in_4bit=config.USE_4BIT,
            bnb_4bit_quant_type=config.BNB_4BIT_QUANT_TYPE,
            bnb_4bit_compute_dtype=getattr(torch, config.BNB_4BIT_COMPUTE_DTYPE),
            bnb_4bit_use_double_quant=config.BNB_4BIT_USE_DOUBLE_QUANT,
        )

        # Prepare model for k-bit training
        model = prepare_model_for_kbit_training(model)

        # Configure LoRA
        lora_config = LoraConfig(
            r=8,
            lora_alpha=16,
            target_modules=[
                "q_proj",
                "k_proj",
                "v_proj",
                "o_proj",
                "gate_proj",
                "up_proj",
                "down_proj",
            ],
            lora_dropout=0.05,
            bias="none",
            task_type="CAUSAL_LM",
        )

        model = get_peft_model(model, lora_config)

        self.logger.info(f"Model loaded with LoRA config")
        self.logger.info(f"Trainable parameters: {model.num_parameters()}")

        return model, tokenizer

    def train(
        self,
        training_data_path: str = None,
        num_epochs: int = 3,
        batch_size: int = 4,
        learning_rate: float = 2e-4,
        max_seq_length: int = 2048,
    ) -> None:
        """Train the model on the cleaning data."""
        self.logger.info("Starting model fine-tuning...")

        # Load data
        examples = self.load_training_data(training_data_path)

        # Prepare dataset
        dataset = self.prepare_dataset(examples)

        # Split dataset
        train_test_split = dataset.train_test_split(test_size=0.1)
        train_dataset = train_test_split["train"]
        eval_dataset = train_test_split["test"]

        # Load model and tokenizer
        model, tokenizer = self.load_model_and_tokenizer()

        # Training arguments
        training_args = TrainingArguments(
            output_dir=str(self.output_dir),
            num_train_epochs=num_epochs,
            per_device_train_batch_size=batch_size,
            per_device_eval_batch_size=batch_size,
            gradient_accumulation_steps=4,
            learning_rate=learning_rate,
            logging_dir=str(self.output_dir / "logs"),
            logging_steps=10,
            evaluation_strategy="steps",
            eval_steps=100,
            save_strategy="steps",
            save_steps=100,
            save_total_limit=3,
            load_best_model_at_end=True,
            metric_for_best_model="loss",
            greater_is_better=False,
            fp16=True,
            report_to="none",
        )

        # Data collator
        data_collator = DataCollatorForLanguageModeling(
            tokenizer=tokenizer,
            mlm=False,
        )

        # Create trainer
        trainer = Trainer(
            model=model,
            args=training_args,
            train_dataset=train_dataset,
            eval_dataset=eval_dataset,
            tokenizer=tokenizer,
            data_collator=data_collator,
        )

        # Train
        self.logger.info("Starting training...")
        trainer.train()

        # Save model
        self.logger.info("Saving model...")
        trainer.save_model(str(self.output_dir))
        tokenizer.save_pretrained(str(self.output_dir))

        self.logger.info(f"Training complete. Model saved to {self.output_dir}")

        # Save training config
        training_config = {
            "base_model": self.base_model_name,
            "num_epochs": num_epochs,
            "batch_size": batch_size,
            "learning_rate": learning_rate,
            "max_seq_length": max_seq_length,
            "training_examples": len(examples),
        }

        config_path = self.output_dir / "training_config.json"
        with open(config_path, 'w') as f:
            json.dump(training_config, f, indent=2)

        self.logger.info(f"Training config saved to {config_path}")


def main():
    """Main entry point for fine-tuning."""
    import argparse

    parser = argparse.ArgumentParser(
        description="Fine-tune LLM for SQL data cleaning tasks"
    )
    parser.add_argument(
        "--data",
        type=str,
        default=None,
        help="Path to training data JSONL file",
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=3,
        help="Number of training epochs",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=4,
        help="Batch size per device",
    )
    parser.add_argument(
        "--learning-rate",
        type=float,
        default=2e-4,
        help="Learning rate",
    )
    parser.add_argument(
        "--max-seq-length",
        type=int,
        default=2048,
        help="Maximum sequence length",
    )

    args = parser.parse_args()

    finetuner = ModelFinetuner()

    finetuner.train(
        training_data_path=args.data,
        num_epochs=args.epochs,
        batch_size=args.batch_size,
        learning_rate=args.learning_rate,
        max_seq_length=args.max_seq_length,
    )


if __name__ == "__main__":
    main()
