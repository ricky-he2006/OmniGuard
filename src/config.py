"""Configuration settings for OmniGuard SQL-Native Data Processing Module."""

import os
from pathlib import Path
from typing import Optional

from dotenv import load_dotenv


# Load local environment variables from project root .env (if present).
load_dotenv(Path(__file__).resolve().parent.parent / ".env")


class Config:
    """Application configuration."""

    # Database Settings
    DATABASE_HOST: str = os.environ.get("DATABASE_HOST", "localhost")
    DATABASE_PORT: int = int(os.environ.get("DATABASE_PORT", "5432"))
    DATABASE_NAME: str = os.environ.get("DATABASE_NAME", "omniguard")
    DATABASE_USER: str = os.environ.get("DATABASE_USER", "postgres")
    DATABASE_PASSWORD: str = os.environ.get("DATABASE_PASSWORD", "")  # Should be set via environment variable in production
    DATABASE_URL: str = f"postgresql://{DATABASE_USER}:{DATABASE_PASSWORD}@{DATABASE_HOST}:{DATABASE_PORT}/{DATABASE_NAME}"

    # NVIDIA API Settings (for AI explanations)
    NVIDIA_API_KEY: str = os.environ.get("NVIDIA_API_KEY", "")  # API key for Kimi AI / NVIDIA API
    NVIDIA_API_URL: str = "https://integrate.api.nvidia.com/v1/chat/completions"
    NVIDIA_MODEL: str = "moonshotai/kimi-k2.5"

    # SQL Execution Limits
    SQL_EXECUTION_TIMEOUT: int = 30  # seconds
    MAX_QUERY_MEMORY_MB: int = 1024

    # LLM Settings (for base model and fine-tuning)
    BASE_LLM_MODEL_NAME: str = "Qwen/Qwen2.5-Coder-7B-Instruct"
    FINETUNED_LLM_MODEL_PATH: str = "./models/omniguard-coder"
    LLM_TEMPERATURE: float = 0.1
    LLM_MAX_TOKENS: int = 4096
    LLM_TOP_P: float = 0.95
    LLM_REPETITION_PENALTY: float = 1.15

    # Quantization Settings (BitsAndBytes)
    USE_4BIT: bool = True
    BNB_4BIT_QUANT_TYPE: str = "nf4"
    BNB_4BIT_COMPUTE_DTYPE: str = "float16"
    BNB_4BIT_USE_DOUBLE_QUANT: bool = True

    # Training Data Generation
    TRAINING_DATASETS_COUNT: int = 10000
    TRAINING_DATA_DIR: Path = Path("data/training")
    RAW_DATASETS_DIR: Path = Path("./data/datasets")

    # Paths
    BASE_DIR: Path = Path(__file__).parent.parent
    OUTPUT_DIR: Path = BASE_DIR / "output"
    LOGS_DIR: Path = BASE_DIR / "logs"
    SAMPLES_DIR: Path = BASE_DIR / "samples"
    MODELS_DIR: Path = BASE_DIR / "models"

    # Output Naming
    OUTPUT_PREFIX: str = "cleaned_"
    SQL_PREFIX: str = "generated_sql_"
    SCRIPT_PREFIX: str = "script_"

    # Validation Thresholds
    MIN_ROW_RETENTION_PCT: float = 90.0
    MAX_NULL_TOLERANCE_PCT: float = 50.0

    # Security
    ALLOWED_SQL_OPERATIONS: frozenset[str] = frozenset([
        "SELECT",
        "WITH",
        "CREATE TABLE",
        "INSERT",
        "UPDATE",
        "DELETE",
        "ALTER TABLE",
        "DROP TABLE",
    ])
    FORBIDDEN_SQL_PATTERNS: frozenset[str] = frozenset([
        "DELETE FROM",
        "DROP DATABASE",
        "ALTER SYSTEM",
        "EXECUTE",
        "PREPARE",
    ])

    # Logging
    LOG_LEVEL: str = "INFO"
    LOG_FORMAT: str = "%(asctime)s - %(name)s - %(levelname)s - %(message)s"

    @classmethod
    def ensure_directories(cls) -> None:
        """Create necessary directories if they don't exist."""
        cls.OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
        cls.LOGS_DIR.mkdir(parents=True, exist_ok=True)
        cls.TRAINING_DATA_DIR.mkdir(parents=True, exist_ok=True)
        cls.RAW_DATASETS_DIR.mkdir(parents=True, exist_ok=True)
        cls.MODELS_DIR.mkdir(parents=True, exist_ok=True)


# Global config instance
config = Config()
