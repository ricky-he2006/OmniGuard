"""Main CLI entry point for OmniGuard."""

import logging
import sys
import time
import numpy as np
from pathlib import Path
from typing import Optional

import click

from src.config import config
from src.services.input_handler import InputHandler, load_dataset_to_db
from src.services.analyzer import Analyzer
from src.services.llm_client import LLMClient
from src.services.script_generator import ScriptGenerator
from src.services.executor import Executor
from src.services.validator import Validator
from src.services.fraud_detector import FraudDetector, load_sample_transactions
from src.services.feature_engineer import FeatureEngineer
from src.utils.logging_utils import setup_logging
from src.utils.file_utils import FileUtils


# Setup logging
setup_logging()
logger = logging.getLogger(__name__)


# =============================================================================
# CLI GROUP
# =============================================================================

@click.group()
def cli():
    """OmniGuard CLI - Data Processing and Fraud Detection."""
    pass


# =============================================================================
# DATA PREPROCESSING COMMAND
# =============================================================================

@cli.command()
@click.option(
    '--input', '-i',
    type=click.Path(exists=True, path_type=Path),
    required=True,
    help='Input data file (CSV, Excel, JSON)'
)
@click.option(
    '--output', '-o',
    type=click.Path(path_type=Path),
    help='Output path for cleaned data'
)
@click.option(
    '--script-output', '-s',
    type=click.Path(path_type=Path),
    help='Path to save the generated script'
)
@click.option(
    '--log-file', '-l',
    type=click.Path(path_type=Path),
    help='Path to save execution logs'
)
@click.option(
    '--timeout', '-t',
    type=int,
    default=config.SQL_EXECUTION_TIMEOUT,
    help=f'Script execution timeout in seconds (default: {config.SQL_EXECUTION_TIMEOUT})'
)
@click.option(
    '--verbose', '-v',
    is_flag=True,
    help='Enable verbose logging'
)
def preprocess(
    input: Path,
    output: Optional[Path],
    script_output: Optional[Path],
    log_file: Optional[Path],
    timeout: int,
    verbose: bool
):
    """
    OmniGuard Data Preprocessing Module.

    Transforms messy datasets into ML-ready data using LLM-generated SQL scripts.
    """
    # Setup
    if verbose:
        logging.getLogger().setLevel(logging.DEBUG)

    if log_file:
        setup_logging(log_file=log_file)

    config.ensure_directories()

    # Determine output paths
    input_stem = input.stem
    if output is None:
        output = config.OUTPUT_DIR / f"{config.OUTPUT_PREFIX}{input_stem}.csv"
    if script_output is None:
        script_output = config.OUTPUT_DIR / f"{config.SCRIPT_PREFIX}{input_stem}.py"

    logger.info(f"OmniGuard Data Preprocessing - Starting")
    logger.info(f"Input: {input}")
    logger.info(f"Output: {output}")
    logger.info(f"Script: {script_output}")

    try:
        # Step 1: Load and validate input
        logger.info("Step 1/6: Loading dataset...")
        input_handler = InputHandler()
        df = input_handler.load_to_dataframe(input)

        if df is None:
            logger.error("Failed to load or validate input file")
            sys.exit(1)

        logger.info(f"Loaded dataset: {len(df)} rows, {len(df.columns)} columns")

        # Step 2: Analyze dataset
        logger.info("Step 2/6: Analyzing dataset...")
        analyzer = Analyzer()
        dataset_info = analyzer.analyze_dataframe(df)

        logger.info(f"Analysis complete: {len(dataset_info.columns)} columns analyzed")
        if dataset_info.detected_issues:
            logger.warning(f"Detected {len(dataset_info.detected_issues)} issues")
            for issue in dataset_info.detected_issues[:5]:
                logger.warning(f"  - {issue}")

        # Step 3: Generate script
        logger.info("Step 3/6: Generating preprocessing script...")
        llm_client = LLMClient()
        script_generator = ScriptGenerator(llm_client)

        try:
            script = script_generator.generate(
                dataset_info=dataset_info,
                save_path=script_output
            )
            logger.info(f"Script generated and saved to {script_output}")
        except Exception as e:
            logger.error(f"Script generation failed: {e}")
            sys.exit(1)

        # Step 4: Execute script
        logger.info("Step 4/6: Executing preprocessing script...")
        executor = Executor()
        exec_result = executor.execute_script(
            script=script,
            input_path=input,
            output_path=output,
            timeout=timeout
        )

        if not exec_result.success:
            logger.error(f"Script execution failed: {exec_result.error_message}")
            sys.exit(1)

        logger.info(f"Script executed in {exec_result.execution_time:.2f}s")
        for transformation in exec_result.transformations_applied[:5]:
            logger.info(f"  Applied: {transformation}")

        # Step 5: Validate output
        logger.info("Step 5/6: Validating output...")
        validator = Validator()
        validation_result = validator.validate_output(df, output)

        if validation_result.passed:
            logger.info("Validation passed")
        else:
            logger.warning("Validation completed with issues")
            for check in validation_result.failed_checks:
                logger.warning(f"  Failed: {check.name} - {check.message}")

        # Step 6: Report results
        logger.info("Step 6/6: Generating report...")
        report_path = config.OUTPUT_DIR / f"report_{input_stem}.txt"

        report_lines = [
            "=" * 60,
            "OMNIGUARD PREPROCESSING REPORT",
            "=" * 60,
            f"",
            f"Input File:     {input}",
            f"Output File:    {output}",
            f"Script File:    {script_output}",
            f"",
            f"Dataset Statistics:",
            f"  Input Rows:   {len(df)}",
        ]

        # Get output stats
        try:
            output_df = FileUtils.safe_read(output)
            if output_df:
                output_df = __import__('pandas').read_csv(output)
                report_lines.extend([
                    f"  Output Rows:  {len(output_df)}",
                    f"  Retention:    {len(output_df)/len(df)*100:.1f}%",
                ])
        except Exception:
            report_lines.append(f"  Output:       [Could not read]")

        report_lines.extend([
            f"",
            f"Detected Issues ({len(dataset_info.detected_issues)}):",
        ])
        for issue in dataset_info.detected_issues[:10]:
            report_lines.append(f"  - {issue}")

        report_lines.extend([
            f"",
            f"Validation Results:",
            f"  Status:       {'PASSED' if validation_result.passed else 'FAILED'}",
            f"  Checks:       {sum(1 for c in validation_result.checks if c.passed)}/{len(validation_result.checks)} passed",
        ])

        if validation_result.warnings:
            report_lines.append(f"  Warnings:     {len(validation_result.warnings)}")

        report_lines.extend([
            f"",
            f"Execution Time: {exec_result.execution_time:.2f}s",
            f"",
            "=" * 60,
        ])

        report_text = '\n'.join(report_lines)
        FileUtils.safe_write(report_path, report_text)

        # Print report
        print("\n" + report_text)
        logger.info(f"Report saved to {report_path}")
        logger.info("Processing complete!")

    except Exception as e:
        logger.exception(f"Pipeline failed: {e}")
        sys.exit(1)


# =============================================================================
# FRAUD DETECTION COMMAND
# =============================================================================

@cli.command()
@click.option(
    '--dataset', '-d',
    type=click.Choice(['credit_card', 'transaction', 'insurance', 'all']),
    help='Pre-built dataset(s) for fraud detection (use "all" for multi-dataset training)'
)
@click.option(
    '--input', '-i',
    type=click.Path(exists=True, path_type=Path),
    help='Custom input data file (CSV, Excel, JSON)'
)
@click.option(
    '--train', '-t',
    is_flag=True,
    help='Train new model'
)
@click.option(
    '--model', '-m',
    type=click.Path(path_type=Path),
    help='Path to trained model for prediction (can be custom model)'
)
@click.option(
    '--target', '-targ',
    type=str,
    help='Target column name for training'
)
@click.option(
    '--threshold', '-th',
    type=float,
    default=0.5,
    help='Fraud detection threshold (0-1)'
)
@click.option(
    '--claude-model', '-cm',
    type=str,
    help='Path to Claude model file for custom model import'
)
@click.option(
    '--verbose', '-v',
    is_flag=True,
    help='Enable verbose logging'
)
def detect(
    dataset: Optional[str],
    input: Optional[Path],
    train: bool,
    model: Optional[Path],
    target: Optional[str],
    threshold: float,
    claude_model: Optional[str],
    verbose: bool
):
    """
    OmniGuard Fraud Detection Module.

    Detects fraudulent transactions using ML models trained on cleaned data.
    Supports multi-dataset training and custom model import.
    """
    if verbose:
        logging.getLogger().setLevel(logging.DEBUG)

    config.ensure_directories()

    # Import custom Claude model if provided
    custom_claude_model = None
    if claude_model:
        try:
            from src.ml_models.model_selector import ModelSelector
            from src.ml_models.base import BaseModel
            # Load custom Claude model
            custom_claude_model = BaseModel(name="claude_custom", model_path=claude_model)
            if not custom_claude_model.model_path.exists():
                click.echo(f"Error: Claude model file not found: {claude_model}")
                sys.exit(1)
            click.echo(f"Loaded custom Claude model from: {claude_model}")
        except Exception as e:
            click.echo(f"Error loading Claude model: {e}")
            sys.exit(1)

    detector = FraudDetector()

    try:
        if dataset:
            # Use pre-built dataset(s)
            input_paths = []
            target_cols = []

            if dataset == 'all':
                # Multi-dataset training on all pre-built datasets
                click.echo("Loading all pre-built datasets for multi-dataset training...")
                datasets = [
                    ('credit_card', _generate_credit_fraud_data, "Class"),
                    ('transaction', load_sample_transactions, "is_fraud"),
                    ('insurance', _generate_insurance_fraud_data, "fraud"),
                ]
                all_dfs = []
                for name, gen_func, target_col in datasets:
                    click.echo(f"Loading {name} dataset...")
                    df = gen_func()
                    all_dfs.append(df)
                    click.echo(f"  {name}: {len(df)} rows")
                # Combine all datasets
                import pandas as pd
                df = pd.concat(all_dfs, ignore_index=True)
                input_path = config.OUTPUT_DIR / "all_datasets.csv"
                df.to_csv(input_path, index=False)
                target_col = "Class" if "Class" in df.columns else "fraud" if "fraud" in df.columns else "is_fraud"
                click.echo(f"Combined dataset: {len(df)} total rows")
                click.echo(f"Target column: {target_col}")
            elif dataset == 'credit_card':
                click.echo("Loading sample credit card fraud dataset...")
                df = _generate_credit_fraud_data()
                input_path = config.OUTPUT_DIR / "credit_card_fraud.csv"
                df.to_csv(input_path, index=False)
                target_col = "Class"
            elif dataset == 'transaction':
                click.echo("Loading sample transaction dataset...")
                df = load_sample_transactions()
                input_path = config.OUTPUT_DIR / "transactions.csv"
                df.to_csv(input_path, index=False)
                target_col = "is_fraud"
            elif dataset == 'insurance':
                click.echo("Loading sample insurance fraud dataset...")
                df = _generate_insurance_fraud_data()
                input_path = config.OUTPUT_DIR / "insurance_fraud.csv"
                df.to_csv(input_path, index=False)
                target_col = "fraud"

            click.echo(f"Dataset: {input_path}")

            if train:
                click.echo("\nTraining fraud detection model...")
                # For 'all' dataset, use multi_dataset training
                use_multi_dataset = (dataset == 'all')
                result = detector.process_fraud_detection_pipeline(
                    input_path=str(input_path),
                    target_column=target_col,
                    run_training=True,
                    threshold=threshold,
                    multi_dataset=use_multi_dataset,
                    custom_model=custom_claude_model
                )
                click.echo(f"\nTraining complete!")
                click.echo(f"Model saved to: {config.MODELS_DIR / 'fraud_detection'}")
            else:
                click.echo("\nRunning fraud detection...")
                result = detector.process_fraud_detection_pipeline(
                    input_path=str(input_path),
                    target_column=target_col,
                    run_training=False,
                    threshold=threshold,
                    custom_model=custom_claude_model
                )

            click.echo(f"\nResults:")
            click.echo(f"  Total records: {result['total_records']}")
            click.echo(f"  Fraud detected: {result['fraud_count']}")
            click.echo(f"  Fraud rate: {result['fraud_rate']:.2%}")
            click.echo(f"  Analysis time: {result['analysis_time_seconds']:.2f}s")

        elif input:
            # Custom input file
            if not target:
                click.echo("Error: --target is required for custom datasets")
                sys.exit(1)

            click.echo(f"Processing: {input}")
            click.echo(f"Target column: {target}")

            if train:
                click.echo("\nTraining fraud detection model on custom data...")
                result = detector.process_fraud_detection_pipeline(
                    input_path=str(input),
                    target_column=target,
                    run_training=True,
                    threshold=threshold,
                    custom_model=custom_claude_model
                )
            else:
                if not model:
                    click.echo("Error: --model is required for prediction on custom data")
                    sys.exit(1)
                result = detector.process_fraud_detection_pipeline(
                    input_path=str(input),
                    target_column=target,
                    run_training=False,
                    threshold=threshold,
                    custom_model=custom_claude_model
                )

            click.echo(f"\nResults:")
            click.echo(f"  Total records: {result['total_records']}")
            click.echo(f"  Fraud detected: {result['fraud_count']}")
            click.echo(f"  Fraud rate: {result['fraud_rate']:.2%}")
            click.echo(f"  Analysis time: {result['analysis_time_seconds']:.2f}s")

        else:
            click.echo("Error: Must specify --dataset or --input")
            sys.exit(1)

    except Exception as e:
        logger.exception(f"Fraud detection failed: {e}")
        sys.exit(1)


def _generate_credit_fraud_data():
    """Generate sample credit card fraud data."""
    np.random.seed(42)

    n_samples = 5000

    # Generate time
    time = np.arange(n_samples)

    # V1-V28 PCA components (simulated)
    v_features = np.random.randn(n_samples, 28)

    # Amount (highly skewed)
    amount = np.random.lognormal(3, 1.5, n_samples)

    # Class (imbalanced - 0.17% fraud)
    fraud_labels = np.random.choice([0, 1], n_samples, p=[0.9983, 0.0017])

    # Create DataFrame
    import pandas as pd
    df = pd.DataFrame(v_features, columns=[f'V{i}' for i in range(1, 29)])
    df['Time'] = time
    df['Amount'] = amount
    df['Class'] = fraud_labels

    # Make fraud amounts higher
    fraud_indices = df[df['Class'] == 1].index
    df.loc[fraud_indices, 'Amount'] *= 3

    return df


def _generate_insurance_fraud_data():
    """Generate sample insurance fraud data."""
    np.random.seed(42)

    n_samples = 3000

    import pandas as pd

    data = {
        'policy_id': [f"POL_{i:06d}" for i in range(1, n_samples + 1)],
        'age': np.random.randint(18, 80, n_samples),
        'claim_amount': np.random.lognormal(6, 1.2, n_samples),
        'num_claims': np.random.poisson(1, n_samples),
        'fraud': np.random.choice([0, 1], n_samples, p=[0.95, 0.05]),
    }

    df = pd.DataFrame(data)

    # Make fraud claims higher
    fraud_indices = df[df['fraud'] == 1].index
    df.loc[fraud_indices, 'claim_amount'] *= 2.5
    df.loc[fraud_indices, 'num_claims'] += 2

    return df


if __name__ == "__main__":
    cli()
