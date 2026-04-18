"""Secure script execution service with rollback capability."""

import logging
import shutil
import subprocess
import sys
import tempfile
import time
import traceback
from pathlib import Path
from typing import Optional

from src.config import config
from src.models.script_result import ExecutionResult

logger = logging.getLogger(__name__)


class Executor:
    """Safely executes generated Python scripts."""

    def __init__(self):
        self.logger = logging.getLogger(self.__class__.__name__)
        self.backup_path: Optional[Path] = None

    def execute_script(
        self,
        script: str,
        input_path: Path,
        output_path: Path,
        timeout: Optional[int] = None
    ) -> ExecutionResult:
        """
        Execute a Python script in a sandboxed environment.

        Args:
            script: Python code to execute
            input_path: Path to input data file
            output_path: Path for output data file
            timeout: Execution timeout in seconds

        Returns:
            ExecutionResult with success status and metadata
        """
        timeout = timeout or config.SQL_EXECUTION_TIMEOUT
        start_time = time.time()
        logs = []

        # Create backup
        backup_path = self._create_backup(input_path)
        if backup_path:
            logs.append(f"Created backup at {backup_path}")

        try:
            # Prepare script with input/output paths injected
            wrapped_script = self._wrap_script(script, input_path, output_path)

            # Write to temporary file
            with tempfile.NamedTemporaryFile(
                mode='w',
                suffix='.py',
                delete=False
            ) as f:
                script_path = Path(f.name)
                f.write(wrapped_script)

            logs.append(f"Script written to {script_path}")

            # Execute in subprocess with restrictions
            result = self._run_subprocess(script_path, timeout)

            logs.extend(result.get("stdout", []))
            logs.extend(result.get("stderr", []))

            execution_time = time.time() - start_time

            # Parse transformations from logs
            transformations = self._extract_transformations(logs)

            if result.get("returncode", -1) == 0:
                self.logger.info("Script executed successfully")

                # Verify output exists
                if output_path.exists():
                    return ExecutionResult(
                        success=True,
                        output_path=output_path,
                        logs=logs,
                        error_message=None,
                        execution_time=execution_time,
                        transformations_applied=transformations,
                    )
                else:
                    return ExecutionResult(
                        success=False,
                        output_path=None,
                        logs=logs,
                        error_message="Output file was not created",
                        execution_time=execution_time,
                        transformations_applied=[],
                    )
            else:
                if result.get("timed_out"):
                    error_msg = f"Script execution timed out after {timeout}s"
                    logs.append("Restored from backup due to timeout")
                else:
                    error_msg = f"Script failed with return code {result.get('returncode')}"

                self.logger.error(error_msg)

                # Restore from backup
                if backup_path:
                    self._restore_backup(backup_path, input_path)
                    if not result.get("timed_out"):
                        logs.append("Restored from backup due to failure")

                return ExecutionResult(
                    success=False,
                    output_path=None,
                    logs=logs,
                    error_message=error_msg,
                    execution_time=execution_time,
                    transformations_applied=[],
                )

        except subprocess.TimeoutExpired:
            error_msg = f"Script execution timed out after {timeout}s"
            self.logger.error(error_msg)

            # Restore from backup
            if backup_path:
                self._restore_backup(backup_path, input_path)
                logs.append("Restored from backup due to timeout")

            return ExecutionResult(
                success=False,
                output_path=None,
                logs=logs,
                error_message=error_msg,
                execution_time=time.time() - start_time,
                transformations_applied=[],
            )

        except Exception as e:
            error_msg = f"Execution failed: {str(e)}\n{traceback.format_exc()}"
            self.logger.error(error_msg)

            # Restore from backup
            if backup_path:
                self._restore_backup(backup_path, input_path)
                logs.append("Restored from backup due to error")

            return ExecutionResult(
                success=False,
                output_path=None,
                logs=logs,
                error_message=str(e),
                execution_time=time.time() - start_time,
                transformations_applied=[],
            )

        finally:
            # Cleanup
            if backup_path and backup_path.exists():
                backup_path.unlink(missing_ok=True)
            if script_path.exists():
                script_path.unlink(missing_ok=True)

    def _wrap_script(
        self,
        script: str,
        input_path: Path,
        output_path: Path
    ) -> str:
        """Wrap user script with setup and safety checks."""
        wrapper = f'''"""Generated data preprocessing script."""
import sys
import logging
from pathlib import Path

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

# Validate paths
input_path = Path(r"{input_path}")
output_path = Path(r"{output_path}")

if not input_path.exists():
    logger.error(f"Input file not found: {{input_path}}")
    sys.exit(1)

output_path.parent.mkdir(parents=True, exist_ok=True)

logger.info(f"Processing: {{input_path}} -> {{output_path}}")

# User script begins
{script}

# User script ends

logger.info("Processing complete")
'''
        return wrapper

    def _run_subprocess(
        self,
        script_path: Path,
        timeout: int
    ) -> dict:
        """Run script in isolated subprocess."""
        try:
            result = subprocess.run(
                [sys.executable, str(script_path)],
                capture_output=True,
                text=True,
                timeout=timeout,
                env=self._get_restricted_env(),
            )

            return {
                "returncode": result.returncode,
                "stdout": result.stdout.splitlines() if result.stdout else [],
                "stderr": result.stderr.splitlines() if result.stderr else [],
            }

        except subprocess.TimeoutExpired:
            return {
                "returncode": -1,
                "stdout": [],
                "stderr": [f"Timeout after {timeout}s"],
                "timed_out": True,
            }

    def _get_restricted_env(self) -> dict:
        """Get restricted environment variables."""
        import os
        env = os.environ.copy()
        # Remove potentially dangerous paths
        env.pop('PYTHONPATH', None)
        env.pop('LD_PRELOAD', None)
        return env

    def _create_backup(self, input_path: Path) -> Optional[Path]:
        """Create backup of input file."""
        try:
            backup = input_path.parent / f"{input_path.stem}_backup{input_path.suffix}"
            shutil.copy2(input_path, backup)
            self.logger.info(f"Created backup: {backup}")
            return backup
        except Exception as e:
            self.logger.warning(f"Failed to create backup: {e}")
            return None

    def _restore_backup(self, backup_path: Path, original_path: Path) -> None:
        """Restore from backup."""
        try:
            shutil.copy2(backup_path, original_path)
            self.logger.info(f"Restored from backup: {backup_path}")
        except Exception as e:
            self.logger.error(f"Failed to restore backup: {e}")

    def _extract_transformations(self, logs: list[str]) -> list[str]:
        """Extract transformation descriptions from logs."""
        transformations = []
        for log in logs:
            # Look for transformation keywords
            if any(keyword in log.lower() for keyword in [
                "dropped", "filled", "removed", "encoded",
                "standardized", "converted", "capped", "cleaned"
            ]):
                transformations.append(log)
        return transformations