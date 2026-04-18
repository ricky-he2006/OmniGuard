"""SQL generation service with prompt engineering."""

import json
import logging
import re
from pathlib import Path
from typing import Optional

from src.config import config
from src.models.dataset_info import DatasetInfo
from src.services.llm_client import LLMClient

logger = logging.getLogger(__name__)


class ScriptGenerator:
    """Generates data preprocessing SQL scripts using LLM."""

    def __init__(self, llm_client: Optional[LLMClient] = None):
        self.logger = logging.getLogger(self.__class__.__name__)
        self.llm_client = llm_client or LLMClient()

    def build_prompt(self, dataset_info: DatasetInfo) -> str:
        """
        Build a detailed prompt for script generation.

        Args:
            dataset_info: Analyzed dataset information

        Returns:
            Formatted prompt string
        """
        # Convert dataset info to JSON for clarity
        dataset_json = json.dumps({
            "row_count": dataset_info.row_count,
            "columns": [
                {
                    "name": col.name,
                    "type": col.inferred_type,
                    "null_count": col.null_count,
                    "null_percentage": col.null_percentage,
                    "unique_count": col.unique_count,
                    "statistics": col.statistics,
                }
                for col in dataset_info.columns
            ],
            "detected_issues": dataset_info.detected_issues,
            "recommended_transformations": dataset_info.recommended_transformations,
        }, indent=2)

        prompt = f"""Generate an SQL script to clean and preprocess this dataset using PostgreSQL.

Requirements:
1. Handle missing values:
   - Use COALESCE to fill null values
   - Filter rows with excessive nulls if critical columns

2. Remove duplicate rows using window functions

3. Standardize column values:
   - Convert strings to lowercase with LOWER()
   - Trim whitespace with TRIM()
   - Normalize categorical values

4. Convert data types appropriately:
   - Use CAST() for type conversions
   - Use TRY_CAST() for safe conversions
   - Parse dates with TO_DATE() or::DATE

5. Detect and handle outliers:
   - Use window functions for IQR calculations
   - Filter or cap outlier values

6. Use CTEs (WITH clauses) for composable transformations

The output must:
- Be valid PostgreSQL SQL
- Include comments explaining each step
- Read from existing table names in the dataset
- Output to new/cleaned tables

Dataset Information:
{dataset_json}

Generate ONLY the SQL code."""

        return prompt

    def extract_script(self, llm_response: str) -> str:
        """
        Extract SQL code from LLM response.

        Args:
            llm_response: Raw LLM output

        Returns:
            Extracted SQL code

        Raises:
            ValueError: If no valid SQL code found
        """
        # Try to extract code from markdown code blocks
        patterns = [
            r'```sql\s*\n(.*?)\n```',  # ```sql ... ```
            r'```python\s*\n(.*?)\n```',  # ```python ... ```
            r'```bash\s*\n(.*?)\n```',  # ```bash ... ```
            r'```\s*\n(.*?)\n```',     # ``` ... ```
        ]

        for pattern in patterns:
            match = re.search(pattern, llm_response, re.DOTALL)
            if match:
                code = match.group(1).strip()
                self.logger.info("Extracted code from markdown block")
                return code

        # If no markdown blocks, return the whole response
        self.logger.warning("Could not extract SQL block, using raw response")
        return llm_response.strip()

    def validate_script(self, script: str) -> bool:
        """
        Validate that the extracted script is valid SQL.

        Args:
            script: SQL code to validate

        Returns:
            True if SQL looks valid (basic validation)
        """
        # Basic validation: check for common SQL keywords
        sql_keywords = ['SELECT', 'WITH', 'CREATE', 'INSERT', 'UPDATE', 'DELETE', 'FROM', 'WHERE']
        has_keyword = any(keyword in script.upper() for keyword in sql_keywords)

        if has_keyword:
            self.logger.info("SQL validation passed (contains SQL keywords)")
            return True
        else:
            self.logger.warning("SQL validation failed (no SQL keywords found)")
            return False

    def generate(
        self,
        dataset_info: DatasetInfo,
        save_path: Optional[Path] = None
    ) -> str:
        """
        Generate and optionally save a preprocessing script.

        Args:
            dataset_info: Analyzed dataset information
            save_path: Optional path to save the generated script

        Returns:
            Generated SQL script
        """
        # Build prompt
        prompt = self.build_prompt(dataset_info)
        self.logger.info("Built generation prompt")

        # Generate via LLM
        llm_response = self.llm_client.generate_sql(prompt, dataset_info)

        # Extract script
        script = self.extract_script(llm_response)

        # Validate
        if not self.validate_script(script):
            self.logger.warning("Generated script has syntax issues")

        # Save if path provided
        if save_path:
            save_path = Path(save_path)
            save_path.parent.mkdir(parents=True, exist_ok=True)
            save_path.write_text(script)
            self.logger.info(f"Script saved to {save_path}")

        return script