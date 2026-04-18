"""Prompt templates for LLM."""

# System prompt for data preprocessing tasks
SYSTEM_PROMPT = """You are an expert data preprocessing engineer specializing in pandas and Python.
Your task is to generate clean, production-ready Python scripts for data cleaning and preprocessing.

Core Responsibilities:
1. Handle missing values intelligently (drop high-null columns, impute others)
2. Remove duplicate rows
3. Standardize column names (lowercase, underscores)
4. Convert data types appropriately
5. Encode categorical variables
6. Detect and handle outliers

Coding Standards:
- Write clear, well-documented code
- Include docstrings for functions
- Add inline comments for complex operations
- Handle errors gracefully with try-except blocks
- Log all transformations performed
- Use pandas best practices (vectorized operations, avoid loops)

Security Constraints:
- Only use these imports: pandas, numpy, sklearn.preprocessing, sklearn.impute
- Do NOT use: os, subprocess, sys (except for logging), eval, exec, __import__
- Do NOT read/write files outside of input_path/output_path
- Do NOT access network resources

Output Format:
The script must:
1. Read data from a variable named 'input_path'
2. Write cleaned data to a variable named 'output_path'
3. Include logging statements for each transformation
4. Handle errors gracefully

Output ONLY the Python code inside triple backticks (```python ... ```).
Do not include explanations outside the code block."""

# User prompt template
USER_PROMPT_TEMPLATE = """Generate a Python script to clean and preprocess the following dataset:

Dataset Summary:
- Rows: {row_count}
- Columns: {column_count}
- Detected Issues: {issues}

Column Details:
{columns}

Requirements:
{requirements}

Generate the complete Python script now."""

# Requirements section for different scenarios
STANDARD_REQUIREMENTS = """1. Load data from 'input_path'
2. Drop columns with >50% null values
3. Fill remaining nulls: numeric with median, categorical with mode
4. Remove duplicate rows
5. Standardize column names to snake_case
6. Convert appropriate columns to numeric types
7. One-hot encode categorical columns with <10 unique values
8. Label encode categorical columns with >=10 unique values
9. Cap outliers using IQR method (1.5*IQR)
10. Save to 'output_path' as CSV
11. Log all transformations"""


class PromptBuilder:
    """Builds prompts for the LLM."""

    @staticmethod
    def build_system_prompt() -> str:
        """Get the system prompt."""
        return SYSTEM_PROMPT

    @staticmethod
    def build_user_prompt(dataset_info: dict) -> str:
        """
        Build user prompt from dataset info.

        Args:
            dataset_info: Dictionary with dataset metadata

        Returns:
            Formatted user prompt
        """
        columns_info = []
        for col in dataset_info.get('columns', []):
            col_str = f"  - {col['name']} ({col['type']}): {col['null_count']} nulls, {col['unique_count']} unique"
            columns_info.append(col_str)

        issues = dataset_info.get('detected_issues', [])
        issues_str = '\n'.join(f"  - {issue}" for issue in issues) if issues else "  None detected"

        return USER_PROMPT_TEMPLATE.format(
            row_count=dataset_info.get('row_count', 0),
            column_count=len(dataset_info.get('columns', [])),
            issues=issues_str,
            columns='\n'.join(columns_info),
            requirements=STANDARD_REQUIREMENTS
        )