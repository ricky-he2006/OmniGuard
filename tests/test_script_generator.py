"""Tests for script generator service."""

import pytest
from unittest.mock import Mock, MagicMock

import pandas as pd

from src.services.script_generator import ScriptGenerator
from src.models.dataset_info import DatasetInfo, ColumnInfo


class TestScriptGenerator:
    """Test cases for script generator."""

    @pytest.fixture
    def sample_dataset_info(self):
        """Create sample dataset info."""
        return DatasetInfo(
            columns=[
                ColumnInfo(
                    name='name',
                    inferred_type='object',
                    null_count=0,
                    null_percentage=0.0,
                    unique_count=3,
                    sample_values=['Alice', 'Bob', 'Charlie'],
                    statistics=None,
                ),
                ColumnInfo(
                    name='age',
                    inferred_type='int',
                    null_count=1,
                    null_percentage=25.0,
                    unique_count=2,
                    sample_values=[25, 30],
                    statistics={'min': 25.0, 'max': 30.0, 'mean': 27.5, 'std': 3.5},
                ),
            ],
            row_count=4,
            sample_rows=[{'name': 'Alice', 'age': 25}],
            detected_issues=['Column age has 25.0% null values'],
            recommended_transformations=['Fill nulls in age with median'],
        )

    @pytest.fixture
    def mock_llm_client(self):
        """Create a mock LLM client."""
        client = Mock()
        # Return Python code that the generator should extract
        client.generate_sql.return_value = '''```python
import pandas as pd
import logging

logger = logging.getLogger(__name__)

df = pd.read_csv(input_path)
logger.info(f"Loaded {len(df)} rows")

# Remove duplicates
df = df.drop_duplicates()
logger.info("Removed duplicates")

# Fill nulls
df = df.fillna(df.median())
logger.info("Filled nulls")

df.to_csv(output_path, index=False)
logger.info(f"Saved {len(df)} rows")
```'''
        return client

    @pytest.fixture
    def generator(self, mock_llm_client):
        """Create a script generator with mock LLM."""
        return ScriptGenerator(llm_client=mock_llm_client)

    def test_build_prompt(self, generator, sample_dataset_info):
        """Test prompt building."""
        prompt = generator.build_prompt(sample_dataset_info)

        assert isinstance(prompt, str)
        assert 'name' in prompt
        assert 'age' in prompt
        assert 'Handle missing values' in prompt

    def test_extract_script_from_markdown(self, generator):
        """Test extracting script from markdown code block."""
        response = '''```sql
SELECT * FROM input_table
WHERE age IS NOT NULL
```'''
        script = generator.extract_script(response)

        assert 'SELECT' in script
        assert 'FROM input_table' in script
        assert '```' not in script

    def test_extract_script_without_markdown(self, generator):
        """Test extracting script without markdown markers."""
        response = 'import pandas as pd\ndf = pd.read_csv(input_path)'
        script = generator.extract_script(response)

        assert 'import pandas' in script

    def test_validate_valid_sql(self, generator):
        """Test validating valid SQL code."""
        valid_sql = '''
SELECT * FROM input_table
WHERE age IS NOT NULL
'''
        assert generator.validate_script(valid_sql) is True

    def test_validate_invalid_python(self, generator):
        """Test validating invalid Python code."""
        invalid_code = 'def broken_syntax(:'
        assert generator.validate_script(invalid_code) is False

    def test_generate(self, generator, sample_dataset_info, tmp_path):
        """Test full generation flow."""
        script_path = tmp_path / "test_script.py"

        script = generator.generate(
            dataset_info=sample_dataset_info,
            save_path=script_path
        )

        assert isinstance(script, str)
        assert 'pandas' in script
        assert script_path.exists()
        assert script_path.read_text() == script

    def test_generate_without_save(self, generator, sample_dataset_info):
        """Test generation without saving."""
        script = generator.generate(dataset_info=sample_dataset_info)

        assert isinstance(script, str)
        assert 'pandas' in script

    def test_extract_import_statements(self, generator):
        """Test extracting import statements from code."""
        code = '''
import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder

df = pd.DataFrame()
'''
        script = generator.extract_script(f'```python\n{code}\n```')
        assert 'import pandas as pd' in script
        assert 'import numpy as np' in script