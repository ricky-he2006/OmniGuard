"""Security utilities for safe execution."""

import re
from pathlib import Path
from typing import Optional, Tuple


class SecurityUtils:
    """Utility class for security-related operations."""

    ALLOWED_IMPORTS = [
        "pandas",
        "numpy",
        "sklearn.preprocessing",
        "sklearn.impute",
    ]

    @staticmethod
    def is_valid_table_name(table_name: str) -> bool:
        """
        Validate that a table name is safe (alphanumeric and underscores only).

        Args:
            table_name: Table name to validate

        Returns:
            True if valid, False otherwise
        """
        if not table_name:
            return False
        # Allow alphanumeric, underscores, and limit length
        if re.match(r'^[a-zA-Z_][a-zA-Z0-9_]*$', table_name) and len(table_name) <= 64:
            return True
        return False

    @staticmethod
    def is_valid_column_name(col_name: str) -> bool:
        """
        Validate that a column name is safe (alphanumeric, underscores, and quotes only).

        Args:
            col_name: Column name to validate

        Returns:
            True if valid, False otherwise
        """
        if not col_name:
            return False
        # Allow alphanumeric, underscores, and double quotes for quoted identifiers
        # Reject any potentially dangerous characters
        if re.match(r'^[a-zA-Z_][a-zA-Z0-9_]*$', col_name) and len(col_name) <= 64:
            return True
        # Also allow double-quoted identifiers for flexibility
        if col_name.startswith('"') and col_name.endswith('"') and len(col_name) <= 66:
            return True
        return False

    @staticmethod
    def is_safe_code(code: str) -> Tuple[bool, list[str]]:
        """
        Check if code is safe to execute.

        Args:
            code: Code to validate

        Returns:
            Tuple of (is_safe, found_issues)
        """
        issues = scan_for_dangerous_code(code)
        return len(issues) == 0, issues


FORBIDDEN_PATTERNS = [
    r'__import__\s*\(',
    r'import\s+os\s*.*?(?:system|popen|spawn)',
    r'subprocess\s*\.\s*(?:call|run|Popen)',
    r'eval\s*\(',
    r'exec\s*\(',
    r'compile\s*\(',
    r'open\s*\([^)]*["\']w',
    r'file\s*\([^)]*["\']w',
    r'rm\s+-rf',
    r'del\s+',
    r'shutil\s*\.\s*(?:rmtree|move)',
    r'pathlib\s*\.\s*Path\s*\([^)]*\.\s*(?:rmdir|unlink)',
]


def validate_path(path: Path, base_dir: Optional[Path] = None) -> bool:
    """
    Validate that a path is within allowed boundaries.

    Args:
        path: Path to validate
        base_dir: Optional base directory to constrain to

    Returns:
        True if path is valid
    """
    path = Path(path).resolve()

    if base_dir:
        base_dir = Path(base_dir).resolve()
        try:
            path.relative_to(base_dir)
            return True
        except ValueError:
            return False

    # Basic checks
    if '..' in str(path):
        return False

    return True


def sanitize_filename(filename: str) -> str:
    """
    Sanitize a filename to prevent path traversal.

    Args:
        filename: Original filename

    Returns:
        Sanitized filename
    """
    # Remove path components
    filename = Path(filename).name

    # Remove dangerous characters
    filename = re.sub(r'[<>:"|?*]', '', filename)

    # Prevent hidden files
    if filename.startswith('.'):
        filename = filename[1:]

    return filename or "unnamed"


def scan_for_dangerous_code(code: str) -> list[str]:
    """
    Scan code for potentially dangerous patterns.

    Args:
        code: Python code to scan

    Returns:
        List of found dangerous patterns
    """
    found = []
    for pattern in FORBIDDEN_PATTERNS:
        if re.search(pattern, code, re.IGNORECASE):
            found.append(pattern)
    return found

    @staticmethod
    def is_safe_import(module: str) -> bool:
        """
        Check if an import is in the allowed list.

        Args:
            module: Module name to check

        Returns:
            True if import is allowed
        """
        # Check exact match
        if module in SecurityUtils.ALLOWED_IMPORTS:
            return True

        # Check if module starts with allowed prefix
        for allowed_module in SecurityUtils.ALLOWED_IMPORTS:
            if module.startswith(allowed_module + '.'):
                return True

            return False