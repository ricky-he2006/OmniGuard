"""File utility functions."""

import shutil
from pathlib import Path
from typing import Optional


class FileUtils:
    """Utility class for file operations."""

    @staticmethod
    def ensure_dir(path: Path) -> Path:
        """Ensure directory exists, create if not."""
        path = Path(path)
        path.mkdir(parents=True, exist_ok=True)
        return path

    @staticmethod
    def copy_file(src: Path, dst: Path, overwrite: bool = False) -> bool:
        """Copy file from src to dst."""
        src, dst = Path(src), Path(dst)

        if not src.exists():
            return False

        if dst.exists() and not overwrite:
            return False

        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst)
        return True

    @staticmethod
    def get_file_size(path: Path) -> Optional[int]:
        """Get file size in bytes."""
        path = Path(path)
        if path.exists():
            return path.stat().st_size
        return None

    @staticmethod
    def safe_read(path: Path, encoding: str = "utf-8") -> Optional[str]:
        """Safely read file content."""
        try:
            return Path(path).read_text(encoding=encoding)
        except Exception:
            return None

    @staticmethod
    def safe_write(path: Path, content: str, encoding: str = "utf-8") -> bool:
        """Safely write content to file."""
        try:
            path = Path(path)
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(content, encoding=encoding)
            return True
        except Exception:
            return False