from pathlib import Path

EXTENSION_TO_FORMAT: dict[str, str] = {
    ".pdf": "pdf",
    ".docx": "docx",
    ".doc": "doc",
    ".html": "html",
    ".htm": "html",
    ".txt": "text",
    ".md": "markdown",
    ".markdown": "markdown",
    ".csv": "csv",
    ".json": "json",
    ".xlsx": "xlsx",
    ".xls": "xls",
}


def get_file_format(filename: str) -> str:
    """Extract format from filename extension."""
    ext = Path(filename).suffix.lower()
    format_name = EXTENSION_TO_FORMAT.get(ext)
    if not format_name:
        raise ValueError(f"Unsupported file extension: {ext}")
    return format_name
