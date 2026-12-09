import os
import re
from pathlib import Path
from fastapi import HTTPException

ALLOWED_EXTENSIONS = {".csv", ".tsv", ".json", ".jsonl", ".txt", ".zip"}
MAX_FILE_SIZE_MB = 100

def sanitize_filename(filename: str) -> str:
    # Remove directory separators and dangerous characters
    cleaned = re.sub(r'[^a-zA-Z0-9_.-]', '_', os.path.basename(filename))
    return cleaned

def validate_safe_path(target_path: Path, base_dir: Path) -> Path:
    resolved_target = target_path.resolve()
    resolved_base = base_dir.resolve()
    try:
        resolved_target.relative_to(resolved_base)
    except ValueError:
        raise HTTPException(status_code=400, detail="Invalid path: Path traversal detected.")
    return resolved_target
