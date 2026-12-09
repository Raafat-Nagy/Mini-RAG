import re
import unicodedata
from pathlib import Path


def sanitize_filename(filename: str | None) -> str:
    """Keep a readable basename while removing path components and unsafe chars."""
    raw_name = (filename or "document").replace("\\", "/").split("/")[-1]
    suffix = Path(raw_name).suffix
    stem = raw_name[: -len(suffix)] if suffix else raw_name
    stem = unicodedata.normalize("NFKC", stem)
    stem = re.sub(r"[^\w .-]", "_", stem, flags=re.UNICODE)
    stem = re.sub(r"\s+", "_", stem).strip(" ._-") or "document"
    # Bound the user-controlled part while leaving its extension intact.
    stem = stem[:120].rstrip(" ._-") or "document"
    safe_suffix = suffix.lower() if re.fullmatch(r"\.[A-Za-z0-9]{1,10}", suffix) else ""
    return f"{stem}{safe_suffix}"
