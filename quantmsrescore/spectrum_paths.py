from pathlib import Path

from ms2rescore_rs import is_supported_file_type

from quantmsrescore.logging_config import get_logger


logger = get_logger(__name__)


def infer_spectrum_path(configured_path: str | Path | None, run_name: str | None) -> Path:
    path = Path(configured_path) if configured_path else Path(".")
    is_bruker = path.suffix.lower() == ".d" or (
        any(path.glob("*ms2spectrum.bin")) and any(path.glob("*ms2spectrum.parquet"))
    )
    if path.is_dir() and not is_bruker:
        if not run_name:
            raise ValueError("A run name is required when the spectrum path is a directory.")
        path /= run_name
    elif not path.exists():
        raise ValueError(f"Configured spectrum path does not exist: {path}")
    elif run_name and path.stem != Path(run_name).stem:
        logger.warning("Using spectrum path %s for run %s.", path, run_name)
    if path.exists() and is_supported_file_type(str(path)):
        return path
    for candidate in sorted(path.parent.glob(path.name + "*")):
        if is_supported_file_type(str(candidate)):
            return candidate
    raise ValueError(f"No supported spectrum file matches {path}.")
