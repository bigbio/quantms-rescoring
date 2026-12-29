"""Validate predictor availability before starting work or opening input files."""

from importlib.util import find_spec


PREDICTORS = {
    "deeplc": ("deeplc", "tensorflow"),
    "ms2pip": ("ms2rescore", "ms2pip"),
    "alphapeptdeep": ("peptdeep", "torch"),
}


class PredictorUnavailable(ValueError):
    pass


def require_predictors(*predictors: str) -> None:
    for predictor in sorted(set(predictors)):
        missing = [name for name in PREDICTORS[predictor] if find_spec(name) is None]
        if missing:
            raise PredictorUnavailable(
                f"{predictor} is not available in this installation (missing {', '.join(missing)}). "
                "Select a compatible rescoring image or use the full installation."
            )


def require_cuda(device: str) -> None:
    if device == "cuda":
        require_predictors("alphapeptdeep")
        import torch

        if not torch.cuda.is_available():
            raise PredictorUnavailable(
                "CUDA was requested but PyTorch cannot access an NVIDIA GPU. "
                "Use a CUDA image with GPU access, or explicitly select --device cpu."
            )
