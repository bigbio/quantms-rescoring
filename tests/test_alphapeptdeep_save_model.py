"""Tests for saving the fine-tuned MS2 model."""

import pytest

from quantmsrescore.alphapeptdeep import AlphaPeptDeepAnnotator


class RecordingManager:
    """Stands in for MS2ModelManager and records what it is called with."""

    def __init__(self):
        self.saved_to = None

    def save_ms2_model(self, save_model_dir):
        self.saved_to = save_model_dir


class Annotator:
    """The only attribute _save_retrained_model reads."""

    def __init__(self, model_dir):
        self.model_dir = model_dir


def test_saves_into_the_model_dir():
    """Regression test: the call used to omit save_model_dir entirely.

    AlphaPeptDeepAnnotator.add_features called model_weights.save_ms2_model() with
    no argument, so --save_retrain_model raised
    `TypeError: save_ms2_model() missing 1 required positional argument:
    'save_model_dir'`, which the surrounding except swallowed into
    "Failed to apply AlphaPeptDeep annotation" — the features were dropped and the
    job still exited 0.
    """
    manager = RecordingManager()

    AlphaPeptDeepAnnotator._save_retrained_model(Annotator("/models"), manager)

    assert manager.saved_to == "/models"


def test_requires_a_model_directory():
    """Without --ms2_model_dir, saving is refused with a clear message."""
    manager = RecordingManager()

    with pytest.raises(ValueError, match="ms2_model_dir"):
        AlphaPeptDeepAnnotator._save_retrained_model(Annotator(None), manager)

    assert manager.saved_to is None
