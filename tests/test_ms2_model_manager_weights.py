"""Tests for MS2 model discovery and saving, including safetensors weights."""

import os

import pytest

from quantmsrescore import ms2_model_manager
from quantmsrescore.ms2_model_manager import (
    SAVED_MODEL_NAME,
    SAVED_MODEL_NAME_SAFETENSORS,
    MS2ModelManager,
    find_external_ms2_model,
    supports_safetensors,
)


def touch(path, content=""):
    path.write_text(content)
    return path


def test_discovers_a_safetensors_checkpoint(tmp_path):
    """Regression test: only *ms2.pth was globbed.

    A model directory holding safetensors weights was treated as empty, so the
    constructor silently downloaded and used the pretrained archive instead of the
    model it had been given.
    """
    model = touch(tmp_path / SAVED_MODEL_NAME_SAFETENSORS, "weights")

    assert find_external_ms2_model(str(tmp_path)) == str(model)


def test_discovers_a_pytorch_checkpoint(tmp_path):
    model = touch(tmp_path / SAVED_MODEL_NAME, "weights")

    assert find_external_ms2_model(str(tmp_path)) == str(model)


def test_ignores_the_files_written_next_to_the_weights(tmp_path):
    """ModelInterface.save writes four sidecar files whose names contain ms2."""
    touch(tmp_path / SAVED_MODEL_NAME, "weights")
    for suffix in (".txt", ".model.py", ".model_const.yaml", ".param.yaml"):
        touch(tmp_path / (SAVED_MODEL_NAME + suffix), "junk")

    assert find_external_ms2_model(str(tmp_path)) == str(tmp_path / SAVED_MODEL_NAME)


def test_ignores_a_dangling_link(tmp_path):
    os.symlink(tmp_path / "gone.pth", tmp_path / SAVED_MODEL_NAME)

    assert find_external_ms2_model(str(tmp_path)) is None


def test_follows_a_link_to_a_model(tmp_path):
    """The Galaxy wrapper stages model bundles as symlinks."""
    real = touch(tmp_path / "elsewhere.pth", "weights")
    os.symlink(real, tmp_path / SAVED_MODEL_NAME)

    assert find_external_ms2_model(str(tmp_path)) == str(tmp_path / SAVED_MODEL_NAME)


def test_empty_directory_has_no_model(tmp_path):
    assert find_external_ms2_model(str(tmp_path)) is None


def test_several_models_resolve_deterministically(tmp_path):
    touch(tmp_path / SAVED_MODEL_NAME, "weights")
    touch(tmp_path / SAVED_MODEL_NAME_SAFETENSORS, "weights")

    first = find_external_ms2_model(str(tmp_path))
    second = find_external_ms2_model(str(tmp_path))

    assert first == second == str(tmp_path / SAVED_MODEL_NAME)


def test_supported_safetensors_is_reported():
    """The installed peptdeep decides, see MannLabs/alphapeptdeep#290."""
    assert isinstance(supports_safetensors(), bool)


class RecordingModel:
    def __init__(self):
        self.saved_as = None

    def save(self, filename):
        self.saved_as = filename


class Manager:
    def __init__(self):
        self.ms2_model = RecordingModel()


def test_saves_pytorch_by_default(tmp_path):
    manager = Manager()

    MS2ModelManager.save_ms2_model(manager, str(tmp_path))

    assert manager.ms2_model.saved_as == os.path.join(str(tmp_path), SAVED_MODEL_NAME)


def test_refuses_safetensors_when_unsupported(tmp_path, monkeypatch):
    """Older peptdeep saves with torch.save whatever the suffix, so a
    .safetensors name would be a PyTorch pickle in disguise."""
    monkeypatch.setattr(ms2_model_manager, "supports_safetensors", lambda: False)
    manager = Manager()

    with pytest.raises(ValueError, match="safetensors"):
        MS2ModelManager.save_ms2_model(manager, str(tmp_path), SAVED_MODEL_NAME_SAFETENSORS)

    assert manager.ms2_model.saved_as is None


def test_saves_safetensors_when_supported(tmp_path, monkeypatch):
    monkeypatch.setattr(ms2_model_manager, "supports_safetensors", lambda: True)
    manager = Manager()

    MS2ModelManager.save_ms2_model(manager, str(tmp_path), SAVED_MODEL_NAME_SAFETENSORS)

    assert manager.ms2_model.saved_as == os.path.join(
        str(tmp_path), SAVED_MODEL_NAME_SAFETENSORS
    )
