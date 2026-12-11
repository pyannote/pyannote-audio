# MIT License
#
# Copyright (c) 2025- pyannoteAI
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in all
# copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.

"""Tests for loading models from model.safetensors"""

import json

import lightning
import pytest
import torch
from safetensors import safe_open
from safetensors.torch import save_file

from pyannote.audio import Model
from pyannote.audio.core import model as model_module
from pyannote.audio.core.model import (
    _decode_specifications,
    _encode_specifications,
    save_checkpoint_as_safetensors,
)
from pyannote.audio.core.task import Problem, Resolution, Specifications
from pyannote.audio.models.segmentation.debug import SimpleSegmentationModel
from pyannote.audio.utils.hf_hub import AssetFileName

SPECIFICATIONS = Specifications(
    problem=Problem.MONO_LABEL_CLASSIFICATION,
    resolution=Resolution.FRAME,
    duration=5.0,
    min_duration=5.0,
    warm_up=(0.0, 0.0),
    classes=["speaker#1", "speaker#2", "speaker#3"],
    powerset_max_classes=2,
    permutation_invariant=True,
)


@pytest.fixture
def checkpoint() -> dict:
    """What Lightning saves for a small segmentation model"""
    torch.manual_seed(0)
    model = SimpleSegmentationModel()
    model.specifications = SPECIFICATIONS
    model.setup()
    checkpoint = {
        "state_dict": model.state_dict(),
        "hyper_parameters": dict(model.hparams),
        "pytorch-lightning_version": lightning.__version__,
    }
    model.on_save_checkpoint(checkpoint)
    return checkpoint


def same_outputs(model: Model, other: Model) -> bool:
    model.eval()
    other.eval()
    with torch.inference_mode():
        waveforms = model.example_input_array  # random, so draw it once
        return torch.equal(model(waveforms), other(waveforms))


def test_same_model_as_pickle(checkpoint, tmp_path):
    torch.save(checkpoint, tmp_path / "pytorch_model.bin")
    save_checkpoint_as_safetensors(checkpoint, tmp_path / "model.safetensors")

    expected = Model.from_pretrained(tmp_path / "pytorch_model.bin")
    actual = Model.from_pretrained(tmp_path / "model.safetensors")

    assert type(actual) is type(expected)
    assert actual.specifications == expected.specifications
    assert dict(actual.hparams) == dict(expected.hparams)
    assert actual.state_dict().keys() == expected.state_dict().keys()
    for name, weights in expected.state_dict().items():
        assert torch.equal(actual.state_dict()[name], weights)
    assert same_outputs(actual, expected)


def test_directory_prefers_safetensors(checkpoint, tmp_path, monkeypatch):
    torch.save(checkpoint, tmp_path / "pytorch_model.bin")
    save_checkpoint_as_safetensors(checkpoint, tmp_path / "model.safetensors")

    def unpickle(*args, **kwargs):
        raise AssertionError("pytorch_model.bin should not be loaded")

    monkeypatch.setattr(model_module, "pl_load", unpickle)
    assert isinstance(Model.from_pretrained(tmp_path), SimpleSegmentationModel)


def test_directory_without_safetensors(checkpoint, tmp_path):
    torch.save(checkpoint, tmp_path / "pytorch_model.bin")
    assert isinstance(Model.from_pretrained(tmp_path), SimpleSegmentationModel)


@pytest.mark.parametrize("found", [True, False])
def test_hub_prefers_safetensors(checkpoint, tmp_path, monkeypatch, found):
    torch.save(checkpoint, tmp_path / "pytorch_model.bin")
    save_checkpoint_as_safetensors(checkpoint, tmp_path / "model.safetensors")
    requested = []

    def download(model_id, asset_file, missing_ok=False, **kwargs):
        requested.append(asset_file)
        if asset_file == AssetFileName.SafetensorsModel:
            assert missing_ok
            return str(tmp_path / "model.safetensors") if found else None
        return str(tmp_path / "pytorch_model.bin")

    monkeypatch.setattr(model_module, "download_from_hf_hub", download)
    assert isinstance(Model.from_pretrained("org/model"), SimpleSegmentationModel)
    expected = [AssetFileName.SafetensorsModel]
    if not found:
        expected.append(AssetFileName.Model)
    assert requested == expected


def test_keyword_arguments_override_hyper_parameters(checkpoint, tmp_path):
    save_checkpoint_as_safetensors(checkpoint, tmp_path / "model.safetensors")
    model = Model.from_pretrained(tmp_path / "model.safetensors", sample_rate=8000)
    assert model.hparams.sample_rate == 8000


def test_multi_task_specifications():
    other = Specifications(
        problem=Problem.REPRESENTATION, resolution=Resolution.CHUNK, duration=3.0
    )
    encoded = json.loads(json.dumps(_encode_specifications((SPECIFICATIONS, other))))
    assert _decode_specifications(encoded) == (SPECIFICATIONS, other)


def test_metadata_cannot_name_any_callable(checkpoint, tmp_path, monkeypatch):
    path = tmp_path / "model.safetensors"
    save_checkpoint_as_safetensors(checkpoint, path)
    with safe_open(str(path), framework="pt") as f:
        metadata = f.metadata()
        state_dict = {name: f.get_tensor(name) for name in f.keys()}
    pyannote = json.loads(metadata["pyannote.audio"])
    pyannote["architecture"] = {"module": "os", "class": "system"}
    metadata["pyannote.audio"] = json.dumps(pyannote)
    metadata["hyper_parameters"] = json.dumps({"command": "exit 1"})
    save_file(state_dict, str(path), metadata=metadata)

    def system(*args, **kwargs):
        raise AssertionError("os.system should not be called")

    monkeypatch.setattr("os.system", system)
    with pytest.raises(ValueError, match="not a pyannote.audio model"):
        Model.from_pretrained(path)


def test_convert_command(checkpoint, tmp_path):
    typer_testing = pytest.importorskip("typer.testing")
    from pyannote.audio.__main__ import app

    torch.save(checkpoint, tmp_path / "pytorch_model.bin")
    result = typer_testing.CliRunner().invoke(
        app,
        [
            "convert",
            str(tmp_path / "pytorch_model.bin"),
            str(tmp_path / "model.safetensors"),
        ],
    )
    assert result.exit_code == 0, result.output

    with safe_open(str(tmp_path / "model.safetensors"), framework="pt") as f:
        versions = json.loads(f.metadata()["pyannote.audio"])["versions"]
    assert versions == checkpoint["pyannote.audio"]["versions"]
    assert same_outputs(
        Model.from_pretrained(tmp_path / "model.safetensors"),
        Model.from_pretrained(tmp_path / "pytorch_model.bin"),
    )
