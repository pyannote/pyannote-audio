import pickle

import numpy as np
import pytest
import torch
from lightning import Trainer
from pyannote.database import FileFinder, registry

from pyannote.audio import Model
from pyannote.audio.core.task import Problem, Resolution, Specifications
from pyannote.audio.models.segmentation import PyanNet
from pyannote.audio.tasks import SpeakerDiarization, VoiceActivityDetection


@pytest.mark.parametrize("task_cls", [VoiceActivityDetection, SpeakerDiarization])
def test_resume_pyannet(tmp_path, task_cls):
    protocol = registry.get_protocol(
        "Debug.SpeakerDiarization.Debug", preprocessors={"audio": FileFinder()}
    )

    def train(steps, checkpoint=None):
        kwargs = (
            dict(max_speakers_per_chunk=2) if task_cls is SpeakerDiarization else {}
        )
        task = task_cls(protocol, duration=1.0, batch_size=2, num_workers=0, **kwargs)
        model = PyanNet(task=task, sincnet={"stride": 10})
        trainer = Trainer(
            accelerator="cpu",
            devices=1,
            max_steps=steps,
            limit_val_batches=0,
            logger=False,
            enable_progress_bar=False,
            enable_checkpointing=False,
            enable_model_summary=False,
        )
        trainer.fit(model, ckpt_path=checkpoint)
        return trainer

    path = tmp_path / "local.ckpt"
    trainer = train(2)
    trainer.save_checkpoint(path)
    resumed = train(4, path)
    assert resumed.global_step == 4
    assert resumed.optimizers[0].state_dict()["state"][0]["step"] == 4
    for load in (PyanNet.load_from_checkpoint, Model.from_pretrained):
        assert load(path).specifications == trainer.model.specifications


def test_multitask_checkpoint(tmp_path):
    model = Model()
    model.specifications = (
        Specifications(Problem.REPRESENTATION, Resolution.CHUNK, 2.0),
        Specifications(
            Problem.MULTI_LABEL_CLASSIFICATION,
            Resolution.FRAME,
            2.0,
            classes=np.array(["A", "a"]),
            warm_up=(0.1, 0.2),
        ),
    )
    checkpoint = {}
    model.on_save_checkpoint(checkpoint)
    path = tmp_path / "multi.ckpt"
    torch.save(checkpoint, path)
    restored = Model()
    restored.on_load_checkpoint(torch.load(path, weights_only=True))
    first, second = restored.specifications
    assert first == model.specifications[0]
    assert second == Specifications(
        Problem.MULTI_LABEL_CLASSIFICATION,
        Resolution.FRAME,
        2.0,
        classes=["A", "a"],
        warm_up=(0.1, 0.2),
    )


def test_strip_legacy_checkpoint(tmp_path):
    pytest.importorskip("typer")
    from lightning import __version__
    from typer.testing import CliRunner

    from pyannote.audio.__main__ import app

    model = PyanNet()
    model.specifications = Specifications(
        Problem.BINARY_CLASSIFICATION, Resolution.FRAME, 2.0, classes=["speech"]
    )
    model.setup()
    checkpoint = {
        "state_dict": model.state_dict(),
        "pytorch-lightning_version": __version__,
    }
    model.on_save_checkpoint(checkpoint)
    checkpoint["pyannote.audio"]["specifications"] = model.specifications
    path = tmp_path / "legacy.ckpt"
    torch.save(checkpoint, path)
    assert Model.from_pretrained(path).specifications == model.specifications
    with pytest.raises(pickle.UnpicklingError):
        torch.load(path, weights_only=True)

    for name in ("stripped.ckpt", "again.ckpt"):
        target = tmp_path / name
        result = CliRunner().invoke(app, ["strip", str(path), str(target)])
        assert result.exit_code == 0, result.output
        assert (
            PyanNet.load_from_checkpoint(target).specifications == model.specifications
        )
        path = target


def test_checkpoint_still_rejects_inconsistent_durations():
    model = Model()
    checkpoint = {}
    specs = []
    for duration in (2.0, 3.0):
        model.specifications = Specifications(
            Problem.REGRESSION, Resolution.FRAME, duration
        )
        model.on_save_checkpoint(checkpoint)
        specs.append(checkpoint["pyannote.audio"]["specifications"])
    checkpoint["pyannote.audio"]["specifications"] = tuple(specs)
    with pytest.raises(ValueError, match="All tasks must share"):
        model.on_load_checkpoint(checkpoint)
