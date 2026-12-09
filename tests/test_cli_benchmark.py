# Copyright (c) 2026- pyannoteAI

from types import SimpleNamespace

import pandas as pd
import pytest
import yaml
from pyannote.core import Annotation, Segment
from typer.testing import CliRunner

from pyannote.audio import __main__ as cli


@pytest.mark.parametrize(
    "selected",
    [
        [],
        ["DiarizationCoverage"],
        ["DiarizationPurity", "DiarizationCoverage"],
        ["DiarizationRelativeSpeakerCountError"],
    ],
)
@pytest.mark.parametrize("per_file", [False, True])
def test_benchmark_configurations(tmp_path, monkeypatch, selected, per_file):
    reference = Annotation(uri="file")
    reference[Segment(0, 2)] = "speaker"
    files = [
        {"uri": "file", "annotation": reference, "annotated": reference.get_timeline()}
    ]
    loaded = []
    calls = []

    class Pipeline:
        def __init__(self, config):
            self.trial = config["params"]["trial"]
            loaded.append(self.trial)

        def to(self, device):
            return self

        def __call__(self, files):
            for file in files:
                calls.append(self.trial)
                prediction = (
                    reference.copy() if self.trial == 0 else Annotation(uri="file")
                )
                yield file, SimpleNamespace(speaker_diarization=prediction)

    pipeline = tmp_path / "pipeline.yaml"
    pipeline.write_text(
        yaml.safe_dump(
            {
                "pipeline": "mock",
                "optimization": {
                    "metrics": [
                        "DiarizationPurity",
                        "DiarizationCoverage",
                        "DiarizationRelativeSpeakerCountError",
                    ],
                    "status": {
                        "pareto_front": [
                            {
                                "trial": 0,
                                "params": {"trial": 0},
                                "values": {
                                    "DiarizationRelativeSpeakerCountError": 1.0,
                                    "DiarizationPurity": 1.0,
                                    "DiarizationCoverage": 0.5,
                                },
                            },
                            {
                                "trial": 1,
                                "params": {"trial": 1},
                                "values": {
                                    "DiarizationRelativeSpeakerCountError": 0.0,
                                    "DiarizationPurity": 0.5,
                                    "DiarizationCoverage": 1.0,
                                },
                            },
                        ]
                    },
                },
            }
        )
    )
    monkeypatch.setattr(
        cli.Pipeline, "from_pretrained", lambda config, **kw: Pipeline(config)
    )
    monkeypatch.setattr(
        cli.pyannote.database.registry,
        "get_protocol",
        lambda *a, **kw: SimpleNamespace(test=lambda: iter(files)),
    )
    monkeypatch.setattr(cli.Audio, "get_duration", lambda self, file: 2.0)
    result = CliRunner().invoke(
        cli.app,
        [
            "benchmark",
            str(pipeline),
            "Debug.SpeakerDiarization.Debug",
            str(tmp_path),
            "--device",
            "cpu",
            *[arg for name in selected for arg in ("--metric", name)],
            *(["--per-file"] if per_file else []),
        ],
    )
    assert result.exit_code == 0, (result.output, result.exception)
    expected_trials = [
        0 if name == "DiarizationPurity" else 1
        for name in selected or ["DiarizationPurity"]
    ]
    assert loaded == calls == expected_trials
    for name, trial in zip(selected or ["DiarizationPurity"], expected_trials):
        stem = "Debug.SpeakerDiarization.Debug.test"
        output_dir = tmp_path / f"OptimizedFor{name}" if selected else tmp_path
        config = yaml.safe_load((output_dir / f"{stem}.config.yaml").read_text())
        assert config["params"]["trial"] == trial
        report = pd.read_csv(output_dir / f"{stem}.csv", header=[0, 1], index_col=0)
        assert report.loc["TOTAL", ("diarization error rate", "%")] == 100.0 * trial
        assert "diarization error rate" in (output_dir / f"{stem}.txt").read_text()
        count_report = (output_dir / f"{stem}.SpeakerCount.csv").read_text()
        assert f"Average relative error = {trial:.1%}" in count_report
        assert (output_dir / f"{stem}.yml").exists()
        rttm = (
            output_dir / stem / "rttm" / "file.rttm"
            if per_file
            else output_dir / f"{stem}.rttm"
        )
        assert rttm.exists()
    if selected:
        assert {path.name for path in tmp_path.iterdir()} == {
            "pipeline.yaml",
            *(f"OptimizedFor{name}" for name in selected),
        }
    assert not list(tmp_path.rglob("*OptimizedMinDurationOff*"))


@pytest.mark.parametrize("selected", [[], ["DiarizationPurity", "DiarizationCoverage"]])
@pytest.mark.parametrize("per_file", [False, True])
def test_benchmark_without_manual_annotation(tmp_path, monkeypatch, selected, per_file):
    # protocol files have no "annotation" key, so metrics cannot be computed
    files = [{"uri": "file1"}, {"uri": "file2"}]

    class Pipeline:
        def to(self, device):
            return self

        def __call__(self, files):
            for file in files:
                prediction = Annotation(uri=file["uri"])
                prediction[Segment(0, 1)] = "speaker"
                yield file, SimpleNamespace(speaker_diarization=prediction)

    monkeypatch.setattr(cli.Pipeline, "from_pretrained", lambda *a, **kw: Pipeline())
    monkeypatch.setattr(
        cli.pyannote.database.registry,
        "get_protocol",
        lambda *a, **kw: SimpleNamespace(test=lambda: iter(files)),
    )
    monkeypatch.setattr(cli.Audio, "get_duration", lambda self, file: 2.0)
    result = CliRunner().invoke(
        cli.app,
        [
            "benchmark",
            "mock/pipeline",
            "Debug.SpeakerDiarization.Debug",
            str(tmp_path),
            "--device",
            "cpu",
            *[arg for name in selected for arg in ("--metric", name)],
            *(["--per-file"] if per_file else []),
        ],
    )
    assert result.exit_code == 0, (result.output, result.exception)
    assert "skipping metric evaluation" in result.output

    stem = "Debug.SpeakerDiarization.Debug.test"
    # every selected configuration is benchmarked, not just the first one
    output_dirs = [tmp_path / f"OptimizedFor{name}" for name in selected]
    for output_dir in output_dirs or [tmp_path]:
        # predictions and timing are saved for all files...
        if per_file:
            rttm_files = sorted((output_dir / stem / "rttm").iterdir())
            assert [path.name for path in rttm_files] == ["file1.rttm", "file2.rttm"]
        else:
            rttm = (output_dir / f"{stem}.rttm").read_text()
            assert "file1" in rttm and "file2" in rttm
        assert (output_dir / f"{stem}.yml").exists()
        # ...but metric reports are not
        assert not (output_dir / f"{stem}.csv").exists()
        assert not (output_dir / f"{stem}.SpeakerCount.csv").exists()
