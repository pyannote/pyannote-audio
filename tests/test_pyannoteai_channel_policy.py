import json
import sys
import wave
from io import StringIO
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
import torch
from pyannote.core import Annotation, Segment
from pyannote.database.util import load_rttm

from pyannote.audio.core.io import Audio, Channel
from pyannote.audio.pipelines.pyannoteai.local import Local
from pyannote.audio.pipelines.pyannoteai.sdk import SDK

TURNS = [
    {"start": 0.0, "end": 0.6, "speaker": "SPEAKER_00"},
    {"start": 0.4, "end": 1.0, "speaker": "SPEAKER_01"},
]
EXCLUSIVE_TURNS = TURNS[:1]


@pytest.fixture(params=["local", "sdk"])
def wrapper(request, monkeypatch):
    backend = Mock()
    if request.param == "local":
        backend.diarize.return_value = {
            "diarization": TURNS,
            "exclusive_diarization": EXCLUSIVE_TURNS,
        }
        monkeypatch.setitem(
            sys.modules,
            "pyannoteai.local",
            SimpleNamespace(Pipeline=lambda token: backend),
        )
        pipeline = Local(token="test")
        payload = backend.diarize
    else:
        backend.upload.return_value = "media://test"
        backend.diarize.return_value = "test-job"
        backend.retrieve.return_value = {
            "output": {"diarization": TURNS, "exclusiveDiarization": EXCLUSIVE_TURNS}
        }
        monkeypatch.setattr(
            "pyannote.audio.pipelines.pyannoteai.sdk.Client", lambda token: backend
        )
        pipeline = SDK(token="test")
        payload = backend.upload
    return pipeline, backend, payload


@pytest.fixture
def audio_source(tmp_path):
    waveform = torch.tensor([0.125, 0.25, 0.75]).unsqueeze(1).repeat(1, 16000)
    path = tmp_path / "channels.wav"
    with wave.open(str(path), "wb") as output:
        output.setnchannels(3)
        output.setsampwidth(2)
        output.setframerate(16000)
        output.writeframes((waveform.T.numpy() * 32768).astype("<i2").tobytes())
    return path, waveform


@pytest.mark.parametrize("source", ["path", "waveform", "preloaded"])
@pytest.mark.parametrize("channel", [None, 0, 2, Channel.DOWNMIX, Channel.RANDOM])
def test_wrappers_apply_selection(wrapper, audio_source, source, channel, monkeypatch):
    pipeline, _, payload = wrapper
    path, waveform = audio_source
    file = {"audio": path, "channel": channel}
    if source == "waveform":
        # Audio must prefer this waveform, rather than reread the path.
        file.update(audio="missing.wav", waveform=waveform, sample_rate=16000)
    monkeypatch.setattr("pyannote.audio.core.io.random.randint", lambda low, high: 2)
    pipeline(file, preload=source == "preloaded", num_speakers=2)
    processed = payload.call_args.args[0]
    expected, _ = Audio()(
        {"waveform": waveform, "sample_rate": 16000, "channel": channel}
    )
    assert set(processed) == {"waveform", "sample_rate"}
    np.testing.assert_allclose(processed["waveform"], expected.numpy())
    assert processed["sample_rate"] == 16000
    assert processed["waveform"].shape == (1, 16000)


@pytest.mark.parametrize("source", ["path", "waveform", "preloaded"])
def test_wrappers_reject_multichannel_all(wrapper, audio_source, source):
    pipeline, backend, _ = wrapper
    path, waveform = audio_source
    file = {"audio": path, "channel": Channel.ALL}
    if source == "waveform":
        file.update(waveform=waveform, sample_rate=16000)
    with pytest.raises(ValueError, match="require mono audio"):
        pipeline(file, preload=source == "preloaded")
    backend.diarize.assert_not_called()
    backend.upload.assert_not_called()


def test_wrappers_accept_all_for_mono(wrapper):
    pipeline, _, payload = wrapper
    waveform = torch.ones(1, 16000)
    pipeline({"waveform": waveform, "sample_rate": 16000, "channel": Channel.ALL})
    np.testing.assert_array_equal(
        payload.call_args.args[0]["waveform"], waveform.numpy()
    )


@pytest.mark.parametrize("source", ["path", "mapping", "waveform"])
def test_wrappers_preserve_uri(wrapper, audio_source, source):
    pipeline, _, _ = wrapper
    path, waveform = audio_source
    file, uri = {
        "path": (path, "channels"),
        "mapping": ({"audio": path, "uri": "meeting"}, "meeting"),
        "waveform": ({"waveform": waveform, "sample_rate": 16000}, "waveform"),
    }[source]
    output = pipeline(file)
    for annotation, turns in [
        (output.speaker_diarization, TURNS),
        (output.exclusive_speaker_diarization, EXCLUSIVE_TURNS),
    ]:
        assert annotation.uri == uri
        loaded = load_rttm(StringIO(annotation.to_rttm()))
        assert list(loaded) == [uri]
        assert len(loaded[uri]) == len(turns)


def test_wrappers_accept_file_object_without_uri(wrapper, audio_source):
    pipeline, _, _ = wrapper
    path, _ = audio_source
    with open(path, "rb") as audio:
        output = pipeline({"audio": audio})
    for annotation, turns in [
        (output.speaker_diarization, TURNS),
        (output.exclusive_speaker_diarization, EXCLUSIVE_TURNS),
    ]:
        assert annotation.uri is None
        assert len(annotation) == len(turns)


@pytest.mark.parametrize("source", ["path", "str", "stream"])
def test_wrappers_apply_directly(wrapper, audio_source, source):
    pipeline, _, _ = wrapper
    path, _ = audio_source
    with path.open("rb") as stream:
        file, uri = {
            "path": (path, "channels"),
            "str": (str(path), "channels"),
            "stream": (stream, "stream"),
        }[source]
        output = pipeline.apply(file)
    assert output.speaker_diarization.uri == uri
    assert output.exclusive_speaker_diarization.uri == uri


@pytest.mark.parametrize("uri", ["my meeting", "my\tmeeting", "my\nmeeting"])
def test_wrappers_keep_rttm_writable(wrapper, audio_source, uri):
    pipeline, _, _ = wrapper
    path, _ = audio_source
    file = {"audio": path, "uri": uri}
    output = pipeline(file)
    assert file["uri"] == uri
    for annotation, turns in [
        (output.speaker_diarization, TURNS),
        (output.exclusive_speaker_diarization, EXCLUSIVE_TURNS),
    ]:
        assert annotation.uri is None
        assert len(annotation.to_rttm().splitlines()) == len(turns)
    assert output.serialize() == {
        "diarization": TURNS,
        "exclusive_diarization": EXCLUSIVE_TURNS,
    }


def test_wrappers_capture_uri_before_backend(wrapper, audio_source):
    pipeline, _, payload = wrapper
    path, _ = audio_source
    file = {"audio": path, "uri": "original"}

    def process(*args, **kwargs):
        file["uri"] = "changed"
        return payload.return_value

    payload.side_effect = process
    output = pipeline.apply(file)
    assert output.speaker_diarization.uri == "original"
    assert output.exclusive_speaker_diarization.uri == "original"


@pytest.mark.parametrize("command", ["apply", "benchmark"])
def test_wrappers_write_results_with_spaces(
    wrapper, audio_source, command, tmp_path, monkeypatch
):
    pytest.importorskip("typer")
    from typer.testing import CliRunner

    from pyannote.audio import __main__ as cli

    pipeline, _, _ = wrapper
    path, _ = audio_source
    meeting = path.rename(tmp_path / "my meeting.wav")
    out = tmp_path / "out"
    out.mkdir()
    monkeypatch.setattr(cli.Pipeline, "from_pretrained", lambda *a, **kw: pipeline)
    if command == "apply":
        rttm = out / "my meeting.rttm"
        rttm.write_text("old result")
        args = [str(meeting), "--into", str(rttm)]
    else:
        protocol = "Debug.SpeakerDiarization.Debug"
        files = []
        for uri in ["a", "my meeting"]:
            reference = Annotation(uri=uri)
            reference[Segment(0, 1)] = "speaker"
            files.append({"audio": meeting, "uri": uri, "annotation": reference})
        monkeypatch.setattr(
            cli.pyannote.database.registry,
            "get_protocol",
            lambda *a, **kw: SimpleNamespace(test=lambda: iter(files)),
        )
        rttm = out / f"{protocol}.test.rttm"
        args = [protocol, str(out)]

    result = CliRunner().invoke(cli.app, [command, "mock", *args, "--device", "cpu"])
    assert result.exit_code == 0, result.exception
    lines = rttm.read_text().splitlines()
    assert len(lines) == len(TURNS) * (1 if command == "apply" else 2)
    assert lines[-1].startswith("SPEAKER <NA> ")
    saved = json.loads(rttm.with_suffix(".json").read_text())
    if command == "benchmark":
        assert list(saved) == ["a", "my meeting"]
        saved = saved["my meeting"]
    assert saved["diarization"] == TURNS
