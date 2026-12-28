import math
import random
from pathlib import Path

import pytest
import torch
from pyannote.core import Segment
from torch import Tensor
from torchcodec.decoders import AudioDecoder, AudioStreamMetadata

from pyannote.audio.core.io import Audio, Channel


def test_audio_resample():
    "Audio is correctly resampled when it isn't the correct sample rate"
    test_file = "tests/data/dev00.wav"
    metadata: AudioStreamMetadata = AudioDecoder(test_file).metadata
    old_sr = metadata.sample_rate
    loader = Audio(sample_rate=old_sr // 2)
    wav, sr = loader(test_file)
    assert isinstance(wav, Tensor)
    assert sr == old_sr // 2


def test_basic_load_with_defaults():
    test_file = "tests/data/dev00.wav"
    loader = Audio()
    wav, _sr = loader(test_file)
    assert isinstance(wav, Tensor)


def test_correct_audio_channel():
    "When we specify an audio channel, it is chosen correctly"
    waveform = torch.rand(2, 16000 * 2)
    loader = Audio()
    wav, sr = loader({"waveform": waveform, "sample_rate": 16000, "channel": 1})
    assert torch.equal(wav, waveform[1:2])
    assert sr == 16000


@pytest.mark.parametrize("crop", [False, True])
@pytest.mark.parametrize("num_channels", [1, 3])
def test_random_audio_channel(monkeypatch, crop, num_channels):
    waveform = torch.arange(num_channels).float().unsqueeze(1).repeat(1, 16000)
    file = {"waveform": waveform, "sample_rate": 16000, "channel": "random"}
    loader = Audio(sample_rate=8000)
    rng = random.Random(42)
    monkeypatch.setattr("pyannote.audio.core.io.random.randint", rng.randint)
    expected_rng = random.Random(42)
    for _ in range(5):
        channel = expected_rng.randint(0, num_channels - 1)
        selected = {**file, "channel": channel}
        if crop:
            actual, sr = loader.crop(file, Segment(0.25, 0.75))
            expected, _ = loader.crop(selected, Segment(0.25, 0.75))
        else:
            actual, sr = loader(file)
            expected, _ = loader(selected)
        assert sr == 8000
        assert actual.shape[0] == 1
        torch.testing.assert_close(actual, expected)


@pytest.mark.parametrize("crop", [False, True])
@pytest.mark.parametrize("as_enum", [False, True])
@pytest.mark.parametrize("num_channels", [1, 3])
def test_all_audio_channels(crop, as_enum, num_channels):
    waveform = torch.randn(num_channels, 16000)
    file = {
        "waveform": waveform,
        "sample_rate": 16000,
        "channel": Channel.ALL if as_enum else "all",
    }
    loader = Audio(sample_rate=8000)
    if crop:
        actual, sr = loader.crop(file, Segment(0.25, 0.75))
    else:
        actual, sr = loader(file)

    # Each output channel must match independently loading and resampling that
    # channel, preserving their original order.
    expected = []
    for channel in range(num_channels):
        selected = {**file, "channel": channel}
        if crop:
            single, _ = loader.crop(selected, Segment(0.25, 0.75))
        else:
            single, _ = loader(selected)
        expected.append(single)
    assert sr == 8000
    assert actual.shape[0] == num_channels
    torch.testing.assert_close(actual, torch.cat(expected))


@pytest.mark.parametrize("crop", [False, True])
@pytest.mark.parametrize("as_enum", [False, True])
@pytest.mark.parametrize("num_channels", [1, 3])
def test_explicit_downmix(crop, as_enum, num_channels, monkeypatch):
    waveform = torch.randn(num_channels, 16000)
    file = {
        "waveform": waveform,
        "sample_rate": 16000,
        "channel": Channel.DOWNMIX if as_enum else "downmix",
    }
    averaged = {"waveform": waveform.mean(dim=0, keepdim=True), "sample_rate": 16000}
    loader = Audio(sample_rate=8000)

    def unexpected_random(*args):
        pytest.fail("Explicit downmix must not randomly select a channel")

    monkeypatch.setattr("pyannote.audio.core.io.random.randint", unexpected_random)
    if crop:
        actual, sr = loader.crop(file, Segment(0.25, 0.75))
        expected, _ = loader.crop(averaged, Segment(0.25, 0.75))
    else:
        actual, sr = loader(file)
        expected, _ = loader(averaged)
    assert sr == 8000
    assert actual.shape[0] == 1
    torch.testing.assert_close(actual, expected)


def test_can_load_with_waveform():
    "We can load a raw waveform"
    waveform = torch.rand(2, 16000 * 2)
    loader = Audio()
    wav, sr = loader({"waveform": waveform, "sample_rate": 16000})
    assert isinstance(wav, Tensor)
    assert sr == 16000


def test_can_crop():
    "Cropping works when we give a Segment"
    test_file = "tests/data/dev00.wav"
    loader = Audio()
    segment = Segment(0.2, 0.7)
    wav, sr = loader.crop(test_file, segment)
    assert wav.shape[1] / sr == 0.5


def test_can_crop_waveform():
    "Cropping works on raw waveforms"
    waveform = torch.rand(1, 16000 * 2)
    loader = Audio()
    segment = Segment(0.2, 0.7)
    wav, sr = loader.crop({"waveform": waveform, "sample_rate": 16000}, segment)
    assert isinstance(wav, Tensor)
    assert sr == 16000


def test_can_crop_waveform_up_to_its_end():
    "Cropping a raw waveform up to its very last sample does not raise"
    waveform = torch.rand(1, 16000 * 2)
    loader = Audio()
    segment = Segment(1.5, 2.0)
    wav, _sr = loader.crop({"waveform": waveform, "sample_rate": 16000}, segment)
    assert torch.equal(wav, waveform[:, 24000:])


# File Like Object Tests
def test_can_load_from_file_like():
    "Load entire wav of file like"
    loader = Audio()

    with open("tests/data/dev00.wav", "rb") as f:
        wav, sr = loader(f)

    assert isinstance(wav, Tensor)
    assert sr == 16000


def test_can_crop_from_file_like():
    "Load cropped sections from file like objects"
    loader = Audio()

    with open("tests/data/dev00.wav", "rb") as f:
        segment = Segment(0.2, 0.7)
        wav, sr = loader.crop(f, segment)

    assert isinstance(wav, Tensor)
    assert sr == 16000
    assert wav.shape[1] == 0.5 * 16000


def test_get_decoder_uses_wav_decoder_for_wav():
    from pyannote.audio.core.io import get_decoder

    assert type(get_decoder("tests/data/dev00.wav")).__name__ == "WavDecoder"


def test_get_decoder_falls_back_for_non_wav(tmp_path):
    "Non-WAV files uses the FFmpeg-based AudioDecoder"
    from torchcodec.encoders import AudioEncoder
    from pyannote.audio.core.io import get_decoder

    wav, sr = Audio()("tests/data/dev00.wav")
    flac = tmp_path / "dev00.flac"
    AudioEncoder(wav, sample_rate=sr).to_file(str(flac))
    decoder = get_decoder(str(flac))
    assert type(decoder).__name__ == "AudioDecoder"
    torch.testing.assert_close(decoder.get_all_samples().data, wav, atol=1e-4, rtol=0)


@pytest.mark.parametrize("file_like", [False, True])
def test_wav_decoder_matches_audio_decoder(monkeypatch, file_like):
    "WavDecoder (fast path) returns the same samples as the FFmpeg-based AudioDecoder"
    test_file = "tests/data/dev00.wav"
    loader = Audio()
    segment = Segment(3.21, 7.89)

    def load(path):
        audio = open(path, "rb") if file_like else path
        wav, sr = loader(audio)
        audio = open(path, "rb") if file_like else path
        chunk, _ = loader.crop(audio, segment)
        return wav, chunk, sr, loader.get_duration(path)

    fast = load(test_file)
    monkeypatch.setattr("pyannote.audio.core.io.WavDecoder", None)
    slow = load(test_file)

    torch.testing.assert_close(fast[0], slow[0])
    torch.testing.assert_close(fast[1], slow[1])
    assert fast[2] == slow[2]
    assert fast[3] == pytest.approx(slow[3])


@pytest.mark.parametrize("extension", ["opus", "webm", "mkv"])
def test_compressed_audio_duration_and_crop(tmp_path, extension):
    from torchcodec.encoders import AudioEncoder

    # Encoded WebM and Matroska files depend on the TorchCodec and FFmpeg versions.
    path = Path(f"tests/data/sine.{extension}")
    if extension == "opus":
        path = tmp_path / "clip.opus"
        waveform, sr = Audio(sample_rate=48000)("tests/data/dev00.wav")
        AudioEncoder(waveform[:, : 2 * sr], sample_rate=sr).to_file(path)

    audio = Audio()
    decoded, sr = audio(path)
    duration = decoded.shape[1] / sr
    with path.open("rb") as stream:
        assert audio.get_duration(stream) == pytest.approx(duration, abs=0.002)
        assert stream.tell() == 0
        chunk, _ = audio.crop(stream, Segment(0.5, 1.5))
        assert chunk.shape == (1, sr)
        assert stream.tell() == 0

    segment = Segment(duration - 1, duration + 0.5)
    chunk, _ = audio.crop(path, segment, mode="pad")
    assert chunk.shape == (1, round(1.5 * sr))
    assert chunk[:, : sr // 2].count_nonzero()
    assert not chunk[:, sr + sr // 1000 :].count_nonzero()
    with pytest.raises(ValueError):
        audio.crop(path, segment)


@pytest.mark.parametrize(
    "entry", ["str", "path", "stream", "mapping", "mapping_stream"]
)
@pytest.mark.parametrize("extension", ["opus", "webm", "mkv"])
def test_strict_crop_counts_decoded_samples(tmp_path, extension, entry):
    from torchcodec.encoders import AudioEncoder

    path = Path(f"tests/data/sine.{extension}")
    if extension == "opus":
        # At 8 kb/s, seeking makes the end of the file look 0.5ms later than it is.
        path = tmp_path / "clip.opus"
        waveform, sr = Audio()("tests/data/dev00.wav")
        encoder = AudioEncoder(waveform[:, :116809], sample_rate=sr)
        encoder.to_file(path, bit_rate=8000)

    audio = Audio()
    decoded, sr = audio(path)
    num_samples = decoded.shape[1]

    def crop(start, end, **kwargs):
        with path.open("rb") as stream:
            file = {
                "str": str(path),
                "path": path,
                "stream": stream,
                "mapping": {"audio": path},
                "mapping_stream": {"audio": stream},
            }[entry]
            return audio.crop(file, Segment(start, end), **kwargs)[0]

    last_ms = math.floor(1000 * num_samples / sr) / 1000
    for end in ((num_samples + 1) / sr, (num_samples + 21) / sr, last_ms + 0.001):
        with pytest.raises(ValueError):
            crop(0, end)
        assert crop(0, end, mode="pad").shape == (1, round(end * sr))

    for end in (num_samples / sr, last_ms):
        assert torch.equal(crop(0, end), decoded[:, : round(end * sr)])
        assert crop(0.5, end).shape == (1, round((end - 0.5) * sr))


def test_crop_with_millisecond_timestamps():
    path = "tests/data/sine.mkv"
    audio = Audio()
    _, sr = audio(path)
    for start in range(1000):
        segment = Segment(start / 1000, start / 1000 + 0.5)
        chunk, _ = audio.crop(path, segment)
        assert chunk.shape == (1, sr // 2)


def test_crop_with_missing_samples_raises(monkeypatch):
    get_samples = AudioDecoder.get_samples_played_in_range

    def drop_five_milliseconds(self, *args):
        samples = get_samples(self, *args)
        samples.data = samples.data[:, : -samples.sample_rate // 200]
        return samples

    monkeypatch.setattr(
        AudioDecoder, "get_samples_played_in_range", drop_five_milliseconds
    )
    with pytest.raises(ValueError):
        Audio().crop("tests/data/sine.mkv", Segment(0.5, 1.5))


def test_opus_crop_within_header_but_past_end(tmp_path):
    from torchcodec.encoders import AudioEncoder

    path = tmp_path / "clip.opus"
    sr = 48000
    AudioEncoder(torch.ones(1, sr) * 0.1, sample_rate=sr).to_file(path)
    audio = Audio()
    assert audio.get_duration(path) == 1.0
    segment = Segment(0.5, 1 + 1 / sr)
    with pytest.raises(ValueError):
        audio.crop(path, segment)
    chunk, _ = audio.crop(path, segment, mode="pad")
    assert chunk.shape == (1, sr // 2 + 1)
    assert not chunk[:, sr // 2 :].count_nonzero()


@pytest.mark.parametrize("duration", [None, 100.0])
def test_duration_without_usable_header(monkeypatch, duration):
    import pyannote.audio.core.io as io

    def get_decoder(path):
        decoder = AudioDecoder(path)
        decoder.metadata.duration_seconds_from_header = None
        decoder.metadata.duration_seconds = duration
        return decoder

    path = "tests/data/dev00.wav"
    expected = AudioDecoder(path).get_all_samples().duration_seconds
    monkeypatch.setattr(io, "get_decoder", get_decoder)
    assert Audio().get_duration(path) == expected
