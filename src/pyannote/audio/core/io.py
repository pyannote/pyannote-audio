# MIT License
#
# Copyright (c) 2020-2025 CNRS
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

"""
# Audio IO

pyannote.audio relies on torchcodec for reading and torchaudio for resampling.

"""

import random
import warnings
from collections.abc import Mapping
from enum import StrEnum
from io import IOBase
from numbers import Integral
from pathlib import Path

import torch.nn.functional as F
import torchaudio
from pyannote.core import Segment
from torch import Tensor

try:
    from torchcodec import AudioSamples
    from torchcodec.decoders import AudioDecoder, AudioStreamMetadata, WavDecoder

    TORCHCODEC_AVAILABLE = True
except Exception as e:
    warnings.warn(
        "\ntorchcodec is not installed correctly so built-in audio decoding will fail. Solutions are:\n"
        "* use audio preloaded in-memory as a {'waveform': (channel, time) torch.Tensor, 'sample_rate': int} dictionary;\n"
        "* fix torchcodec installation. Error message was:\n\n"
        f"{e}"
    )
    TORCHCODEC_AVAILABLE = False
    AudioDecoder = None
    AudioStreamMetadata = None
    WavDecoder = None


class Channel(StrEnum):
    """Channel selection options"""

    RANDOM = "random"
    ALL = "all"
    DOWNMIX = "downmix"

    @classmethod
    def normalize(cls, channel) -> "int | Channel":
        """Normalize channel selection

        Parameters
        ----------
        channel : int, str, Channel, or None
            Zero-based channel index or channel selection option.
            Supported options are "random", "all", and "downmix".
            None defaults to "downmix".

        Returns
        -------
        channel : int or Channel
            Non-negative Python integer or Channel enum member.

        Raises
        ------
        ValueError
            If channel is not a non-negative integer, a supported option, or None.

        """
        if channel is None:
            return cls.DOWNMIX
        if isinstance(channel, Integral) and not isinstance(channel, bool):
            if channel >= 0:
                return int(channel)
        elif isinstance(channel, str):
            try:
                return cls(channel)
            except ValueError:
                pass
        raise ValueError(
            'channel must be a non-negative integer, "random", "all", or "downmix".'
        )


AudioFile = str | Path | IOBase | Mapping

AudioFileDocString = """
Audio files can be provided to the Audio class using different types:
    - a "str" or "Path" instance: "audio.wav" or Path("audio.wav")
    - a "IOBase" instance with "read" and "seek" support: open("audio.wav", "rb")
    - a "Mapping" with any of the above as "audio" key: {"audio": ...}
    - a "Mapping" with both "waveform" and "sample_rate" key:
        {"waveform": (channel, time) torch.Tensor, "sample_rate": 44100}

For last two options, an additional "channel" key can be provided as a zero-indexed
integer to load a specific channel: {"audio": "stereo.wav", "channel": 0}
or "random" to select a channel randomly on each load or crop. Use "all" to
preserve all channels in their original order. Use "downmix" (the default when
channel is omitted or None) to average all channels.
"""


def get_decoder(audio: str | Path | IOBase) -> "AudioDecoder | WavDecoder":
    """Get a torchcodec decoder for `audio`

    Uses torchcodec's WavDecoder for WAV files: it reads samples directly
    instead of going through FFmpeg, which makes opening the file and decoding
    a chunk of it much faster (the FFmpeg-based AudioDecoder gets slower as the
    file gets bigger). Paths without a ".wav" extension go straight to
    AudioDecoder. File-like objects, and ".wav" paths that WavDecoder cannot
    read (other formats, unsupported WAV encodings), fall back to AudioDecoder.

    Parameters
    ----------
    audio : str, Path or IOBase
        Path to the audio file, or file-like object.

    Returns
    -------
    decoder : AudioDecoder or WavDecoder
        Both provide `metadata`, `get_all_samples`, and `get_samples_played_in_range`.
    """

    is_file_like = isinstance(audio, IOBase)
    if WavDecoder is not None and (is_file_like or Path(audio).suffix.lower() == ".wav"):
        try:
            return WavDecoder(audio)
        except RuntimeError:
            # not a WAV file, or a WAV encoding that WavDecoder does not support
            if is_file_like:
                audio.seek(0)

    return AudioDecoder(audio)


def _get_audio_decoder(file: AudioFile) -> "AudioDecoder | WavDecoder":
    if not TORCHCODEC_AVAILABLE:
        raise RuntimeError(
            "torchcodec is not available. Cannot read audio metadata. "
            "Please install torchcodec or provide audio as a waveform dictionary: "
            "{'waveform': (channel, time) torch.Tensor, 'sample_rate': int}"
        )

    return get_decoder(file["audio"])


def get_audio_metadata(file: AudioFile) -> "AudioStreamMetadata":
    """Protocol preprocessor used to cache audio metadata

    This is useful to speed future random access to this file, e.g.
    in dataloaders using Audio.crop a lot....

    Parameters
    ----------
    file : AudioFile

    Returns
    -------
    metadata : AudioStreamMetadata
        Audio file metadata

    Raises
    ------
    RuntimeError if torchcodec is not available.
    """

    metadata = _get_audio_decoder(file).metadata

    # rewind if needed
    if isinstance(file["audio"], IOBase):
        file["audio"].seek(0)

    return metadata


class Audio:
    """Audio IO

    Parameters
    ----------
    sample_rate: int, optional
        Target sampling rate. Defaults to using native sampling rate.

    Notes
    -----
    Channel selection is controlled by the file dictionary, defaulting to "downmix".

    Usage
    -----
    >>> audio = Audio(sample_rate=16000)
    >>> waveform, sample_rate = audio({"audio": "/path/to/audio.wav"})
    >>> assert sample_rate == 16000
    >>> sample_rate = 44100
    >>> two_seconds_stereo = torch.rand(2, 2 * sample_rate)
    >>> waveform, sample_rate = audio({"waveform": two_seconds_stereo, "sample_rate": sample_rate})
    >>> assert sample_rate == 16000
    >>> assert waveform.shape[0] == 1
    """

    PRECISION = 0.001

    @staticmethod
    def power_normalize(waveform: Tensor) -> Tensor:
        """Power-normalize waveform

        Parameters
        ----------
        waveform : (..., time) Tensor
            Waveform(s)

        Returns
        -------
        waveform: (..., time) Tensor
            Power-normalized waveform(s)
        """
        rms = waveform.square().mean(dim=-1, keepdim=True).sqrt()
        return waveform / (rms + 1e-8)

    @staticmethod
    def validate_file(file: AudioFile) -> Mapping:
        """Validate file for use with the other Audio methods

        Parameter
        ---------
        file: AudioFile

        Returns
        -------
        validated_file : Mapping
            {"audio": str, "uri": str, ...}
            {"waveform": tensor, "sample_rate": int, "uri": str, ...}
            {"audio": file, "uri": "stream"} if `file` is an IOBase instance

        Raises
        ------
        ValueError if file format is not valid or file does not exist.

        """

        if isinstance(file, Mapping):
            pass

        elif isinstance(file, (str, Path)):
            file = {"audio": str(file), "uri": Path(file).stem}

        elif isinstance(file, IOBase):
            return {"audio": file, "uri": "stream"}

        else:
            raise ValueError(AudioFileDocString)

        if "waveform" in file:
            waveform: Tensor = file["waveform"]
            if len(waveform.shape) != 2 or waveform.shape[0] > waveform.shape[1]:
                raise ValueError(
                    "'waveform' must be provided as a (channel, time) torch Tensor."
                )

            sample_rate: int | None = file.get("sample_rate", None)
            if sample_rate is None:
                raise ValueError(
                    "'waveform' must be provided with their 'sample_rate'."
                )

            file.setdefault("uri", "waveform")

        elif "audio" in file:
            if isinstance(file["audio"], IOBase):
                return file

            path = Path(file["audio"])
            if not path.is_file():
                raise ValueError(f"File {path} does not exist")

            file.setdefault("uri", path.stem)

        else:
            raise ValueError(
                "Neither 'waveform' nor 'audio' is available for this file."
            )

        return file

    def __init__(self, sample_rate: int | None = None):
        super().__init__()
        self.sample_rate = sample_rate

    def select_channels_and_resample(
        self,
        waveform: Tensor,
        sample_rate: int,
        channel: int | str | Channel | None = None,
    ) -> tuple[Tensor, int]:
        """Apply the channel policy and resample

        Parameters
        ----------
        waveform : (channel, time) Tensor
            Waveform.
        sample_rate : int
            Sample rate.
        channel : int, "random", "all", or "downmix", optional
            Zero-based channel to use, "random" to select one on each call, or
            "all" to preserve every channel. "downmix" averages all channels.
            Defaults to "downmix" when omitted or None.

        Returns
        -------
        waveform : (channel, time) Tensor
            Waveform after applying the channel policy and resampling
        sample_rate : int
            New sample rate
        """

        channel = Channel.normalize(channel)
        num_channels = waveform.shape[0]
        if num_channels < 1:
            raise ValueError("Audio must contain at least one channel.")
        if channel == Channel.RANDOM:
            channel = random.randint(0, num_channels - 1)
        if isinstance(channel, int):
            if channel >= num_channels:
                raise ValueError(
                    f"Requested channel {channel}, but audio has {num_channels} channels."
                )
            waveform = waveform[channel : channel + 1]
        elif channel == Channel.DOWNMIX and num_channels > 1:
            waveform = waveform.mean(dim=0, keepdim=True)

        # resample
        if (self.sample_rate is not None) and (self.sample_rate != sample_rate):
            waveform = torchaudio.functional.resample(
                waveform, sample_rate, self.sample_rate
            )
            sample_rate = self.sample_rate

        return waveform, sample_rate

    def get_duration(self, file: AudioFile) -> float:
        """Get audio file duration in seconds

        Parameters
        ----------
        file : AudioFile
            Audio file.

        Returns
        -------
        duration : float
            Duration in seconds.
        """

        file = self.validate_file(file)

        if "waveform" in file:
            frames = len(file["waveform"].T)
            sample_rate = file["sample_rate"]
            return frames / sample_rate

        decoder = _get_audio_decoder(file)
        metadata = decoder.metadata
        try:
            duration = metadata.duration_seconds_from_header
            if duration is not None and getattr(metadata, "codec", None) != "opus":
                return duration

            # Opus headers include pre-skip, and a container can outlast its audio.
            duration = metadata.duration_seconds
            if duration is not None:
                try:
                    tail = decoder.get_samples_played_in_range(
                        max(0.0, duration - 1), duration
                    )
                    return tail.pts_seconds + tail.duration_seconds
                except RuntimeError as error:
                    if "No audio frames were decoded" not in str(error):
                        raise
                    if isinstance(file["audio"], IOBase):
                        file["audio"].seek(0)
                    decoder = get_decoder(file["audio"])

            return decoder.get_all_samples().duration_seconds
        finally:
            if isinstance(file["audio"], IOBase):
                file["audio"].seek(0)

    def get_num_samples(self, duration: float, sample_rate: int | None = None) -> int:
        """Deterministic number of samples from duration and sample rate"""

        sample_rate = sample_rate or self.sample_rate

        if sample_rate is None:
            raise ValueError(
                "`sample_rate` must be provided to compute number of samples."
            )

        return round(duration * sample_rate)

    def __call__(self, file: AudioFile) -> tuple[Tensor, int]:
        """Obtain waveform

        Parameters
        ----------
        file : AudioFile

        Returns
        -------
        waveform : (channel, time) torch.Tensor
            Waveform
        sample_rate : int
            Sample rate

        See also
        --------
        AudioFile
        """

        file = self.validate_file(file)
        channel = file.get("channel", None)

        if "waveform" in file:
            waveform = file["waveform"]
            sample_rate = file["sample_rate"]

            return self.select_channels_and_resample(
                waveform, sample_rate, channel=channel
            )

        if not TORCHCODEC_AVAILABLE:
            raise RuntimeError(
                "torchcodec is not available. Cannot read audio file. "
                "Please install torchcodec or provide audio as a waveform dictionary: "
                "{'waveform': (channel, time) torch.Tensor, 'sample_rate': int}"
            )

        decoder = get_decoder(file["audio"])
        samples: AudioSamples = decoder.get_all_samples()

        waveform = samples.data
        sample_rate = samples.sample_rate

        # rewind if needed
        if isinstance(file["audio"], IOBase):
            file["audio"].seek(0)

        return self.select_channels_and_resample(waveform, sample_rate, channel=channel)

    def crop(
        self,
        file: AudioFile,
        segment: Segment,
        mode="raise",
    ) -> tuple[Tensor, int]:
        """Fast version of self(file).crop(segment, **kwargs)

        Parameters
        ----------
        file : AudioFile
            Audio file.
        segment : `pyannote.core.Segment`
            Temporal segment to load.
        mode : {'raise', 'pad'}, optional
            Specifies how out-of-bounds segments will behave.
            * 'raise' -- raise an error (default)
            * 'pad' -- zero pad

        Returns
        -------
        waveform : (channel, time) torch.Tensor
            Waveform
        sample_rate : int
            Sample rate

        """
        file = self.validate_file(file)
        channel = file.get("channel", None)

        # If the audio data is already loaded in memory as a waveform, crop and pad directly.
        if "waveform" in file:
            waveform = file["waveform"]
            _, num_samples = waveform.shape
            sample_rate = file["sample_rate"]
            duration = num_samples / sample_rate

            start_sample: int = self.get_num_samples(segment.start, sample_rate)
            pad_start: int = max(0, -start_sample)
            if start_sample < 0:
                if mode == "raise":
                    raise ValueError(
                        f"requested chunk with negative start time (t={segment.start:.3f}s)"
                    )

                else:
                    start_sample = 0

            end_sample: int = self.get_num_samples(segment.end, sample_rate)
            pad_end: int = max(end_sample, num_samples) - num_samples
            if end_sample > num_samples:
                if mode == "raise":
                    raise ValueError(
                        f"requested chunk with end time (t={segment.end:.3f}s) greater than "
                        f"{file.get('uri', 'in-memory')} file duration ({duration:.3f}s)."
                    )
                else:
                    end_sample = num_samples

            data = waveform[:, start_sample:end_sample]
            data = F.pad(data, (pad_start, pad_end))
            return self.select_channels_and_resample(data, sample_rate, channel=channel)

        if not TORCHCODEC_AVAILABLE:
            raise RuntimeError(
                "torchcodec is not available. Cannot crop audio file. "
                "Please install torchcodec or provide audio as a waveform dictionary: "
                "{'waveform': (channel, time) torch.Tensor, 'sample_rate': int}"
            )

        decoder = get_decoder(file["audio"])

        metadata: AudioStreamMetadata = decoder.metadata

        sample_rate = metadata.sample_rate
        duration = metadata.duration_seconds_from_header

        # convert to float to avoid issues with np.float32 rounding errors when training
        start: float = float(segment.start)
        end: float = float(segment.end)

        pad_start: int = max(0, self.get_num_samples(-start, sample_rate))
        if start < 0:
            if mode == "raise":
                raise ValueError(
                    f"requested chunk with negative start time (t={start:.3f}s)"
                )
            else:
                start = 0.0

        pad_end = 0
        if duration is not None and end > duration:
            if mode == "raise":
                raise ValueError(
                    f"requested chunk with end time (t={end:.3f}s) greater than "
                    f"{file.get('uri', 'in-memory')} file duration ({duration:.3f}s)."
                )
            else:
                pad_end = self.get_num_samples(end, sample_rate) - self.get_num_samples(
                    duration, sample_rate
                )
                end = duration

        count_samples = duration is None or getattr(metadata, "codec", None) == "opus"
        exact = count_samples and mode == "raise"
        # Rounded timestamps can hide the last frame of a crop: decode 2ms more, trim below.
        stop = end + 2 * self.PRECISION if exact else end
        samples: AudioSamples = decoder.get_samples_played_in_range(start, stop)
        data = samples.data
        sample_rate = samples.sample_rate

        # rewind if needed (not sure this is needed with torchcodec)
        if isinstance(file["audio"], IOBase):
            file["audio"].seek(0)

        expected_num_samples = self.get_num_samples(segment.duration, sample_rate)
        if exact:
            data = data[:, :expected_num_samples]
        _, actual_num_samples = data.shape
        if count_samples and mode == "pad":
            pad_end = max(0, expected_num_samples - pad_start - actual_num_samples)

        # raise if we did not get the expected number of samples (with a 1 sample tolerance,
        # unless a missing sample is the only sign of a request past the end)
        difference = pad_start + actual_num_samples + pad_end - expected_num_samples
        if abs(difference) > (0 if exact else 1):
            raise ValueError(
                f"requested chunk {segment} from {file.get('uri', 'in-memory')} file resulted in {actual_num_samples} samples "
                f"instead of the expected {expected_num_samples} samples."
            )

        if difference == 1:
            # we got one sample too many, trim the end
            data = data[:, :-1]
        elif difference == -1:
            # we got one sample too few, pad the end
            pad_end += 1

        data = F.pad(data, (pad_start, pad_end))
        return self.select_channels_and_resample(data, sample_rate, channel=channel)
