import numpy as np
import pytest
import torch
from pyannote.core import SlidingWindow, SlidingWindowFeature

from pyannote.audio import Model
from pyannote.audio.core.task import Problem, Resolution, Specifications
from pyannote.audio.pipelines import (
    MultiLabelSegmentation,
    SpeakerDiarization,
    SpeechSeparation,
    VoiceActivityDetection,
)
from pyannote.audio.utils.signal import Binarize


@pytest.mark.parametrize("start", [0.0, -1.0, 3600.0, 10_000_000.0])
@pytest.mark.parametrize("padding", [0.0, 0.01])
@pytest.mark.parametrize("frames", [9, 10, 11])
@pytest.mark.parametrize("kind", ["on", "off"])
def test_min_duration_boundary(start, padding, frames, kind):
    grid = SlidingWindow(start=start, duration=0.02, step=0.02)
    # The padded active region or gap lasts 180, 200, or 220 ms.
    length = frames + int(padding > 0) * (1 if kind == "off" else -1)
    binarize = Binarize(
        **{f"min_duration_{kind}": 0.2},
        pad_onset=padding,
        pad_offset=padding,
    )
    for index in range(1, 21):
        scores = np.zeros((50, 1))
        scores[index : index + length] = 1
        if kind == "off":
            scores = 1 - scores
        feature = SlidingWindowFeature(scores, grid)
        expected = int(frames >= 10) + int(kind == "off")
        assert len(binarize(feature)) == expected, f"start frame {index}"


@pytest.mark.parametrize("kind", ["on", "off"])
@pytest.mark.parametrize("start", [0.0, 3600.0, 10_000_000.0])
def test_min_duration_still_strict_for_shorter_regions(kind, start):
    scores = np.zeros((50, 1))
    scores[1:11] = 1
    if kind == "off":
        scores = 1 - scores
    feature = SlidingWindowFeature(
        scores, SlidingWindow(start=start, duration=0.02, step=0.02)
    )
    # Even a 100 ns difference is much larger than floating-point roundoff.
    assert len(Binarize(**{f"min_duration_{kind}": 0.2000001})(feature)) == int(
        kind == "off"
    )


def test_min_duration_after_gap_filling():
    scores = np.zeros((50, 2))
    scores[1:5, 0] = scores[6:11, 0] = 1
    scores[5:7, 1] = 1
    feature = SlidingWindowFeature(
        scores, SlidingWindow(duration=0.02, step=0.02), labels=["A", "B"]
    )
    binarize = Binarize(min_duration_off=0.04, min_duration_on=0.2)
    result = binarize(feature)
    assert result.labels() == ["A"]
    assert len(result) == 1
    assert tuple(next(result.itersegments())) == pytest.approx((0.03, 0.23))
    assert binarize(feature) == result


def test_zero_min_duration_with_overlapping_padding():
    scores = np.zeros((50, 1))
    scores[1:5] = scores[6:11] = 1
    feature = SlidingWindowFeature(scores, SlidingWindow(duration=0.02, step=0.02))
    assert len(Binarize()(feature)) == 2
    assert len(Binarize(pad_onset=0.02, pad_offset=0.02)(feature)) == 1


class FrameMeanModel(Model):
    """A small segmentation model with one score per 20 ms of waveform."""

    def __init__(self):
        super().__init__()
        self.specifications = Specifications(
            problem=Problem.MULTI_LABEL_CLASSIFICATION,
            resolution=Resolution.FRAME,
            duration=1.0,
            classes=["speech"],
        )

    def receptive_field_size(self, num_frames=1):
        return 320 * num_frames

    def receptive_field_center(self, frame=0):
        return 159.5 + 320 * frame

    def forward(self, waveforms):
        return waveforms.unfold(-1, 320, 320).mean(-1).transpose(1, 2)


@pytest.mark.parametrize("kind", ["on", "off"])
@pytest.mark.parametrize(
    "entry",
    ["vad", "multilabel_shared", "multilabel_independent", "diarization", "separation"],
)
def test_min_duration_pipeline_entry(entry, kind):
    scores = np.zeros((50, 1), dtype=np.float32)
    scores[1:11] = 1
    if kind == "off":
        scores = 1 - scores

    durations = {"min_duration_on": 0.0, "min_duration_off": 0.0}
    durations[f"min_duration_{kind}"] = 0.2
    expected = 1 if kind == "on" else 2
    feature = SlidingWindowFeature(scores, SlidingWindow(duration=0.02, step=0.02))
    if entry in ("diarization", "separation"):
        pipeline = SpeakerDiarization if entry == "diarization" else SpeechSeparation
        assert len(pipeline.to_annotation(feature, **durations)) == expected
        return

    model = FrameMeanModel()
    thresholds = {"onset": 0.5, "offset": 0.5}
    if entry == "vad":
        pipeline = VoiceActivityDetection(segmentation=model)
        pipeline.instantiate({**thresholds, **durations})
    else:
        shared = entry == "multilabel_shared"
        pipeline = MultiLabelSegmentation(segmentation=model, share_min_duration=shared)
        if shared:
            pipeline.instantiate({**durations, "thresholds": {"speech": thresholds}})
        else:
            pipeline.instantiate(
                {"thresholds": {"speech": {**thresholds, **durations}}}
            )

    waveform = torch.from_numpy(scores.T).repeat_interleave(320, dim=-1)
    assert len(pipeline({"waveform": waveform, "sample_rate": 16000})) == expected
