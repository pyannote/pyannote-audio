# MIT License
#
# Copyright (c) 2024- CNRS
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

import numpy as np
import pytest
import torch
from pyannote.core import (
    Annotation,
    Segment,
    SlidingWindow,
    SlidingWindowFeature,
    Timeline,
)
from pyannote.metrics.diarization import DiarizationErrorRate

from pyannote.audio.torchmetrics.functional.audio.diarization_error_rate import (
    _der_update,
    diarization_error_rate,
)
from pyannote.audio.utils.metric import (
    DiscreteDiarizationErrorRate,
    discrete_diarization_error_rate,
)


@pytest.fixture
def target():
    chunk1 = [[0, 0], [1, 0], [1, 0], [1, 1], [1, 1], [0, 1], [0, 1]]
    chunk2 = [[0, 0], [0, 0], [1, 0], [1, 0], [1, 0], [1, 0], [0, 0]]
    return torch.tensor([chunk1, chunk2], dtype=torch.float32).transpose(2, 1)


@pytest.fixture
def prediction():
    chunk1 = [[0, 0], [1, 0], [0, 0], [1, 1], [0, 1], [1, 1], [1, 0]]
    chunk2 = [[0, 0], [0, 0], [0, 1], [0, 1], [0, 1], [1, 1], [1, 0]]
    return torch.tensor([chunk1, chunk2], dtype=torch.float32).transpose(2, 1)


def test_frame_reduction(target, prediction):
    false_alarm, missed_detection, speaker_confusion, speech_total = _der_update(
        prediction, target, reduce="frame"
    )

    torch.testing.assert_close(
        false_alarm,
        torch.Tensor(
            [[0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0], [0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 1.0]]
        ),
    )

    torch.testing.assert_close(
        missed_detection,
        torch.Tensor(
            [
                [0.0, 0.0, 1.0, 0.0, 1.0, 0.0, 0.0],
                [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            ]
        ),
    )

    torch.testing.assert_close(
        speaker_confusion,
        torch.Tensor(
            [[0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]]
        ),
    )

    torch.testing.assert_close(
        speech_total,
        torch.Tensor(
            [[0.0, 1.0, 1.0, 2.0, 2.0, 1.0, 1.0], [0.0, 0.0, 1.0, 1.0, 1.0, 1.0, 0.0]]
        ),
    )


def test_chunk_reduction(target, prediction):
    false_alarm, missed_detection, speaker_confusion, speech_total = _der_update(
        prediction, target, reduce="chunk"
    )

    torch.testing.assert_close(
        false_alarm,
        torch.Tensor([1.0, 2.0]),
    )

    torch.testing.assert_close(
        missed_detection,
        torch.Tensor([2.0, 0.0]),
    )

    torch.testing.assert_close(
        speaker_confusion,
        torch.Tensor([1.0, 0.0]),
    )

    torch.testing.assert_close(
        speech_total,
        torch.Tensor([8.0, 4.0]),
    )


def test_batch_reduction(target, prediction):
    false_alarm, missed_detection, speaker_confusion, speech_total = _der_update(
        prediction, target, reduce="batch"
    )
    torch.testing.assert_close(false_alarm.item(), 3.0)
    torch.testing.assert_close(missed_detection.item(), 2.0)
    torch.testing.assert_close(speaker_confusion.item(), 1.0)
    torch.testing.assert_close(speech_total.item(), 12.0)


def test_batch_der(target, prediction):
    der = diarization_error_rate(prediction, target, reduce="batch")
    torch.testing.assert_close(der.item(), (3.0 + 2.0 + 1.0) / 12.0)


def test_batch_der_with_components(target, prediction):
    (
        der,
        (
            false_alarm,
            missed_detection,
            speaker_confusion,
            speech_total,
        ),
    ) = diarization_error_rate(
        prediction, target, reduce="batch", return_components=True
    )
    torch.testing.assert_close(der.item(), (3.0 + 2.0 + 1.0) / 12.0)
    torch.testing.assert_close(false_alarm.item(), 3.0)
    torch.testing.assert_close(missed_detection.item(), 2.0)
    torch.testing.assert_close(speaker_confusion.item(), 1.0)
    torch.testing.assert_close(speech_total.item(), 12.0)


def test_chunk_der(target, prediction):
    der = diarization_error_rate(prediction, target, reduce="chunk")
    torch.testing.assert_close(der, torch.Tensor([4.0 / 8.0, 2.0 / 4.0]))


@pytest.mark.parametrize(
    "num_frames",
    [
        pytest.param(1_000, id="short"),
        pytest.param(65_000, id="just-below-float16-max"),
        pytest.param(70_000, id="just-above-float16-max"),
        pytest.param(450_000, id="two-hours"),
    ],
)
def test_discrete_der_does_not_saturate(num_frames: int):
    """Frame counts have to accumulate in float64.

    reference and hypothesis are cast to float16, whose maximum is 65504. If the
    reduction stays in that dtype the total saturates to inf on any recording
    past roughly 18 minutes of one speaker, and an obviously wrong hypothesis
    scores a perfect 0.0.
    """
    num_false_alarm = 100
    reference = np.zeros((num_frames, 2))
    reference[:, 0] = 1
    hypothesis = reference.copy()
    hypothesis[:num_false_alarm, 1] = 1

    der, components = discrete_diarization_error_rate(reference, hypothesis)

    assert np.isfinite(components["total"])
    assert components["total"] == pytest.approx(num_frames)
    assert components["false alarm"] == pytest.approx(num_false_alarm)
    assert der == pytest.approx(num_false_alarm / num_frames)


@pytest.fixture
def split_speaker():
    reference = Annotation()
    reference[Segment(0, 4)] = "A"
    hypothesis = SlidingWindowFeature(
        np.eye(2)[np.arange(200) // 100], SlidingWindow(duration=0.02, step=0.02)
    )
    return reference, hypothesis


@pytest.mark.parametrize("gap", [0, 0.2, 0.5, 1, 2])
def test_discrete_der_global_mapping(split_speaker, gap):
    reference, hypothesis = split_speaker
    uem = Timeline([Segment(0, 2 - gap / 2), Segment(2 + gap / 2, 4)]).support()

    metric = DiscreteDiarizationErrorRate()
    assert metric(reference, hypothesis, uem=uem) == pytest.approx(0.5)

    consistent = SlidingWindowFeature(np.ones((200, 1)), hypothesis.sliding_window)
    assert metric(reference, consistent, uem=uem) == 0


def test_discrete_der_global_components():
    # UEM boundaries fall between frames, giving exactly two frames per region.
    grid = SlidingWindow(duration=0.5, step=1.0)
    reference = Annotation()
    reference[Segment(0, 25)] = "A"
    hypothesis = Annotation()
    frames = np.tile([0, 1], (25, 1))
    uem = Timeline()
    for start, active in zip([1, 6, 11, 16, 21], [(0,), (0,), (1,), (0, 1), ()]):
        region = Segment(start - 0.25, start + 1.75)
        uem.add(region)
        frames[start : start + 2] = 0
        for speaker in active:
            hypothesis[region, speaker] = speaker
            frames[start : start + 2, speaker] = 1

    expected = DiarizationErrorRate()(reference, hypothesis, uem=uem, detailed=True)
    actual = DiscreteDiarizationErrorRate()(
        reference, SlidingWindowFeature(frames, grid), uem=uem, detailed=True
    )
    for component in ("total", "false alarm", "missed detection", "confusion"):
        assert actual[component] * grid.step == pytest.approx(expected[component])
    assert actual["discrete diarization error rate"] == pytest.approx(
        expected["diarization error rate"]
    )


@pytest.mark.parametrize(
    "segments",
    [
        [Segment(0, 3), Segment(1, 4)],
        [Segment(0, 2), Segment(2, 4)],
        [Segment(0, 2.005), Segment(2.015, 4)],
    ],
    ids=["overlap", "adjacent", "shared-frame"],
)
def test_discrete_der_uem_counts_frames_once(split_speaker, segments):
    reference, hypothesis = split_speaker
    metric = DiscreteDiarizationErrorRate()
    expected = metric.compute_components(reference, hypothesis)
    uem = Timeline(reversed(segments))
    assert metric.compute_components(reference, hypothesis, uem=uem) == expected
    assert metric.compute_components(reference, hypothesis, uem=uem) == expected


def test_discrete_der_chunk_local_mapping():
    reference = Annotation()
    reference[Segment(0, 3)] = "A"
    hypothesis = SlidingWindowFeature(
        np.repeat(np.eye(2)[:, np.newaxis, :], 50, axis=1),
        SlidingWindow(duration=1, step=2),
    )
    uem = Timeline([Segment(0, 1), Segment(2, 3)])
    metric = DiscreteDiarizationErrorRate()
    assert metric(reference, hypothesis, uem=uem) == 0
    assert metric.compute_components(reference, hypothesis, uem=uem)["total"] == 100


def test_discrete_der_continuous_uem(split_speaker):
    reference, hypothesis = split_speaker
    metric = DiscreteDiarizationErrorRate()
    region = Segment(0.1, 2.8)
    reference_frames = reference.discretize(
        hypothesis.extent, resolution=hypothesis.sliding_window
    )
    expected = metric.compute_components(
        reference_frames.crop(region), hypothesis.crop(region)
    )
    assert (
        metric.compute_components(reference, hypothesis, uem=Timeline([region]))
        == expected
    )
    assert (
        metric(reference, hypothesis)
        == metric(reference_frames.data, hypothesis.data)
        == 0.5
    )


def test_discrete_der_uem_validation(split_speaker):
    reference, hypothesis = split_speaker
    metric = DiscreteDiarizationErrorRate()
    with pytest.raises(ValueError, match="uem.*cover"):
        metric(reference, hypothesis, uem=Timeline([Segment(0, 5)]))
    with pytest.raises(ValueError, match="uem.*numpy arrays"):
        metric(hypothesis.data, hypothesis.data, uem=Timeline([Segment(0, 4)]))
    assert metric.compute_components(reference, hypothesis, uem=Timeline()) == {
        "total": 0,
        "false alarm": 0,
        "missed detection": 0,
        "confusion": 0,
    }
