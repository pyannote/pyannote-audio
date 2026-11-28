import numpy as np
from pyannote.core import Segment, SlidingWindow, SlidingWindowFeature

from pyannote.audio.utils.signal import Binarize, binarize

# frame middles are at 0.5, 1.5, 2.5, ...
FRAMES = SlidingWindow(start=0.0, duration=1.0, step=1.0)

# goes above onset, dips to 0.2 (still above offset=0.1), then drops to 0.0
SCORES = np.array([0.0, 0.9, 0.2, 0.9, 0.0])


def test_binarize_class_keeps_zero_offset():
    swf = SlidingWindowFeature(SCORES.reshape(-1, 1), FRAMES)

    # offset=0.0 is a valid threshold: once active, never switch back off
    active = Binarize(onset=0.5, offset=0.0)(swf)
    assert list(active.itersegments()) == [Segment(1.5, 4.5)]


def test_binarize_class_defaults_offset_to_onset():
    swf = SlidingWindowFeature(SCORES.reshape(-1, 1), FRAMES)

    active = Binarize(onset=0.5)(swf)
    assert list(active.itersegments()) == [Segment(1.5, 2.5), Segment(3.5, 4.5)]


def test_binarize_function_keeps_zero_offset():
    binarized = binarize(SCORES.reshape(1, -1), onset=0.5, offset=0.0)
    np.testing.assert_array_equal(binarized, [[False, True, True, True, True]])

    swf = SlidingWindowFeature(SCORES.reshape(-1, 1), FRAMES)
    binarized_swf = binarize(swf, onset=0.5, offset=0.0)
    np.testing.assert_array_equal(binarized_swf.data[:, 0], [0.0, 1.0, 1.0, 1.0, 1.0])
