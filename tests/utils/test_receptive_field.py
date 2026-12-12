import pytest

from pyannote.audio.utils.receptive_field import multi_conv_receptive_field_center


@pytest.mark.parametrize("kernels", [(3, 2), (2, 2), (3, 3), (4, 3)])
@pytest.mark.parametrize("frame", [0, 4])
def test_center_of_stacked_convolutions(kernels, frame):
    # Expand the output frame back to all contributing input indices.
    indices = [frame]
    strides, paddings, dilations = [3, 2], [1, 0], [2, 1]
    for k, s, p, d in reversed(list(zip(kernels, strides, paddings, dilations))):
        indices = [i * s - p + j * d for i in indices for j in range(k)]

    center = multi_conv_receptive_field_center(
        frame, list(kernels), strides, paddings, dilations
    )
    assert center == (min(indices) + max(indices)) // 2
