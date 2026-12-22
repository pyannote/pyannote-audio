# SPDX-License-Identifier: MIT

import torch
import torch.nn.functional as F

from pyannote.audio.utils.loss import binary_cross_entropy


def test_weighted_bce_ignores_zero_weight_frames():
    prediction = torch.tensor([[[0.25], [0.75], [0.5], [0.5]]])
    target = torch.tensor([[0, 1, 0, 1]])
    # Only the first two frames count, as with warm-up frames of weight 0.
    weight = torch.tensor([[[1.0], [1.0], [0.0], [0.0]]])

    loss = binary_cross_entropy(prediction, target, weight=weight)
    expected = F.binary_cross_entropy(
        prediction[:, :2], target[:, :2].unsqueeze(-1).float()
    )
    torch.testing.assert_close(loss, expected)


def test_weighted_bce_normalizes_by_weight_sum():
    prediction = torch.tensor([[[0.25], [0.75]]])
    target = torch.tensor([[0, 1]])

    # Scaling every weight by the same factor must not change the loss.
    weight = torch.tensor([[[2.0], [2.0]]])
    loss = binary_cross_entropy(prediction, target, weight=weight)
    expected = binary_cross_entropy(prediction, target)
    torch.testing.assert_close(loss, expected)
