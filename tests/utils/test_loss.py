# SPDX-License-Identifier: MIT

import pytest
import torch
import torch.nn.functional as F

from pyannote.audio.utils.loss import binary_cross_entropy


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize("weighted", [False, True])
def test_binary_cross_entropy_target_dtype(dtype, weighted):
    prediction = torch.tensor([[[0.25], [0.75]]], dtype=dtype, requires_grad=True)
    target = torch.tensor([[0, 1]])
    weight = torch.tensor([[[1.0], [0.5]]], dtype=dtype) if weighted else None

    loss = binary_cross_entropy(prediction, target, weight=weight)
    expected = F.binary_cross_entropy(
        prediction, target.unsqueeze(-1).to(dtype), weight
    )
    torch.testing.assert_close(loss, expected)
    loss.backward()
    assert torch.isfinite(prediction.grad).all()
