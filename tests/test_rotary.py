import torch

from ideogram4.constants import IMAGE_POSITION_OFFSET
from ideogram4.modeling_ideogram4_6 import Ideogram4_6MRoPE


def test_autocast_preserves_float32_rotary_angles():
  rotary = Ideogram4_6MRoPE(head_dim=8, base=10_000, mrope_section=(2, 1, 1))
  positions = IMAGE_POSITION_OFFSET + torch.arange(12).reshape(2, 2, 3)
  expected = rotary(positions)

  with torch.autocast("cpu", dtype=torch.bfloat16):
    actual = rotary(positions)

  for actual_component, expected_component in zip(actual, expected):
    torch.testing.assert_close(actual_component, expected_component, rtol=0, atol=0)
