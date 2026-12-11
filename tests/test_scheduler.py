import pytest

from ideogram4.scheduler import make_step_intervals


@pytest.mark.parametrize("num_steps", [0, -1, -2])
def test_step_intervals_reject_nonpositive_steps(num_steps: int) -> None:
  with pytest.raises(ValueError, match="num_steps must be at least 1"):
    make_step_intervals(num_steps)


def test_step_intervals_include_both_endpoints() -> None:
  assert make_step_intervals(1).tolist() == [0.0, 1.0]
  assert make_step_intervals(2).tolist() == [0.0, 0.5, 1.0]
