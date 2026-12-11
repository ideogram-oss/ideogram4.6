import numpy as np
import pytest

from ideogram4 import check_sizes


@pytest.mark.parametrize("dimension", [1024.0, 1024.5, "1024"])
def test_check_sizes_rejects_non_integer_dimensions(dimension):
  with pytest.raises(ValueError, match="height and width must be integers"):
    check_sizes(height=dimension, width=1024)


def test_check_sizes_accepts_integer_like_dimensions():
  width, height = check_sizes(height=np.int64(1024), width=np.int32(1536))

  assert (width, height) == (1536, 1024)
  assert type(width) is type(height) is int
