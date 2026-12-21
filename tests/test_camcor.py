import numpy as np
import pytest

from pycudadecon.camcor import camcor, camcor_init, quickCamcor

try:
    camcor_init((2, 2, 2), np.zeros((3, 2, 2), np.float32))
except NotImplementedError:
    pytest.skip(
        "libcudaDecon has no camcor (cudadecon <0.7.1)", allow_module_level=True
    )


def _numpy_camcor(stack, camparams):
    """Same formula as the CUDA kernel; plane 0 uses the last plane as previous."""
    a, b, offset = camparams.astype(np.float32)
    data = stack.astype(np.float32)
    prev = np.roll(data, 1, axis=0)
    val = data - offset - np.float32(0.9) * a * (1 - np.exp(-b * (prev - offset)))
    return np.clip(val, 0, 65535).astype(np.uint16)


def _make_data(shape, seed=0):
    _, ny, nx = shape
    rng = np.random.default_rng(seed)
    # parameter ranges from LLSpy's camera calibration fits
    camparams = np.stack(
        [
            rng.uniform(0, 800, (ny, nx)),  # a: plateau
            rng.uniform(0, 0.01, (ny, nx)),  # b: rate
            rng.normal(100, 5, (ny, nx)),  # offset (dark image)
        ]
    ).astype(np.float32)
    stack = rng.integers(80, 5000, shape).astype(np.uint16)
    return stack, camparams


@pytest.mark.parametrize("shape", [(1, 1, 1), (5, 17, 33), (20, 64, 128)])
def test_camcor(shape):
    stack, camparams = _make_data(shape)
    result = quickCamcor(stack, camparams)
    assert result.dtype == np.uint16
    assert result.shape == stack.shape
    # within 1 count (float rounding of exp on GPU vs numpy)
    diff = np.abs(result.astype(int) - _numpy_camcor(stack, camparams).astype(int))
    assert diff.max() <= 1


def test_camcor_reuse_init():
    shape = (8, 32, 32)
    stack, camparams = _make_data(shape)
    camcor_init(shape, camparams)
    first = camcor(stack)
    stack2, _ = _make_data(shape, seed=1)
    camcor(stack2)
    np.testing.assert_array_equal(camcor(stack), first)


def test_camcor_shape_mismatch():
    stack, camparams = _make_data((8, 32, 32))
    camcor_init(stack.shape, camparams)
    with pytest.raises(RuntimeError):
        camcor(stack[:4])
    with pytest.raises(ValueError):
        camcor_init((8, 16, 16), camparams)
