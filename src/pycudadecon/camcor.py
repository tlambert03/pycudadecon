"""Flash residual pixel artifact correction."""

import numpy as np

from . import lib


def quickCamcor(imstack: np.ndarray, camparams: np.ndarray) -> np.ndarray:
    """Correct Flash residual pixel artifact on GPU."""
    if not imstack.ndim == 3:
        raise ValueError("imstack must be 3D")
    camcor_init(imstack.shape, camparams)  # type: ignore
    return camcor(imstack)


def camcor_init(rawdata_shape: tuple[int, int, int], camparams: np.ndarray) -> None:
    """Initialize camera correction on GPU.

    shape is nz/ny/nx of the concatenated stacks from a single timepoint.
    """
    nz, ny, nx = rawdata_shape
    if not np.issubdtype(camparams.dtype, np.float32):
        camparams = camparams.astype(np.float32)
    camparams = np.ascontiguousarray(camparams)
    if camparams.shape != (3, ny, nx):
        raise ValueError(
            f"camparams must have shape (3, ny, nx) = {(3, ny, nx)}, "
            f"got {camparams.shape}"
        )
    if not lib.camcor_interface_init(nx, ny, nz, camparams):
        raise RuntimeError("camcor_interface_init failed (see stderr for details)")


def camcor(imstack: np.ndarray) -> np.ndarray:
    """Perform residual pixel artifact correction on GPU."""
    if not np.issubdtype(imstack.dtype, np.uint16):
        imstack = imstack.astype(np.uint16)
    nz, ny, nx = imstack.shape
    result = np.empty_like(imstack)
    imstack = np.ascontiguousarray(imstack)
    if not lib.camcor_interface(imstack, nx, ny, nz, result):
        raise RuntimeError(
            "camcor_interface failed; was camcor_init called with this stack's "
            "shape? (see stderr for details)"
        )
    return result
