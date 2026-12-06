"""Per-sensor pressure maps and the strike index for one foot's frames.

Each function takes a [frame, y, x] pressure series in kPa, such as one gait
contact's frames from ``dataset.pressure(..., side=...)[start_frame:stop_frame]``
or a quiet-standing trial. Unloaded frames and cells count as zero pressure.
The PPDS 1.1.1 ``contact_maps`` and ``standing_maps`` tables store the peak and
pressure-time integral computed this way; the mean pressure follows from them.
"""

import numpy as np


def _real_scalar(value, label):
    arr = np.asanyarray(value)
    if arr.ndim != 0 or arr.dtype.kind not in "iuf" or np.ma.is_masked(arr):
        raise ValueError(label)
    scalar = float(arr)
    if not np.isfinite(scalar):
        raise ValueError(label)
    return scalar


def _frames(frames):
    arr = np.asanyarray(frames)
    if np.ma.is_masked(arr):
        raise ValueError("Pressure series cannot contain masked values")
    if isinstance(arr, np.ma.MaskedArray):
        arr = np.asarray(arr)
    if arr.ndim != 3 or not len(arr):
        raise ValueError("Expected a nonempty [frame, y, x] pressure series")
    if arr.dtype.kind not in "iuf":
        raise TypeError("Expected real numeric pressures in kPa")
    if arr.dtype.kind == "f" and not np.isfinite(arr).all():
        raise ValueError("Pressures must be finite")
    if arr.dtype.kind != "u" and (arr < 0).any():
        raise ValueError("Pressures must be nonnegative")
    return arr


def peak_pressure_map(frames):
    """Return each sensor's maximum pressure over the frames, in kPa."""
    return _frames(frames).max(axis=0)


def pressure_time_integral_map(frames, frequency_hz):
    """Return each sensor's pressure-time integral in kPa s: the frame sum divided by the sampling frequency."""
    hz = _real_scalar(frequency_hz, "Expected a positive sampling frequency in Hz")
    if hz <= 0:
        raise ValueError("Expected a positive sampling frequency in Hz")
    return _frames(frames).sum(axis=0, dtype=np.float64) / hz


def mean_pressure_map(frames):
    """Return each sensor's mean pressure in kPa over all frames, unloaded frames included.

    This equals the pressure-time integral divided by the duration of the frames.
    """
    return _frames(frames).mean(axis=0, dtype=np.float64)


SENSOR_AREA_M2 = 8.469e-3**2
STRIKE_ONSET_N = 20.0  # the onset force used for contacts.strike_index in PPDS 1.1.1


def strike_index(frames, onset_force_n=STRIKE_ONSET_N, sensor_area_m2=SENSOR_AREA_M2):
    """Return the strike index of one foot contact (after Cavanagh and Lafortune, 1980).

    The center of pressure at onset, measured along y from the posterior edge
    of the contact footprint, as a fraction of the footprint length. Onset is
    the first frame whose vertical force (summed pressure times sensor area)
    reaches onset_force_n; 0 selects the first loaded frame. The footprint spans
    the outer sensor edges of every cell loaded during the frames. Gait y
    increases in the walking direction, so 0 is the heel end and 1 the toe end.
    """
    frames = _frames(frames)
    onset_force_n = _real_scalar(onset_force_n, "Expected a nonnegative onset force in N")
    if onset_force_n < 0:
        raise ValueError("Expected a nonnegative onset force in N")
    sensor_area_m2 = _real_scalar(sensor_area_m2, "Expected a positive sensor area in m²")
    if sensor_area_m2 <= 0:
        raise ValueError("Expected a positive sensor area in m²")
    force = frames.sum(axis=(1, 2), dtype=np.float64) * 1000 * sensor_area_m2
    loaded = np.flatnonzero((force > 0) & (force >= onset_force_n))
    if not len(loaded):
        raise ValueError(f"No frame reaches the onset force of {onset_force_n} N")
    onset = frames[loaded[0]].astype(np.float64)
    rows = np.nonzero(frames.max(axis=(0, 2)))[0]
    cop_y = (onset.sum(axis=1) * np.arange(onset.shape[0])).sum() / onset.sum()
    return float((cop_y - (rows[0] - 0.5)) / (rows[-1] - rows[0] + 1))


def pressure_colormap(bad="#f4f4f4"):
    """Return the blue-to-red turbo pressure colormap with a light unloaded colour."""
    from matplotlib import colormaps
    from matplotlib.colors import ListedColormap

    # Use the blue-to-red span of turbo so low pressures remain visible on light backgrounds.
    cmap = ListedColormap(colormaps["turbo"](np.linspace(0.16, 0.92, 256)), name="pressure")
    if bad is not None:
        cmap = cmap.with_extremes(bad=bad)
    return cmap
