"""Convert Zebris gait ASCII, PPDS trial NPZs and sparse pressure Parquet tables."""

import json
import re
from collections.abc import Mapping
from contextlib import contextmanager
from numbers import Integral
from pathlib import Path
from tempfile import TemporaryDirectory

import duckdb
import numpy as np
import pyarrow as pa
import pyarrow.dataset as pds
import pyarrow.parquet as pq
from readdata import Release

from . import _pressure_tables as tables
from .dataset import CELL_CM
from .zebris import open_zebris_trials

PRESSURE_AXES = ("frame", "y", "x")


@contextmanager
def _new_directory(destination):
    destination = Path(destination)
    if destination.exists():
        raise FileExistsError(f"Choose a new output directory: {destination}")
    destination.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=destination.parent) as temp:
        stage = Path(temp) / "output"
        stage.mkdir()
        yield stage
        stage.rename(destination)


def _key(key, *, trial):
    length = 3 if trial else 2
    if not isinstance(key, tuple) or len(key) != length:
        raise ValueError(
            "Expected (subject, condition, trial) for NPZ or (subject, condition) for ASCII"
        )
    for part in key[:2]:
        if not isinstance(part, str) or not re.fullmatch(
            r"[A-Za-z0-9][A-Za-z0-9_.-]*", part
        ):
            raise ValueError(f"Invalid subject or condition in {key!r}")
    if trial and (
        not isinstance(key[2], Integral)
        or isinstance(key[2], bool)
        or not 1 <= key[2] <= 2**32 - 1
    ):
        raise ValueError(f"Invalid trial number in {key!r}")
    return key


def _inputs(files, *, trial):
    if isinstance(files, Mapping):
        pairs = [(_key(key, trial=trial), Path(path)) for key, path in files.items()]
    else:
        suffix = ".npz" if trial else ".txt"
        if isinstance(files, (str, Path)):
            path = Path(files)
            files = sorted(path.glob("*" + suffix)) if path.is_dir() else [path]
        pairs = []
        pattern = r"(s[0-9]{3})(wc|ws|wf|rc|ss)" + (r"([0-9]{3,})\.npz" if trial else r"\.txt")
        for path in map(Path, files):
            match = re.fullmatch(pattern, path.name)
            if match is None:
                raise ValueError(
                    f"Cannot infer the trial identity from {path.name}; supply a mapping of keys to paths"
                )
            subject, condition = match.groups()[:2]
            key = (subject, condition, int(match[3])) if trial else (subject, condition)
            pairs.append((_key(key, trial=trial), path))
    if not pairs or len({key for key, _ in pairs}) != len(pairs):
        raise ValueError(
            "Provide at least one recording and a unique key for each input"
        )
    return sorted(pairs)


def _check_units(units, *, allow_kpa=False):
    text = str(units).strip().lower().replace(" ", "").replace("²", "2")
    if text.replace("^", "") == "n/cm2":
        return 10
    if allow_kpa and text == "kpa":
        return 1
    expected = "N/cm² or kPa" if allow_kpa else "N/cm²"
    raise ValueError(f"Expected pressure in {expected}, received {units!r}")


def _positive_rate(value):
    rate = np.asanyarray(value)
    if rate.ndim != 0 or rate.dtype.kind not in "iuf" or np.ma.is_masked(rate):
        return None
    hz = float(rate)
    return hz if np.isfinite(hz) and hz > 0 else None


def _npz_records(inputs, sampling_rate_hz, *, units=None):
    for key, path in inputs:
        with np.load(path, allow_pickle=False) as archive:
            if "data" not in archive:
                raise ValueError(
                    f"{path.name}: expected a prepared trial NPZ with a data array"
                )
            grid = archive["data"]
            if "pressure_units" in archive:
                scale = _check_units(archive["pressure_units"].item(), allow_kpa=True)
            elif units is not None:
                scale = _check_units(units, allow_kpa=True)
            elif grid.dtype.kind in "iu":
                raise ValueError(
                    f"{path.name}: integer pressure arrays require pressure_units in the archive "
                    "or units='kPa' / units='N/cm²'"
                )
            else:
                scale = 10
            if grid.ndim != 3:
                raise ValueError(
                    f"{path.name}: expected a three-dimensional pressure grid"
                )
            if grid.shape[:2] == tables.GRID:
                axes = ("y", "x", "frame")
                grid = np.moveaxis(grid, -1, 0)
            elif grid.shape[1:] == tables.GRID:
                axes = PRESSURE_AXES
            else:
                raise ValueError(f"{path.name}: expected a 353 by 64 pressure grid")
            if "array_axes" in archive and tuple(archive["array_axes"]) != axes:
                raise ValueError(
                    f"{path.name}: array_axes disagrees with the grid shape"
                )
            if "sampling_rate_hz" in archive:
                raw_hz = archive["sampling_rate_hz"]
            elif isinstance(sampling_rate_hz, Mapping):
                raw_hz = sampling_rate_hz.get(key)
            else:
                raw_hz = sampling_rate_hz
            hz = None if raw_hz is None else _positive_rate(raw_hz)
            if hz is None:
                raise ValueError(
                    f"{path.name}: supply a positive sampling_rate_hz for {key!r}"
                )
            yield key, grid, hz, None, scale


def _ascii_records(inputs):
    for (subject, condition), path in inputs:
        with open_zebris_trials(path, subject) as (info, trials):
            platform = info["platform"]
            _check_units(platform["units"])
            if (platform["ncols"], platform["nrows"]) != tables.GRID:
                raise ValueError(f"{path.name}: expected a 353 by 64 walkway")
            # Allow for sensor spacing rounded to 0.1 mm in a text header.
            pitch = (platform["cell_width"], platform["cell_height"])
            if not np.allclose(pitch, CELL_CM, atol=0.005, rtol=0):
                raise ValueError(
                    f"{path.name}: expected the PPDS sensor spacing of 8.469 mm"
                )
            for number, (grid, warnings, timing) in enumerate(trials, 1):
                timing["recording_frames"] = platform["nframes"]
                if warnings:
                    timing["boundary_warnings"] = [message for _, message in warnings]
                yield (subject, condition, number), grid, info["freq"], timing, 10


def _write_tables(records, destination):
    exercises = []

    def encode():
        for trial_id, (key, grid, hz, timing, scale) in enumerate(records):
            if trial_id > 65535:
                raise ValueError("Too many trials for the PPDS uint16 trial_id")
            if timing is not None:
                exercises.append({"trial_id": trial_id, **timing})
            yield tables.encode_pressure_trial(trial_id, *key, grid, hz, scale=scale)

    with _new_directory(destination) as stage:
        rows = tables._write_pressure(encode(), stage)
        indices = pa.Table.from_pylist(rows, schema=tables.TRIAL)
        pq.write_table(indices, stage / "trials.parquet", **tables.PARQUET)
        resources = {
            name: {"path": name + ".parquet"} for name in ("trials", "pressure")
        }
        manifest = {"resources": resources, "subject_columns": ["subject"]}
        if exercises:
            manifest["ascii_exercises"] = exercises
        (stage / "metadata.json").write_text(
            json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
        )
    return Path(destination)


def ascii_to_parquet(files, destination):
    """Convert gait ASCII exports to a new pressure collection and return its directory.

    Pass a path, directory, list of paths, or {(subject, condition): path}. With
    ordinary PPDS filenames (s001wc.txt) the identity comes from the filename.
    Each exercise uses its exported clock and the original notebook's trial
    cleanup; boundary warnings are recorded in metadata.json.
    """
    return _write_tables(_ascii_records(_inputs(files, trial=False)), destination)


def npz_to_parquet(files, destination, *, sampling_rate_hz=None, units=None):
    """Convert prepared trial grids to a new collection and return its directory.

    Pass a path, directory, list of paths, or {(subject, condition, trial): path}.
    Both (353, 64, frames) and (frames, 353, 64) are accepted. An embedded
    sampling_rate_hz takes precedence over the supplied rate (a number or a
    mapping from trial keys). Floating-point arrays without declared units default
    to N/cm²; integer arrays (such as uint16 kPa arrays from ``dataset.pressure``)
    require ``pressure_units`` in the archive or ``units='kPa'`` / ``'N/cm²'``.
    Input values must be representable as uint16 kPa. This converts pressure only;
    no trimming, foot assignment or rotation is applied.
    """
    return _write_tables(
        _npz_records(_inputs(files, trial=True), sampling_rate_hz, units=units),
        destination,
    )


def _declared_pressure_unit(source):
    """Read any declared pressure_unit metadata from the pressure Parquet schema."""
    units = set()
    if isinstance(source, Release) or (Path(source) / "metadata.json").is_file():
        release = source if isinstance(source, Release) else Release.local(source)
        if isinstance(release.root, Path):
            for loc in release.resource_locations("pressure"):
                meta = pq.read_schema(Path(loc)).metadata or {}
                if b"pressure_unit" in meta:
                    units.add(meta[b"pressure_unit"].decode("utf-8"))
        else:
            with release.open_resource("pressure") as stream:
                meta = pq.ParquetFile(stream).schema_arrow.metadata or {}
                if b"pressure_unit" in meta:
                    units.add(meta[b"pressure_unit"].decode("utf-8"))
    else:
        meta = pq.read_schema(Path(source) / "pressure.parquet").metadata or {}
        if b"pressure_unit" in meta:
            units.add(meta[b"pressure_unit"].decode("utf-8"))
    if len(units) > 1:
        raise ValueError(f"Inconsistent pressure_unit metadata across pressure files: {sorted(units)}")
    return next(iter(units), None)


@contextmanager
def _pressure_tables(source):
    names = ("trials", "pressure")
    if isinstance(source, Release) or (Path(source) / "metadata.json").is_file():
        release = source if isinstance(source, Release) else Release.local(source)
        with release.connect(names) as con:
            yield con
    else:
        directory = Path(source)
        with duckdb.connect() as con:
            for name in names:
                target = directory / f"{name}.parquet"
                if any(ch in str(target) for ch in "*?["):
                    if not target.is_file():
                        raise FileNotFoundError(target)
                    con.from_arrow(pds.dataset(target, format="parquet")).create_view(name)
                else:
                    con.read_parquet(str(target), hive_partitioning=False).create_view(name)
            yield con


def _nonnegative_int(value):
    return not isinstance(value, bool) and isinstance(value, Integral) and value >= 0


def parquet_to_npz(source, destination, *, trials=None):
    """Export selected (subject, condition, trial) keys, or all trials, to a new directory.

    source is a directory with trials.parquet and pressure.parquet, a local release
    directory, or a readdata.Release. Return the written paths.
    Each NPZ has the original notebook's sole data array in N/cm²,
    ordered (y, x, frame). Sampling rates remain in the source trial index.
    """
    paths = []
    with (
        _pressure_tables(source) as con,
        _new_directory(destination) as stage,
    ):
        unit = _declared_pressure_unit(source)
        if unit is not None and unit.strip().lower() != "kpa":
            raise ValueError(
                f"Unsupported pressure_unit {unit!r} in pressure table; expected canonical 'kPa'"
            )
        rows = con.execute(
            "SELECT subject, condition, trial, trial_id, n_frames, n_cells "
            "FROM trials ORDER BY trial_id"
        ).fetchall()
        index = {}
        seen_ids = set()
        for subject, condition, number, trial_id, n_frames, n_cells in rows:
            key = (subject, condition, number)
            if key in index:
                raise ValueError("Duplicate trial keys in the source index")
            if not _nonnegative_int(trial_id):
                raise ValueError(f"Invalid trial_id for {key!r}: {trial_id!r}")
            trial_id = int(trial_id)
            if trial_id in seen_ids:
                raise ValueError(f"Duplicate trial_id {trial_id} in the source index")
            seen_ids.add(trial_id)
            if not (_nonnegative_int(n_frames) and _nonnegative_int(n_cells)):
                raise ValueError(f"Invalid trial shape or cell count for {key!r}")
            index[key] = (trial_id, int(n_frames), int(n_cells))
        selected = list(index) if trials is None else list(trials)
        if not selected:
            raise ValueError("Select at least one trial")
        for key in selected:
            subject, condition, number = _key(key, trial=True)
            if key not in index:
                raise LookupError(f"Unknown pressure trial {key!r}")
            name = f"{subject}{condition}{number:03d}.npz"
            if (stage / name).exists():
                raise ValueError(f"Duplicate output filename: {name}")
            trial_id, n_frames, n_cells = index[key]
            cells = con.execute(
                "SELECT frame, y, x, value FROM pressure WHERE trial_id = ?", [trial_id]
            ).fetchnumpy()
            raw_cols = tuple(cells[col] for col in ("frame", "y", "x", "value"))
            if any(np.ma.is_masked(col) for col in raw_cols):
                raise ValueError(f"Null pressure reading for {key!r}")
            frame, y, x, values = (np.asarray(col) for col in raw_cols)
            if any(col.dtype.kind not in "iu" for col in (frame, y, x)):
                raise ValueError(f"Non-integer sensor coordinates for {key!r}")
            if (
                values.dtype.kind not in "iuf"
                or (values.dtype.kind == "f" and not np.isfinite(values).all())
                or (values.dtype.kind != "u" and (values < 0).any())
                or (values > 65535).any()
                or (values.dtype.kind == "f" and not np.array_equal(values, np.rint(values)))
            ):
                raise ValueError(
                    f"Invalid pressure value for {key!r}: expected integer kPa in 0..65535"
                )
            shape = (*tables.GRID, n_frames)
            if len(values) != n_cells:
                raise ValueError(f"Inconsistent sensor count for {key!r}")
            linear = np.ravel_multi_index((y, x, frame), shape)
            if np.unique(linear).size != n_cells:
                raise ValueError(f"Duplicate sensor coordinates for {key!r}")
            data = np.zeros(shape, dtype=np.float64)
            data.flat[linear] = values.astype(np.float64) / 10
            np.savez_compressed(stage / name, data=data)
            paths.append(Path(destination) / name)
    return paths
