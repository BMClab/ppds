"""Read PPDS locally or over HTTP with DuckDB.

Use `use_local(directory)` for a downloaded release, `use_url(base)` for an
HTTP mirror, or `use_zenodo(record)` for a published version. By default the
reader uses PPDS_DATA when set. Otherwise it uses data/ in the source
checkout or, for a wheel installation, in the current working directory.

Pressure arrays are indexed [frame, y, x] and measured in integer kPa. Gait
is sampled at 100 Hz and quiet standing at 10 Hz. Trial lengths and frequencies
are available in trials(). SQL sessions opened by connect() support the
same logical tables as these helpers.
"""

import os
import re
import sys
import warnings
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
from readdata import Release

from .paths import local_data_dir

NROWS, NCOLS = 353, 64  # two 176-row plates joined by Zebris through an interpolated row 176
GAIT_FREQ_HZ = 100.0
STANDING_FREQ_HZ = 10.0
CELL_CM = 0.8469
STANDARD_GRAVITY = 9.80665
TABLES = ("subjects", "trials", "standing", "footprints", "contacts",
          "pressure", "pressure_features", "contact_maps", "standing_maps")
RECORD = 24544934  # PPDS 1.1.1 on Zenodo
_PUBLISHED_RECORDS = {"1.0.0": 24432612, "1.1.1": RECORD}
MAP_KINDS = ("peak", "pti", "mean")
_INT64_MIN, _INT64_MAX = -(2**63), 2**63 - 1
_INT64_COLUMNS = frozenset({
    "trial_id", "trial", "n_frames", "n_cells", "contact",
    "start_frame", "stop_frame", "frame",
    "peak_pressure", "peak_pressure_left", "peak_pressure_right",
})

_source = Release.local(local_data_dir())


def use_local(path=None):
    """Use a release directory, defaulting to PPDS_DATA or the local data/ directory."""
    global _source
    _source = Release.local(path if path is not None else local_data_dir())


def use_url(base, suffix="", flat=False):
    """Use an HTTP(S) release directory, optionally with flat names and a URL suffix."""
    global _source
    _source = Release.http(base, suffix=suffix, flat=flat)


def use_zenodo(record):
    """Use the public release in a numbered Zenodo record."""
    global _source
    _source = Release.zenodo(record)


def use_notebook(record=None, *, pressure_sample=False):
    """Select an explicit record, a local release, or the published PPDS showcase."""
    if record is not None:
        use_zenodo(record)
    elif os.environ.get("PPDS_DATA", "").strip() or (local_data_dir() / "metadata.json").is_file():
        use_local()
    elif sys.platform == "emscripten" and pressure_sample:
        import marimo as mo

        from ._browser_sample import load

        use_local(load().name)
        mo.output.append(mo.md(
            "**Browser sample:** all 164 trials for four participants "
            "(s001, s005, s055, s058). Open in molab or run locally for the full 95-participant release."
        ))
    else:
        use_zenodo(RECORD)


def location(rel):
    """Resolve a release-relative filename such as 'features/pressure_features.parquet'."""
    return _source.location(rel)


def _subject_view(con, columns):
    if "subject" not in columns or len(set(columns)) != len(columns):
        raise ValueError("subject_columns must include subject and contain unique column names")
    identifiers = ", ".join('"' + name.replace('"', '""') + '"' for name in columns)
    con.execute(f"CREATE VIEW subjects AS SELECT DISTINCT {identifiers} FROM trials")
    invalid = con.execute(
        "SELECT subject FROM subjects GROUP BY subject HAVING subject IS NULL OR count(*) > 1 LIMIT 1"
    ).fetchone()
    if invalid:
        raise ValueError(f"Missing subject ID or inconsistent participant descriptors for {invalid[0]!r}")


def _caller_scope(depth=1):
    try:
        frame = sys._getframe(depth + 1)
    except (AttributeError, ValueError):
        return {}, {}
    return frame.f_locals, frame.f_globals


def _normalize_dataframe(frame):
    """Widen unsigned integer columns to signed int64/Int64 and frequency_hz to float64/Float64."""
    for column in frame.columns:
        dtype = frame[column].dtype
        if column == "frequency_hz" and pd.api.types.is_integer_dtype(dtype):
            nullable = isinstance(dtype, pd.api.extensions.ExtensionDtype) or frame[column].isna().any()
            frame[column] = frame[column].astype("Float64" if nullable else np.float64)
        elif column in _INT64_COLUMNS and pd.api.types.is_unsigned_integer_dtype(dtype):
            nullable = isinstance(dtype, pd.api.extensions.ExtensionDtype) or frame[column].isna().any()
            frame[column] = frame[column].astype("Int64" if nullable else np.int64)
    return frame


def _participant_rows(con, query, *, local_dict=None, global_dict=None):
    _subject_view(con, _source.metadata["subject_columns"])
    frame = _normalize_dataframe(con.sql("SELECT * FROM subjects ORDER BY subject").df())
    if query is not None:
        if not isinstance(query, str):
            raise TypeError("Query must be a string")
        query = query.strip()
    if not query:
        return frame
    return frame.query(
        query,
        local_dict={} if local_dict is None else local_dict,
        global_dict={} if global_dict is None else global_dict,
    ).reset_index(drop=True)


def subjects(query=None):
    """One validated descriptor row per participant.

    ``query`` filters participant descriptor columns using a pandas query expression
    evaluated in the caller's scope (so ``@variable`` references resolve caller
    variables). Do not pass untrusted input to ``query``.
    """
    _require_resource("trials", "a trials table")
    local_dict, global_dict = _caller_scope()
    with _source.connect("trials") as con:
        return _participant_rows(con, query, local_dict=local_dict, global_dict=global_dict)


def _with_trial_keys(con, name):
    keys = con.table("trials").project("trial_id, subject, condition, trial")
    _source.table(name, connection=con).join(keys, "trial_id").create_view(name)


def _positive_int(value, label):
    if isinstance(value, np.ndarray) and value.ndim == 0:
        # Scalar indexing preserves a missing value's mask and a temporal value's dtype.
        value = value[()]
    if isinstance(value, str) and value.isascii() and value.isdecimal():
        value = int(value)
    if isinstance(value, (bool, np.timedelta64)) or not isinstance(value, (int, np.integer)) or value < 1:
        raise ValueError(f"{label} must be a positive integer")
    return int(value)


def _trial_number(value):
    return _positive_int(value, "Trial")


def _string_filter(name, value):
    if isinstance(value, str):
        return value
    if isinstance(value, (bytes, bytearray, bool, np.bool_, int, float, np.number)):
        raise TypeError(f"Invalid filter value for {name}: {value!r}")
    items = list(value)
    if any(not isinstance(item, str) for item in items):
        raise TypeError(f"Invalid filter value for {name}: {value!r}")
    return items


def _manifest_record():
    meta = _source.metadata
    doi = str(meta.get("doi") or "")
    match = re.fullmatch(r"(?:https?://doi\.org/)?10\.5281/zenodo\.([0-9]+)", doi)
    if match:
        return int(match.group(1))
    version = str(meta.get("version") or "")
    return _PUBLISHED_RECORDS.get(version)


def _missing_local_resources(name):
    if not isinstance(_source.root, Path):
        return []
    entries = _source._resource_entries(name)
    locations = _source.resource_locations(name)
    missing = []
    for entry, loc in zip(entries, locations, strict=True):
        target = Path(loc)
        if not target.is_file():
            deposit_name = entry.get("zenodo_filename", entry["path"])
            missing.append((target, deposit_name))
    return missing


def _require_resource(name, label):
    if name not in _source.metadata["resources"]:
        raise LookupError(f"This release does not contain {label}")
    missing = _missing_local_resources(name)
    if missing:
        paths = ", ".join(str(target) for target, _ in missing)
        record = _manifest_record()
        if record is not None:
            names = ", ".join(deposit for _, deposit in missing)
            raise FileNotFoundError(
                f"Missing local release file for {label}: {paths} "
                f"(download {names} from Zenodo record {record})"
            )
        raise FileNotFoundError(f"Missing local release file for {label}: {paths}")


def _side_code(side):
    if not isinstance(side, str) or side.upper() not in ("L", "R"):
        raise ValueError("Expected side 'L' or 'R'")
    return side.upper()


def _select_rows(con, name, *, order=None, **filters):
    """Apply scalar and multi-value filters in DuckDB before collecting rows."""
    clauses, values = [], []
    for column, value in filters.items():
        if value is None:
            continue
        if isinstance(value, (bool, np.bool_)):
            raise TypeError(f"Invalid filter value for {column}: {value!r}")
        if isinstance(value, (int, np.integer)):
            number = int(value)
            if not (_INT64_MIN <= number <= _INT64_MAX):
                return _normalize_dataframe(con.table(name).limit(0).df())
            clauses.append(f"{column} = ?")
            values.append(number)
        elif isinstance(value, str):
            clauses.append(f"{column} = ?")
            values.append(value)
        else:
            items = list(value)
            if any(isinstance(item, (bool, np.bool_)) for item in items):
                raise TypeError(f"Invalid filter value for {column}: {value!r}")
            filtered = []
            for item in items:
                if isinstance(item, (int, np.integer)):
                    number = int(item)
                    if _INT64_MIN <= number <= _INT64_MAX:
                        filtered.append(number)
                else:
                    filtered.append(item)
            if not filtered:
                return _normalize_dataframe(con.table(name).limit(0).df())
            clauses.append(f"{column} IN (SELECT unnest(?))")
            values.append(filtered)
    sql = f"SELECT * FROM {name}"
    if clauses:
        sql += " WHERE " + " AND ".join(clauses)
    if order:
        sql += " ORDER BY " + order
    return _normalize_dataframe(con.execute(sql, values).df())


def trials(subject=None, condition=None, query=None):
    """One row per pressure trial, including quiet standing (ss) and participant descriptors.

    ``query`` filters participant descriptor columns only (via ``subjects()``, using a
    pandas query expression evaluated in the caller's scope); use ``subject`` and
    ``condition`` to filter trial identity. Do not pass untrusted input to ``query``.
    """
    _require_resource("trials", "a trials table")
    if query is not None:
        if not isinstance(query, str):
            raise TypeError("Query must be a string")
        query = query.strip()
    if subject is not None:
        subject = _string_filter("subject", subject)
    if condition is not None:
        condition = _string_filter("condition", condition)
    local_dict, global_dict = _caller_scope()
    with _source.connect("trials") as con:
        if query:
            selected = _participant_rows(
                con, query, local_dict=local_dict, global_dict=global_dict
            ).subject
            if subject is not None:
                selected = selected[selected.isin([subject] if isinstance(subject, str) else subject)]
            subject = selected.tolist()
        return _select_rows(con, "trials", subject=subject, condition=condition, order="trial_id")


def _find_trial(con, subject, condition, trial):
    if trial > _INT64_MAX:
        return None
    return con.execute(
        "SELECT trial_id, n_frames FROM trials WHERE subject = ? AND condition = ? AND trial = ?",
        [subject, condition, trial],
    ).fetchone()


def _trial(subject, condition, trial):
    if not isinstance(subject, str) or not isinstance(condition, str):
        raise TypeError("A single trial requires subject and condition to be strings")
    number = _trial_number(trial)
    _require_resource("trials", "a trials table")
    with _source.connect("trials") as con:
        row = _find_trial(con, subject, condition, number)
    if row is None:
        raise LookupError(f"no pressure data for {subject} {condition} trial {number}")
    return row


def pressure(subject, condition, trial, *, side=None):
    """Return uint16 [frame, y, x] in kPa, optionally for just the L or R foot.

    All selections retain the full trial clock and platform grid. Unloaded cells
    are zero. Per-foot selection requires a release with side-labelled cells.
    Cast to a signed or floating dtype (e.g. ``.astype(np.int32)``) before
    subtraction or multiplication to avoid unsigned integer wraparound.
    """
    if side is not None:
        side = _side_code(side)
    trial_id, n_frames = _trial(subject, condition, trial)
    _require_resource("pressure", "a pressure table")
    with _source.connect("pressure") as con:
        sql = "SELECT frame, y, x, value FROM pressure WHERE trial_id = ?"
        params = [trial_id]
        if side is not None:
            if "side" not in con.table("pressure").columns:
                raise ValueError("This release does not contain per-sensor side labels")
            sql += " AND side = ?"
            params.append(side)
        cells = con.execute(sql, params).fetchnumpy()
    grid = np.zeros((n_frames, NROWS, NCOLS), np.uint16)
    grid[cells["frame"], cells["y"], cells["x"]] = cells["value"]
    return grid


def peak_image(subject, condition, trial):
    """Return each sensor's maximum across the trial as a uint16 [y, x] image in kPa."""
    trial_id, _ = _trial(subject, condition, trial)
    _require_resource("pressure", "a pressure table")
    with _source.connect("pressure") as con:
        cells = con.execute(
            "SELECT y, x, max(value) AS peak FROM pressure WHERE trial_id = ? GROUP BY y, x", [trial_id]
        ).fetchnumpy()
    grid = np.zeros((NROWS, NCOLS), np.uint16)
    grid[cells["y"], cells["x"]] = cells["peak"]
    return grid


def standing(subject):
    """The participant's 100-frame quiet-standing trial at 10 Hz, uint16 [frame, y, x] in kPa.

    The recording contains both feet in platform coordinates. standing(subject)[t]
    returns the pressure map at t / 10 seconds from the start of the selected segment.
    """
    return pressure(subject, "ss", 1)


def _trial_measurements(name, subject, condition, trial, order):
    if subject is not None:
        subject = _string_filter("subject", subject)
    if condition is not None:
        condition = _string_filter("condition", condition)
    if trial is not None:
        if np.isscalar(trial) or (isinstance(trial, np.ndarray) and trial.ndim == 0):
            trial = _trial_number(trial)
        else:
            trial = [_trial_number(v) for v in trial]
    _require_resource("trials", "a trials table")
    with _source.connect("trials") as con:
        _with_trial_keys(con, name)
        if (name == "pressure_features" and isinstance(subject, str)
                and isinstance(condition, str) and isinstance(trial, int)):
            # A physical trial_id predicate prunes Parquet row groups on remote reads.
            row = _find_trial(con, subject, condition, trial)
            if row is None:
                return _normalize_dataframe(con.table(name).limit(0).df())
            trial_id, _ = row
            return _select_rows(con, name, trial_id=trial_id, order=order)
        return _select_rows(con, name, subject=subject, condition=condition, trial=trial, order=order)


def pressure_features(subject=None, condition=None, trial=None):
    """Per-frame force, COP, contact area and peak pressure for both feet and each side."""
    _require_resource("pressure_features", "a pressure features table")
    return _trial_measurements("pressure_features", subject, condition, trial, "trial_id, frame")


def contacts(subject=None, condition=None, trial=None):
    """One row per gait contact, sorted by trial and chronological contact number.

    Contact numbers start at one in each trial. Zero-based start_frame is
    inclusive and stop_frame is exclusive. Quiet standing has no contact rows.
    """
    _require_resource("contacts", "a gait contacts table")
    return _trial_measurements("contacts", subject, condition, trial, "trial_id, contact")


def _map_kind(kind):
    if kind not in MAP_KINDS:
        raise ValueError(f"Expected kind 'peak', 'pti' or 'mean', not {kind!r}")
    return kind


def _map_image(cells, kind, duration_s):
    """Place sparse map cells on the platform grid: uint16 peaks or float64 kPa s and kPa."""
    if kind == "peak":
        image = np.zeros((NROWS, NCOLS), dtype=np.uint16)
        image[cells["y"], cells["x"]] = cells["peak_pressure"]
        return image
    image = np.zeros((NROWS, NCOLS))
    image[cells["y"], cells["x"]] = cells["pressure_time_integral"]
    return image / duration_s if kind == "mean" else image


def contact_image(subject, condition, trial, contact, *, registered=False, kind="peak"):
    """Return one gait contact's pressure map as a [y, x] array.

    Contact numbers start at one within each trial. The default image uses the
    original platform grid and only sensors on the selected foot during its
    contact interval. kind selects the peak pressure in kPa ("peak"), the
    pressure-time integral in kPa s ("pti") or the mean pressure in kPa over the
    contact time ("mean"); unloaded frames count as zero. For walking,
    registered=True returns the aligned peak-pressure footprint on the
    participant's template grid for that condition and side.
    """
    contact = _positive_int(contact, "Contact")
    kind = _map_kind(kind)
    trial_id, _ = _trial(subject, condition, trial)
    trial = _trial_number(trial)  # report the selected number in errors
    if registered and condition not in ("ws", "wc", "wf"):
        raise LookupError("Registered contact images are available for walking trials")
    if registered and kind != "peak":
        raise ValueError("Registered contact images contain peak pressures only")
    _require_resource("contacts", "a gait contacts table")
    if registered:
        _require_resource("footprints", "a registered footprints table")
        name = "footprints"
    elif "contact_maps" in _source.metadata["resources"]:
        _require_resource("contact_maps", "a contact maps table")
        name = "contact_maps"
    else:
        if kind != "peak":
            _require_resource("contact_maps", "a contact maps table")
        _require_resource("pressure", "a pressure table")
        name = "pressure"
    with _source.connect(("contacts", name)) as con:
        step = None if contact > _INT64_MAX else con.execute(
            "SELECT side, start_frame, stop_frame, contact_time FROM contacts WHERE trial_id = ? AND contact = ?",
            [trial_id, contact],
        ).fetchone()
        if step is None:
            raise LookupError(f"No contact {contact} in {subject} {condition} trial {trial}")
        side, start, stop, contact_time = step
        if registered:
            cells = con.execute(
                """SELECT y, x, value FROM footprints
                   WHERE subject = ? AND condition = ? AND side = ? AND trial_id = ? AND contact = ?""",
                [subject, condition, side, trial_id, contact],
            ).fetchnumpy()
        elif name == "contact_maps":
            cells = con.execute(
                """SELECT y, x, peak_pressure, pressure_time_integral FROM contact_maps
                   WHERE trial_id = ? AND contact = ?""",
                [trial_id, contact],
            ).fetchnumpy()
        else:
            cells = con.execute(
                """SELECT y, x, max(value) AS peak_pressure FROM pressure
                   WHERE trial_id = ? AND side = ? AND frame >= ? AND frame < ? GROUP BY y, x""",
                [trial_id, side, start, stop],
            ).fetchnumpy()
    if not len(cells["y"]):
        raise LookupError(f"No {name} pixels for {subject} {condition} trial {trial}, contact {contact}")
    if registered:
        image = np.zeros((NROWS, NCOLS), dtype=cells["value"].dtype)
        image[cells["y"], cells["x"]] = cells["value"]
        return image
    return _map_image(cells, kind, contact_time)


def standing_image(subject, *, kind="peak", side=None):
    """Return the participant's quiet-standing pressure map over the 10 s trial as a [y, x] array.

    kind selects the peak pressure in kPa ("peak"), the pressure-time integral
    in kPa s ("pti") or the mean pressure in kPa ("mean"); unloaded frames count
    as zero. Pass side 'L' or 'R' to keep one foot's sensors. Both feet keep the
    platform coordinates.
    """
    kind = _map_kind(kind)
    if side is not None:
        side = _side_code(side)
    _require_resource("standing_maps", "a standing maps table")
    trial_id, _ = _trial(subject, "ss", 1)
    with _source.connect(("trials", "standing_maps")) as con:
        (duration_s,) = con.execute("SELECT duration_s FROM trials WHERE trial_id = ?", [trial_id]).fetchone()
        sql = "SELECT y, x, peak_pressure, pressure_time_integral FROM standing_maps WHERE trial_id = ?"
        params = [trial_id]
        if side is not None:
            sql += " AND side = ?"
            params.append(side)
        cells = con.execute(sql, params).fetchnumpy()
    return _map_image(cells, kind, duration_s)


def registered_footprints(subject, condition, side):
    """Register every contact of one participant, gait condition and foot; return [footprint, y, x] in kPa.

    Each contact's original-grid peak map comes from the contact maps (or the
    sensor readings in releases without them). Footprint 0 is the
    pressure-centered first contact of the condition and side, and later
    contacts are aligned to it about the grid center. This reproduces the
    released walking footprints. Running registration is experimental: it
    has not been checked for anatomical alignment, and running strike patterns
    vary (see contacts.strike_index). Rows follow trial and contact order.
    """
    from . import contact_geometry

    if not isinstance(subject, str) or not isinstance(condition, str):
        raise TypeError("Footprints require one participant and one condition")
    side = _side_code(side)
    if condition not in ("ws", "wc", "wf", "rc"):
        raise LookupError(f"No gait contacts for condition {condition}")
    _require_resource("contacts", "a gait contacts table")
    _require_resource("trials", "a trials table")
    images = []
    if "contact_maps" in _source.metadata["resources"]:
        _require_resource("contact_maps", "a contact maps table")
        # The contact maps hold each contact's original-grid peaks, so one query serves every trial.
        with _source.connect(("trials", "contacts", "contact_maps")) as con:
            if not con.execute("SELECT 1 FROM trials WHERE subject = ? AND condition = ? LIMIT 1",
                               [subject, condition]).fetchall():
                raise LookupError(f"No trials for {subject} {condition}")
            cells = con.execute("""
                SELECT t.trial, c.contact, m.y, m.x, m.peak_pressure
                FROM trials t JOIN contacts c USING (trial_id) JOIN contact_maps m USING (trial_id, contact)
                WHERE t.subject = ? AND t.condition = ? AND c.side = ?
                ORDER BY t.trial, c.contact
            """, [subject, condition, side]).fetchnumpy()
        keys = cells["trial"].astype(np.int64) * 256 + cells["contact"]
        starts = np.flatnonzero(np.r_[True, keys[1:] != keys[:-1]]) if len(keys) else []
        for begin, end in zip(starts, [*starts[1:], len(keys)]):
            peak = np.zeros((NROWS, NCOLS))
            peak[cells["y"][begin:end], cells["x"][begin:end]] = cells["peak_pressure"][begin:end]
            images.append(peak)
    else:
        _require_resource("pressure", "a pressure table")
        with _source.connect(("trials", "contacts", "pressure")) as con:
            trial_ids = [row[0] for row in con.execute(
                "SELECT trial_id FROM trials WHERE subject = ? AND condition = ? ORDER BY trial",
                [subject, condition]).fetchall()]
            if not trial_ids:
                raise LookupError(f"No trials for {subject} {condition}")
            for trial_id in trial_ids:
                steps = con.sql("SELECT * FROM contacts WHERE trial_id = ? ORDER BY contact",
                                params=[trial_id]).to_arrow_table()
                cells = con.sql("SELECT * FROM pressure WHERE trial_id = ? ORDER BY frame, y, x",
                                params=[trial_id]).to_arrow_table()
                images += [peak for record, peak in contact_geometry.original_contact_peaks(cells, steps)
                           if record["side"] == side]
    if not images:
        return np.zeros((0, NROWS, NCOLS))
    template = contact_geometry.register_contact_peak(images[0])
    return np.stack([template] + [contact_geometry.register_contact_peak(peak, template) for peak in images[1:]])


def footprints(subject, condition, side):
    """Registered maps [footprint, y, x] in kPa for one participant, task and foot. Index 0 is the template.

    A recorded selection without registered footprints, such as quiet standing or
    running, returns an empty array; registered_footprints() registers running
    contacts experimentally. An unknown participant or condition raises
    LookupError.
    """
    if not isinstance(subject, str) or not isinstance(condition, str):
        raise TypeError("Footprints require one participant and one condition")
    side = _side_code(side)
    _require_resource("footprints", "a registered footprints table")
    _require_resource("trials", "a trials table")
    with _source.connect(("trials", "footprints")) as con:
        cells = _select_rows(con, "footprints", subject=subject, condition=condition, side=side)
        if not len(cells) and con.execute(
            "SELECT 1 FROM trials WHERE subject = ? AND condition = ? LIMIT 1", [subject, condition]
        ).fetchall() == []:
            raise LookupError(f"No trials for {subject} {condition}")
    grid = np.zeros((int(cells.footprint.max()) + 1 if len(cells) else 0, NROWS, NCOLS))
    grid[cells.footprint.to_numpy(), cells.y.to_numpy(), cells.x.to_numpy()] = cells.value
    return grid


def scan(subject, side, *, archive_only=False):
    """Return one foot and lower-leg mesh as (vertices in metres, triangular faces).

    Local extracted STLs are read directly unless archive_only is true. For a
    packaged release, only the named member of scans.zip is read, using byte
    ranges for HTTP.
    """
    if not isinstance(subject, str) or not re.fullmatch(r"s[0-9]{3}", subject):
        raise ValueError("Expected a participant ID (sNNN)")
    member = f"scans/{subject}{_side_code(side).lower()}_foot.stl"
    if not archive_only and isinstance(_source.root, Path) and Path(location(member)).is_file():
        raw = Path(location(member)).read_bytes()
    else:
        _require_resource("scans", "a foot scans archive")
        with _source.open_resource("scans") as stream, zipfile.ZipFile(stream) as archive:
            raw = archive.read(member)
    rec = np.dtype([("normal", "<f4", (3,)), ("v", "<f4", (3, 3)), ("attr", "<u2")])
    count = int.from_bytes(raw[80:84], "little")
    if len(raw) != 84 + count * rec.itemsize:
        raise ValueError(f"Invalid binary STL length for {member}")
    triangles = np.frombuffer(raw, rec, count=count, offset=84)["v"].reshape(-1, 3)
    vertices, inverse = np.unique(triangles, axis=0, return_inverse=True)
    return vertices, inverse.reshape(-1, 3)


def connect():
    """Open an independent DuckDB session over all PPDS tables.

    The subjects view projects validated participant descriptors from trials. The
    pressure, pressure_features and gait contacts views include trial_id, subject,
    condition and trial for joins, as do the contact_maps and standing_maps views.
    The standing view contains sparse quiet-standing pressure cells. Releases
    predating a feature table omit its view. For a partial local download, views
    whose Parquet files are absent are skipped with a single warning.
    """
    _require_resource("trials", "a trials table")
    resources = _source.metadata["resources"]
    missing = []

    def available(name):
        if name not in resources:
            return False
        absent = _missing_local_resources(name)
        if absent:
            missing.extend((name, deposit) for _, deposit in absent)
            return False
        return True

    initial = ("trials", "footprints") if available("footprints") else "trials"
    con = _source.connect(initial)
    try:
        _subject_view(con, _source.metadata["subject_columns"])
        if available("pressure"):
            _with_trial_keys(con, "pressure")
            con.execute("CREATE VIEW standing AS SELECT * FROM pressure WHERE condition = 'ss'")
        for name in ("pressure_features", "contacts", "contact_maps", "standing_maps"):
            if available(name):
                _with_trial_keys(con, name)
    except BaseException:
        con.close()
        raise
    if missing:
        details = ", ".join(f"{name} ({filename})" for name, filename in missing)
        warnings.warn(
            f"Skipping views for missing local release files: {details}",
            UserWarning,
            stacklevel=2,
        )
    return con
