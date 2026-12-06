"""Exercise the public pressure converters through saved files and PPDS queries."""

import json
from importlib.resources import files

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from ppds import conversion, dataset


def test_both_npz_layouts_round_trip_with_trial_clocks(tmp_path):
    legacy = tmp_path / "s123wc012.npz"
    modern = tmp_path / "s456ss001.npz"
    data = np.zeros((353, 64, 5))
    data[78, 9, 2] = 7.3
    np.savez(legacy, data=data)
    np.savez(
        modern,
        data=np.zeros((7, 353, 64), np.float32),
        array_axes=["frame", "y", "x"],
        sampling_rate_hz=12.5,
    )
    out = conversion.npz_to_parquet(
        [modern, legacy], tmp_path / "tables", sampling_rate_hz=100
    )
    rows = pq.read_table(out / "trials.parquet").to_pylist()
    assert [(r["subject"], r["n_frames"], r["frequency_hz"]) for r in rows] == [
        ("s123", 5, 100),
        ("s456", 7, 12.5),
    ]
    assert pq.read_table(out / "pressure.parquet").to_pylist() == [
        {"trial_id": 0, "frame": 2, "y": 78, "x": 9, "value": 73}
    ]
    dataset.use_local(out)
    try:
        with dataset.connect() as con:
            assert con.sql("select subject, trial, value from pressure").fetchall() == [
                ("s123", 12, 73)
            ]
        assert dataset.pressure("s456", "ss", 1).shape == (7, 353, 64)
    finally:
        dataset.use_local()
    exported = conversion.parquet_to_npz(
        out, tmp_path / "export", trials=[("s123", "wc", 12)]
    )
    assert [p.name for p in exported] == [legacy.name]
    with np.load(exported[0]) as result:
        assert result.files == ["data"]
        np.testing.assert_array_equal(result["data"], data)
    with pytest.raises(FileExistsError):
        conversion.parquet_to_npz(out, exported[0].parent)
    with pytest.raises(LookupError):
        conversion.parquet_to_npz(out, tmp_path / "missing", trials=[("s123", "wc", 1)])
    assert not (tmp_path / "missing").exists()


def test_explicit_keys_and_validation_preserve_inputs(tmp_path):
    path = tmp_path / "recording.npz"
    key = ("walker", "fast", 301)
    custom = {key: path}
    data = np.zeros((2, 353, 64), np.float32)
    data[1, 4, 8] = 0.1
    np.savez(path, data=data)
    out = tmp_path / "tables"
    with pytest.raises(ValueError, match="sampling_rate_hz"):
        conversion.npz_to_parquet(custom, out)
    assert not out.exists()
    conversion.npz_to_parquet(custom, out, sampling_rate_hz=300)
    assert pq.read_table(out / "pressure.parquet")["value"].to_pylist() == [1]
    data[1, 4, 8] = 0.15
    np.savez(path, data=data)
    with pytest.raises(ValueError, match="integer kPa"):
        conversion.npz_to_parquet(custom, tmp_path / "bad", sampling_rate_hz=100)
    assert not (tmp_path / "bad").exists()


@pytest.mark.parametrize("name", ["press.txt", "pass001.npz", "s001_wc001.npz"])
def test_ambiguous_filenames_require_explicit_keys(tmp_path, name):
    path = tmp_path / name
    if path.suffix == ".txt":
        path.write_bytes(files("ppds").joinpath("samples/demowc.txt").read_bytes())
        convert = conversion.ascii_to_parquet
    else:
        np.savez(path, data=np.zeros((1, 353, 64)), sampling_rate_hz=100)
        convert = conversion.npz_to_parquet
    with pytest.raises(ValueError, match="supply a mapping"):
        convert(path, tmp_path / "tables")
    assert not (tmp_path / "tables").exists()


def test_ascii_example_selects_trials_and_survives_legacy_npz_round_trip(tmp_path):
    example = files("ppds").joinpath("samples/demowc.txt")
    out = conversion.ascii_to_parquet({("s000", "wc"): example}, tmp_path / "ascii")
    trial_rows = pq.read_table(out / "trials.parquet").to_pylist()
    assert [(r["subject"], r["trial"], r["frequency_hz"]) for r in trial_rows] == [
        ("s000", 1, 100),
        ("s000", 2, 100),
    ]
    cells = pq.read_table(out / "pressure.parquet")
    assert cells.num_rows > 0
    exported = conversion.parquet_to_npz(out, tmp_path / "original_layout")
    repeated = conversion.npz_to_parquet(
        exported, tmp_path / "from_npz", sampling_rate_hz=100
    )
    for name in ("trials", "pressure"):
        assert pq.read_table(out / f"{name}.parquet").equals(
            pq.read_table(repeated / f"{name}.parquet")
        )
    assert "resources" in json.loads((out / "metadata.json").read_text())


def test_saved_zebris_trials_convert_with_the_recorded_sampling_rate(tmp_path):
    from ppds.zebris import read_zebris_text

    raw = tmp_path / "s001wc.txt"
    raw.write_bytes(files("ppds").joinpath("samples/demowc.txt").read_bytes())
    read_zebris_text(raw)
    converted = conversion.npz_to_parquet(tmp_path, tmp_path / "from-npz")
    direct = conversion.ascii_to_parquet(raw, tmp_path / "from-ascii")
    for name in ("trials.parquet", "pressure.parquet"):
        assert pq.read_table(converted / name).equals(pq.read_table(direct / name))


def test_saving_zebris_trials_creates_outdir_and_never_overwrites_silently(tmp_path):
    from ppds.zebris import read_zebris_text

    raw = tmp_path / "s001wc.txt"
    raw.write_bytes(files("ppds").joinpath("samples/demowc.txt").read_bytes())
    outdir = tmp_path / "new" / "npz"
    _, trials, _ = read_zebris_text(raw, outdir=outdir)
    saved = sorted(outdir.glob("*.npz"))
    assert [p.name for p in saved] == ["s001wc001.npz", "s001wc002.npz"] and len(trials) == 2
    saved[1].write_bytes(b"keep")
    with pytest.raises(FileExistsError, match="s001wc002.npz"):
        read_zebris_text(raw, outdir=outdir)
    assert saved[1].read_bytes() == b"keep"
    read_zebris_text(raw, outdir=outdir, overwrite=True)
    with np.load(saved[1]) as archive:
        np.testing.assert_array_equal(archive["data"], trials[1])


def test_ascii_timing_rotation_and_cleanup_are_applied_once(tmp_path):
    sample = files("ppds").joinpath("samples/demowc.txt").read_text()
    # Read the same two exercises with Windows line endings and a nonstandard filename.
    raw = tmp_path / "walking.txt"
    raw.write_bytes(sample.replace("\n", "\r\n").encode("ascii"))
    out = conversion.ascii_to_parquet({("p01", "walk"): raw}, tmp_path / "tables")
    meta = pq.read_table(out / "trials.parquet").to_pylist()
    assert [(r["n_frames"], r["duration_s"]) for r in meta] == [(6, 0.06), (6, 0.06)]
    exported = conversion.parquet_to_npz(out, tmp_path / "npz")
    for path, y, x in zip(exported, [35, 150], [18, 43], strict=True):
        with np.load(path) as trial:
            grid = trial["data"]
            assert grid.shape == (353, 64, 6)
            assert not grid[:, :, [0, 5]].any()
            assert grid[y, x, 1] == 4
            assert grid[y + 9, x, 4] == 7
    assert not list(tmp_path.glob("walking*.npz"))


def test_failed_batch_keeps_originals_and_publishes_no_partial_tables(tmp_path):
    good, bad = tmp_path / "s099wc001.npz", tmp_path / "s099wc002.npz"
    grid = np.zeros((353, 64, 1))
    np.savez(good, data=grid)
    np.savez(bad, data=grid, array_axes=["frame", "y", "x"])
    with pytest.raises(ValueError, match="array_axes"):
        conversion.npz_to_parquet(
            [good, bad], tmp_path / "tables", sampling_rate_hz=100
        )
    assert set(tmp_path.iterdir()) == {good, bad}


def test_non_pressure_ascii_reports_a_format_error(tmp_path):
    report = tmp_path / "s001wc.txt"
    report.write_text("[Ground reaction force]\nLeft force = {\n")
    with pytest.raises(ValueError, match="pressure export"):
        conversion.ascii_to_parquet(report, tmp_path / "tables")
    assert not (tmp_path / "tables").exists()


def test_ascii_manifest_tracks_recording_clock_through_trimming(tmp_path):
    sample = files("ppds").joinpath("samples/demowc.txt").read_text()
    # Include the unused acquisition frame at the beginning of exercise 1.
    sample = sample.replace("Walk A\t0.01\t0.06", "Walk A\t0.00\t0.07")
    path = tmp_path / "s001wc.txt"
    path.write_bytes(sample.replace("N/cm^2", "N/cm²").encode("latin-1"))
    output = conversion.ascii_to_parquet(path, tmp_path / "tables")
    clock = json.loads((output / "metadata.json").read_text())["ascii_exercises"]
    assert clock[0] == {
        "trial_id": 0,
        "start_frame": 0,
        "n_frames": 7,
        "first_retained_frame": 1,
        "recording_frames": 14,
    }
    assert pq.read_table(output / "trials.parquet")["n_frames"].to_pylist() == [6, 6]


@pytest.mark.parametrize(("first", "second", "expected"), [
    ("0.006\t0.066", "0.072\t0.068", [(1, 6), (7, 7)]),
    ("0.08\t0.06", "0.01\t0.06", [(8, 6), (1, 6)]),
    ("0.00\t0.09", "0.08\t0.06", [(0, 9), (8, 6)]),
])
def test_exercises_read_the_declared_frame_windows(tmp_path, first, second, expected):
    from ppds.zebris import open_zebris_trials

    sample = files("ppds").joinpath("samples/demowc.txt").read_text()
    path = tmp_path / "s001wc.txt"
    path.write_text(sample.replace("Walk A\t0.01\t0.06", "Walk A\t" + first)
                    .replace("Walk B\t0.08\t0.06", "Walk B\t" + second))
    with open_zebris_trials(path) as (_, trials):
        records = list(trials)
    assert [(t["start_frame"], t["n_frames"]) for _, _, t in records] == expected
    for (grid, _, _), (start, _) in zip(records, expected, strict=True):
        y, x = (150, 43) if start >= 7 else (35, 18)
        assert grid[1, y, x] == 4


def test_ascii_rejects_nonfinite_exercise_times(tmp_path):
    sample = files("ppds").joinpath("samples/demowc.txt").read_text()
    path = tmp_path / "s001wc.txt"
    path.write_text(sample.replace("Walk A\t0.01", "Walk A\tinf"))
    with pytest.raises(ValueError, match="exercise"):
        conversion.ascii_to_parquet(path, tmp_path / "tables")


def test_export_reads_standalone_parquet_pair(tmp_path):
    archive = tmp_path / "s001wc001.npz"
    grid = np.zeros((353, 64, 2))
    grid[26, 40, 0] = 3.1
    np.savez(archive, data=grid)
    tables = conversion.npz_to_parquet(archive, tmp_path / "pair", sampling_rate_hz=100)
    (tables / "metadata.json").unlink()
    (result,) = conversion.parquet_to_npz(tables, tmp_path / "export")
    with np.load(result) as restored:
        np.testing.assert_array_equal(restored["data"], grid)


def test_four_digit_trial_numbers_round_trip_by_filename(tmp_path):
    archive = tmp_path / "recording.npz"
    grid = np.zeros((2, 353, 64), dtype=np.float64)
    grid[1, 10, 12] = 4.5
    np.savez(archive, data=grid, sampling_rate_hz=100)
    tables = conversion.npz_to_parquet({("s001", "wc", 1000): archive}, tmp_path / "tables")
    (exported,) = conversion.parquet_to_npz(tables, tmp_path / "exported")
    assert exported.name == "s001wc1000.npz"
    reimported = conversion.npz_to_parquet(exported, tmp_path / "reimported", sampling_rate_hz=100)
    for name in ("trials.parquet", "pressure.parquet"):
        assert pq.read_table(tables / name).equals(pq.read_table(reimported / name))


@pytest.mark.parametrize("with_manifest", [True, False])
def test_parquet_to_npz_handles_glob_metacharacters_in_local_dir(tmp_path, with_manifest):
    selected_dir = tmp_path / "PPDS [v1.1.1]"
    sibling_dir = tmp_path / "PPDS v"
    a1, a2 = tmp_path / "s001wc001.npz", tmp_path / "s002wc001.npz"
    g1 = np.zeros((353, 64, 2))
    g1[10, 5, 0] = 4.2
    g2 = np.zeros((353, 64, 2))
    g2[20, 8, 1] = 9.9
    np.savez(a1, data=g1)
    np.savez(a2, data=g2)
    conversion.npz_to_parquet(a1, selected_dir, sampling_rate_hz=100)
    conversion.npz_to_parquet(a2, sibling_dir, sampling_rate_hz=100)
    if not with_manifest:
        (selected_dir / "metadata.json").unlink()
        (sibling_dir / "metadata.json").unlink()
    exported = conversion.parquet_to_npz(selected_dir, tmp_path / f"out_{with_manifest}")
    assert [p.name for p in exported] == ["s001wc001.npz"]
    with np.load(exported[0]) as restored:
        np.testing.assert_array_equal(restored["data"], g1)


@pytest.mark.parametrize("with_manifest", [True, False])
def test_parquet_to_npz_rejects_duplicate_trial_ids_and_null_cells(tmp_path, with_manifest):
    def write_case(case_dir, trials_dict, pressure_dict):
        case_dir.mkdir()
        pq.write_table(pa.table(trials_dict), case_dir / "trials.parquet")
        pq.write_table(pa.table(pressure_dict), case_dir / "pressure.parquet")
        if with_manifest:
            (case_dir / "metadata.json").write_text(
                json.dumps({
                    "resources": {
                        "trials": {"path": "trials.parquet"},
                        "pressure": {"path": "pressure.parquet"},
                    },
                    "subject_columns": ["subject"],
                })
            )

    # Duplicate trial_id across distinct logical keys
    dup_dir = tmp_path / f"dup_{with_manifest}"
    write_case(
        dup_dir,
        {
            "subject": ["s001", "s001"],
            "condition": ["wc", "wc"],
            "trial": pa.array([1, 2], type=pa.uint16()),
            "trial_id": pa.array([0, 0], type=pa.uint16()),
            "n_frames": pa.array([2, 2], type=pa.uint16()),
            "n_cells": pa.array([1, 1], type=pa.uint32()),
        },
        {
            "trial_id": pa.array([0], type=pa.uint16()),
            "frame": pa.array([0], type=pa.uint16()),
            "y": pa.array([1], type=pa.uint16()),
            "x": pa.array([1], type=pa.uint8()),
            "value": pa.array([50], type=pa.uint16()),
        },
    )
    with pytest.raises(ValueError, match="Duplicate trial_id"):
        conversion.parquet_to_npz(dup_dir, tmp_path / f"dup_out_{with_manifest}")

    # Null pressure value (would otherwise silently become 0 via masked array)
    null_dir = tmp_path / f"null_{with_manifest}"
    write_case(
        null_dir,
        {
            "subject": ["s001"],
            "condition": ["wc"],
            "trial": pa.array([1], type=pa.uint16()),
            "trial_id": pa.array([0], type=pa.uint16()),
            "n_frames": pa.array([2], type=pa.uint16()),
            "n_cells": pa.array([1], type=pa.uint32()),
        },
        {
            "trial_id": pa.array([0], type=pa.uint16()),
            "frame": pa.array([0], type=pa.uint16()),
            "y": pa.array([1], type=pa.uint16()),
            "x": pa.array([1], type=pa.uint8()),
            "value": pa.array([None], type=pa.uint16()),
        },
    )
    with pytest.raises(ValueError, match="Null pressure reading"):
        conversion.parquet_to_npz(null_dir, tmp_path / f"null_out_{with_manifest}")

    # Negative pressure value
    neg_dir = tmp_path / f"neg_{with_manifest}"
    write_case(
        neg_dir,
        {
            "subject": ["s001"],
            "condition": ["wc"],
            "trial": pa.array([1], type=pa.uint16()),
            "trial_id": pa.array([0], type=pa.uint16()),
            "n_frames": pa.array([2], type=pa.uint16()),
            "n_cells": pa.array([1], type=pa.uint32()),
        },
        {
            "trial_id": pa.array([0], type=pa.uint16()),
            "frame": pa.array([0], type=pa.uint16()),
            "y": pa.array([1], type=pa.uint16()),
            "x": pa.array([1], type=pa.uint8()),
            "value": pa.array([-10], type=pa.int32()),
        },
    )
    with pytest.raises(ValueError, match="Invalid pressure value"):
        conversion.parquet_to_npz(neg_dir, tmp_path / f"neg_out_{with_manifest}")


@pytest.mark.parametrize(
    ("bad_rate", "embedded"),
    [
        (np.timedelta64(100, "ns"), True),
        (np.timedelta64(100, "ns"), False),
        (np.bool_(True), True),
        (np.complex128(100 + 0j), True),
        (np.ma.array(100.0, mask=True), False),
    ],
)
def test_npz_to_parquet_rejects_non_real_sampling_rates(tmp_path, bad_rate, embedded):
    archive = tmp_path / "s001wc001.npz"
    grid = np.zeros((1, 353, 64), dtype=np.float64)
    if embedded:
        np.savez(archive, data=grid, sampling_rate_hz=bad_rate)
        rate_arg = None
    else:
        np.savez(archive, data=grid)
        rate_arg = bad_rate
    with pytest.raises(ValueError, match="sampling_rate_hz"):
        conversion.npz_to_parquet(archive, tmp_path / "out", sampling_rate_hz=rate_arg)


def test_zebris_reader_rejects_reordered_frames_and_rows(tmp_path):
    sample = files("ppds").joinpath("samples/demowc.txt").read_text()

    bad_frame = tmp_path / "s001wc_bad_frame.txt"
    bad_frame.write_text(sample.replace("Frame\t2\n", "Frame\t9\n", 1))
    with pytest.raises(ValueError, match="expected Frame 2"):
        conversion.ascii_to_parquet({("s001", "wc"): bad_frame}, tmp_path / "out_frame")

    # Swap row 0 and row 1 labels inside frame 1.
    lines = sample.splitlines()
    frame1 = lines.index("Frame\t1")
    row0, row1 = frame1 + 4, frame1 + 5
    lines[row0], lines[row1] = lines[row1], lines[row0]
    bad_row = tmp_path / "s001wc_bad_row.txt"
    bad_row.write_text("\n".join(lines) + "\n")
    with pytest.raises(ValueError, match="expected row 0 in frame 1"):
        conversion.ascii_to_parquet({("s001", "wc"): bad_row}, tmp_path / "out_row")


def test_npz_to_parquet_requires_units_for_integer_arrays_and_supports_kpa(tmp_path):
    grid_kpa = np.zeros((2, 353, 64), dtype=np.uint16)
    grid_kpa[1, 12, 8] = 355
    bare = tmp_path / "s001wc001.npz"
    np.savez(bare, data=grid_kpa)
    with pytest.raises(ValueError, match="pressure_units"):
        conversion.npz_to_parquet(bare, tmp_path / "fail", sampling_rate_hz=100)

    out = conversion.npz_to_parquet(bare, tmp_path / "from_arg", sampling_rate_hz=100, units="kPa")
    assert pq.read_table(out / "pressure.parquet")["value"].to_pylist() == [355]

    tagged = tmp_path / "s001wc002.npz"
    np.savez(tagged, data=grid_kpa, pressure_units="kPa", sampling_rate_hz=100)
    out2 = conversion.npz_to_parquet(tagged, tmp_path / "from_tag")
    assert pq.read_table(out2 / "pressure.parquet")["value"].to_pylist() == [355]


@pytest.mark.parametrize("with_manifest", [True, False])
def test_parquet_to_npz_validates_pressure_unit_and_canonical_range(tmp_path, with_manifest):
    def make_case(name, value_arr, metadata=None):
        case_dir = tmp_path / f"{name}_{with_manifest}"
        case_dir.mkdir()
        pq.write_table(pa.table({
            "subject": ["s001"],
            "condition": ["wc"],
            "trial": pa.array([1], type=pa.uint16()),
            "trial_id": pa.array([0], type=pa.uint16()),
            "n_frames": pa.array([2], type=pa.uint16()),
            "n_cells": pa.array([1], type=pa.uint32()),
        }), case_dir / "trials.parquet")
        pressure = pa.table({
            "trial_id": pa.array([0], type=pa.uint16()),
            "frame": pa.array([0], type=pa.uint16()),
            "y": pa.array([1], type=pa.uint16()),
            "x": pa.array([1], type=pa.uint8()),
            "value": value_arr,
        })
        if metadata is not None:
            pressure = pressure.replace_schema_metadata(metadata)
        pq.write_table(pressure, case_dir / "pressure.parquet")
        if with_manifest:
            (case_dir / "metadata.json").write_text(json.dumps({
                "resources": {
                    "trials": {"path": "trials.parquet"},
                    "pressure": {"path": "pressure.parquet"},
                },
                "subject_columns": ["subject"],
            }))
        return case_dir

    # Declared non-kPa unit rejected.
    bad_unit = make_case("bad_unit", pa.array([270], type=pa.uint16()), {b"pressure_unit": b"N/cm2"})
    with pytest.raises(ValueError, match="Unsupported pressure_unit"):
        conversion.parquet_to_npz(bad_unit, tmp_path / f"out_unit_{with_manifest}")

    # Fractional kPa value rejected.
    frac = make_case("frac", pa.array([12.5], type=pa.float64()), {b"pressure_unit": b"kPa"})
    with pytest.raises(ValueError, match="integer kPa"):
        conversion.parquet_to_npz(frac, tmp_path / f"out_frac_{with_manifest}")

    # >65535 kPa value rejected.
    overflow = make_case("overflow", pa.array([70000], type=pa.int32()), {b"pressure_unit": b"kPa"})
    with pytest.raises(ValueError, match="0..65535"):
        conversion.parquet_to_npz(overflow, tmp_path / f"out_overflow_{with_manifest}")
