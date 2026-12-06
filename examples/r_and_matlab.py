# /// script
# requires-python = ">=3.12"
# dependencies = [
#     "marimo>=0.25.2",
#     "ppds @ https://raw.githubusercontent.com/BMClab/ppds/7e93e302546a0e85209307c5fae8432cf3a36280/notebook-assets/ppds-0.3.0-py3-none-any.whl",
# ]
# ///

import marimo

__generated_with = "0.25.2"
app = marimo.App(width="medium")


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # Reading PPDS in R and MATLAB

    PPDS is distributed in open, language-neutral formats—**Apache Parquet** tables and
    **binary STL** surface meshes—so you do not need Python or the `ppds` toolkit to analyze
    the recordings.

    > **Note:** The R and MATLAB scripts below are reference snippets (not executed inside
    > this Python/marimo notebook). Copy them into RStudio or MATLAB to run them against a
    > local download from [Zenodo (v1.1.1)](https://doi.org/10.5281/zenodo.24544934), or query
    > Zenodo directly from R using DuckDB.

    ### Key conventions to keep in mind
    - **Flat Zenodo filenames:** Downloading the nine release files from Zenodo places them in
      one directory (`trials.parquet`, `pressure.parquet`, `features_pressure_features.parquet`,
      `features_contacts.parquet`, `features_contact_maps.parquet`, `features_standing_maps.parquet`,
      `features_footprints.parquet`, `scans.zip`, `metadata.json`).
    - **Zero-based indices in Parquet:** `frame`, `y`, and `x` start at `0` in the Parquet files
      (`y` in `0..352`, `x` in `0..63`). Add `+ 1` when indexing arrays in R or MATLAB.
    - **Grid & sampling:** Sensor grid is `353 × 64` with `8.469 mm` spacing. Gait trials are
      sampled at `100 Hz`; quiet-standing trials contain 100 frames at `10 Hz`. Pressure values
      are in kPa, forces in N, and STL scan vertices in metres.
    """)
    return


@app.cell
def _():
    import marimo as mo
    import pandas as pd

    from ppds.dataset import RECORD
    from ppds.release_layout import REFERENCE

    zen_base = f"https://zenodo.org/api/records/{RECORD}/files/"
    release_files = pd.DataFrame(
        [
            {
                "Resource": name,
                "Local / Zenodo filename": spec["zenodo_filename"],
                "Size (MB)": round(spec["bytes"] / 1e6, 2),
                "Zenodo URL": f"{zen_base}{spec['zenodo_filename']}/content",
            }
            for name, spec in REFERENCE["resources"].items()
        ]
    )
    release_files
    return (mo,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## R examples

    ### 1. Read local Parquet tables with `arrow` and `dplyr`

    Install once with `install.packages(c("arrow", "dplyr"))`. The snippet below reads the
    trial table, selects participant `s031` comfortable walking (`wc`) trial `1`, and plots the
    combined and per-foot vertical ground reaction force:

    ```r
    library(arrow)
    library(dplyr)

    data_dir <- "path/to/ppds_1_1_1"  # folder containing the downloaded Zenodo files

    trials <- read_parquet(file.path(data_dir, "trials.parquet"))
    selected <- trials |>
      filter(subject == "s031", condition == "wc", trial == 1)
    tid <- selected$trial_id[1]
    hz  <- selected$frequency_hz[1]

    # Use open_dataset() so Arrow only reads matching rows from disk
    features <- open_dataset(file.path(data_dir, "features_pressure_features.parquet")) |>
      filter(trial_id == tid) |>
      arrange(frame) |>
      collect()

    time_s <- features$frame / hz
    plot(time_s, features$grf_z, type = "l", lwd = 2,
         xlab = "Time (s)", ylab = "Vertical force (N)",
         main = "s031 · Comfortable walking · Trial 1")
    lines(time_s, features$grf_z_left,  col = "#246386", lwd = 1.5)
    lines(time_s, features$grf_z_right, col = "#aa4c26", lwd = 1.5)
    legend("topright", c("Both feet", "Left", "Right"),
           col = c("black", "#246386", "#aa4c26"), lwd = c(2, 1.5, 1.5))
    ```

    ### 2. Query Zenodo directly from R with `duckdb` (no full download)

    Install once with `install.packages(c("DBI", "duckdb"))`. DuckDB's `httpfs` extension
    fetches only the needed columns and byte ranges directly from Zenodo:

    ```r
    library(DBI)
    library(duckdb)

    con <- dbConnect(duckdb())
    dbExecute(con, "INSTALL httpfs; LOAD httpfs;")

    base <- "https://zenodo.org/api/records/24544934/files"
    summary_df <- dbGetQuery(con, sprintf("
      SELECT
        t.condition,
        count(*) AS n_contacts,
        round(median(c.contact_time) * 1000, 1) AS median_contact_ms,
        round(median(c.peak_grf_z), 1) AS median_peak_force_n
      FROM read_parquet('%s/features_contacts.parquet/content') AS c
      JOIN read_parquet('%s/trials.parquet/content') AS t USING (trial_id)
      GROUP BY t.condition
      ORDER BY median_contact_ms DESC
    ", base, base))

    print(summary_df)
    dbDisconnect(con, shutdown = TRUE)
    ```

    ### 3. Reconstruct a dense 3D pressure array `(y, x, frame)` in R

    `pressure.parquet` stores only nonzero sensor readings. Filter by `trial_id` first, then
    fill a zero-initialized `353 × 64 × n_frames` array (adding `+ 1L` for R's 1-based indexing):

    ```r
    library(arrow)
    library(dplyr)

    n_frames <- selected$n_frames[1]
    sparse <- open_dataset(file.path(data_dir, "pressure.parquet")) |>
      filter(trial_id == tid) |>
      select(frame, y, x, value, side) |>
      collect()

    P <- array(0L, dim = c(353L, 64L, n_frames))
    idx <- cbind(sparse$y + 1L, sparse$x + 1L, sparse$frame + 1L)
    P[idx] <- sparse$value  # plantar pressure in kPa

    # Peak-pressure map across the full trial (353 x 64)
    peak_map <- apply(P, c(1, 2), max)
    image(x = 0:63, y = 0:352, z = t(peak_map), asp = 1,
          col = hcl.colors(64, "YlOrRd", rev = TRUE),
          xlab = "Sensor x", ylab = "Sensor y",
          main = "Peak pressure map (kPa)")
    ```

    ### 4. Read a 3D foot STL mesh from `scans.zip` in R

    ```r
    # Install once: install.packages("rgl")  (or "Rvcg" for mesh analysis)
    stl_path <- unzip(
      file.path(data_dir, "scans.zip"),
      files = "scans/s001l_foot.stl",
      exdir = tempdir()
    )
    rgl::open3d()
    rgl::readSTL(stl_path, col = "lightgray")
    ```
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## MATLAB examples

    MATLAB supports Parquet natively via `parquetread` (R2019a+) and predicate pushdown via
    `rowfilter` (R2022a+), as well as binary STL meshes via `stlread` (R2018b+).

    ### 1. Read `trials.parquet` and `features_pressure_features.parquet`

    ```matlab
    dataDir = "path/to/ppds_1_1_1";  % folder containing the downloaded Zenodo files

    trials = parquetread(fullfile(dataDir, "trials.parquet"));
    sel = trials(string(trials.subject) == "s031" & ...
                 string(trials.condition) == "wc" & ...
                 trials.trial == 1, :);
    tid = sel.trial_id(1);
    hz  = double(sel.frequency_hz(1));

    % Filter while reading (MATLAB R2022a+); avoids loading all 883,555 frames
    rf = rowfilter("trial_id");
    features = parquetread(fullfile(dataDir, "features_pressure_features.parquet"), ...
                           RowFilter=(rf.trial_id == tid));
    features = sortrows(features, "frame");

    time_s = double(features.frame) / hz;
    figure;
    plot(time_s, features.grf_z, "k", "LineWidth", 1.8); hold on;
    plot(time_s, features.grf_z_left,  "LineWidth", 1.2);
    plot(time_s, features.grf_z_right, "LineWidth", 1.2);
    xlabel("Time (s)"); ylabel("Vertical force (N)");
    legend("Both feet", "Left", "Right");
    title("s031 · Comfortable walking · Trial 1");
    grid on;
    ```

    ### 2. Reconstruct a dense 3D pressure array `(353 × 64 × n_frames)` in MATLAB

    Always filter `pressure.parquet` by `trial_id` using `RowFilter` so MATLAB only reads one
    trial instead of all 112 million sensor readings:

    ```matlab
    nFrames = double(sel.n_frames(1));
    rf = rowfilter("trial_id");
    sparse = parquetread(fullfile(dataDir, "pressure.parquet"), ...
                         RowFilter=(rf.trial_id == tid), ...
                         SelectedVariableNames=["frame", "y", "x", "value", "side"]);

    % Allocate (y, x, frame) array and convert 0-based Parquet indices to 1-based MATLAB indices
    P = zeros(353, 64, nFrames, "uint16");
    idx = sub2ind(size(P), ...
                  double(sparse.y) + 1, ...
                  double(sparse.x) + 1, ...
                  double(sparse.frame) + 1);
    P(idx) = uint16(sparse.value);  % plantar pressure in kPa

    % Peak-pressure map across the trial
    peakMap = max(P, [], 3);
    figure;
    imagesc(0:63, 0:352, peakMap);
    axis image; set(gca, "YDir", "normal");
    colorbar; ylabel(colorbar, "Peak pressure (kPa)");
    xlabel("Sensor x"); ylabel("Sensor y");
    title("s031 · Comfortable walking · Trial 1 peak pressure");
    ```

    ### 3. Summarize gait contacts across conditions in MATLAB

    ```matlab
    contacts = parquetread(fullfile(dataDir, "features_contacts.parquet"));
    joined = innerjoin(contacts, trials(:, ["trial_id", "subject", "condition"]), ...
                       "Keys", "trial_id");

    summaryTbl = groupsummary(joined, "condition", "median", ...
                              ["contact_time", "peak_grf_z", "strike_index"]);
    disp(summaryTbl);
    ```

    ### 4. Read a 3D foot STL mesh from `scans.zip` in MATLAB

    ```matlab
    outDir = fullfile(tempdir, "ppds_scans");
    unzip(fullfile(dataDir, "scans.zip"), outDir);

    TR = stlread(fullfile(outDir, "scans", "s001l_foot.stl"));
    % TR.Points are vertices in metres; TR.ConnectivityList are triangle indices
    figure;
    trisurf(TR, "FaceColor", [0.85 0.85 0.88], "EdgeColor", "none");
    axis equal; camlight; lighting gouraud;
    xlabel("x (m)"); ylabel("y (m)"); zlabel("z (m)");
    title("s001 · Left foot & lower-leg 3D scan");
    ```
    """)
    return


if __name__ == "__main__":
    app.run()
