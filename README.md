# PPDS: plantar pressure data set

PPDS contains barefoot standing, walking and running plantar pressure recordings and 3D scans of both feet and lower legs from 95 adults. The BMClab at the Federal University of ABC collected the data with two Zebris FDM-1.5 platforms placed end to end and a Kinect sensor.

<table>
  <tr>
    <td width="50%" valign="top">
      <p align="center"><img src="docs/media/walking_pressure.gif" width="360" alt="Animated plantar pressure pass and vertical ground reaction force during comfortable walking"></p>
      <sub><strong>Walking pressure &amp; vertical force (100 Hz)</strong> — frame-by-frame plantar pressure across the 353 × 64 sensor walkway with left and right vertical force.</sub>
    </td>
    <td width="50%" valign="top">
      <p align="center"><img src="docs/media/foot_scan.gif" width="280" alt="Rotating 3D scan of a right foot and lower leg"></p>
      <sub><strong>3D foot &amp; lower-leg scans</strong> — left and right triangulated surface meshes for all 95 participants.</sub>
    </td>
  </tr>
  <tr>
    <td width="50%" valign="top">
      <p align="center"><img src="docs/media/footprints_3d.png" width="360" alt="Mean registered left and right 3D walking pressure surfaces"></p>
      <sub><strong>Registered footprints</strong> — aligned multi-step peak-pressure maps across walking speeds.</sub>
    </td>
    <td width="50%" valign="top">
      <p align="center"><img src="docs/media/standing_cop.png" width="360" alt="Quiet standing mean pressure map with combined, left and right centre of pressure"></p>
      <sub><strong>Quiet standing &amp; COP</strong> — 10 s mean pressure maps with combined, left and right centre of pressure.</sub>
    </td>
  </tr>
</table>

## Explore the dataset

PPDS is built to be explored and run interactively—in the browser, in a cloud Python session, or locally:

- **[Explore & run the interactive example notebooks](https://bmclab.github.io/ppds/examples/)** — inspect saved outputs and Python code, click **Edit in browser** or **open in marimo** to experiment live with WebAssembly, click **Open in molab** to preview a notebook and choose **Preview → Server** (sign in to run with server-side compute) for a cloud Python session against the full release, or download any `.py` notebook. Browser pressure examples include all 164 trials from four participants; participant and 3D scan examples cover all 95.
- **[Interactive plantar pressure dashboard](https://bmclab.github.io/ppds/examples/dashboard/dashboard.html)** — explore one pass or compare all recorded trials for a subject and condition directly in the browser (or download [examples/dashboard/dashboard.html](examples/dashboard/dashboard.html) and open it with an internet connection, or run locally with `uv run --locked marimo run examples/dashboard/dashboard.py`).
- **[Data Descriptor manuscript notebook](https://bmclab.github.io/ppds/paper/data_descriptor.html)** — view the saved participant summaries, tables, figures and technical validation from the 1.1.1 release without running code, or reproduce everything locally from [paper/data_descriptor.py](paper/data_descriptor.py) with `uv run --locked marimo edit paper/data_descriptor.py` (the full run takes several minutes).

### Install and run locally

Requires Python 3.12 or newer.

**Install the toolkit into an existing Python environment** (for scripts, Jupyter, or Google Colab—no clone required):

```bash
# With pip (latest main branch, or append @v0.4.0 for a tagged release)
python -m pip install git+https://github.com/BMClab/ppds.git

# With uv in another project
uv add git+https://github.com/BMClab/ppds.git
```

> **Note:** PPDS is not published on PyPI—`pip install ppds` installs an unrelated project. The underlying release reader ([`readdata`](https://pypi.org/project/readdata/)) is installed automatically from PyPI.

**Or clone the repository** to run the example notebooks and reproduce the Data Descriptor locally:

```bash
git clone https://github.com/BMClab/ppds.git
cd ppds
uv sync --locked
uv run marimo run examples/exploration.py
```

From a local checkout with pip instead of `uv`, run `python -m pip install .`.

**Read trials directly in Python** ([Python API](src/ppds/README.md)):

```python
from ppds import dataset as ds

ds.use_zenodo(24544934)
frames = ds.pressure_features("s031", "wc", 1)
peak = ds.peak_image("s031", "wc", 1)
```

For offline analysis, download the nine files from [Zenodo](https://doi.org/10.5281/zenodo.24544934) (479 MB total) and keep `scans.zip` intact. Set `PPDS_DATA` to the directory containing `metadata.json` or call `ds.use_local(directory)`.

## Coverage

See [Files, units and coordinates](data/README.md) for the file formats, units and coordinate conventions. Counts below show participants, with trials, contacts or footprints in parentheses.

| Data | Quiet standing | Walking, slow | Walking, comfortable | Walking, fast | Running, comfortable |
|---|---:|---:|---:|---:|---:|
| Plantar pressure over time (353 × 64 sensors; trials) | 95 (95) | 95 (950) | 95 (948) | 95 (949) | 37 (370) |
| Gait contacts (left / right) | – | 95 (2,572 / 2,543) | 95 (2,189 / 2,184) | 95 (1,922 / 1,870) | 37 (649 / 646) |
| Registered peak-pressure footprints (left / right) | – | 95 (2,572 / 2,543) | 95 (2,189 / 2,184) | 95 (1,922 / 1,870) | – |
| Frame-level pressure features (trials) | 95 (95) | 95 (950) | 95 (948) | 95 (949) | 37 (370) |
| Peak-pressure and pressure–time integral maps (trials or contacts) | 95 (95) | 95 (5,115) | 95 (4,373) | 95 (3,792) | 37 (1,295) |

Gait pressure is sampled at 100 Hz. Each standing recording contributes the final 10 seconds at 10 Hz. Pressure arrays use `(frame, y, x)`, with 353 × 64 sensors per frame. Each participant also has a left and a right foot and lower-leg mesh. See [Known issues](data/README.md#known-issues-ppds-111) for four running trials with swapped L/R labels (shifting running counts from 649 / 646 to 648 / 647), a suspected body-mass entry for `s094`, and one fast-walking contact with a pre-strike sliding trail.

The dataset is distributed under CC0 1.0 and the toolkit under the [MIT license](LICENSE).

Before publishing PPDS, we compared file formats and tools for reading the data and evaluated whether to provide a Python toolkit. We describe the alternatives we tested and the reasons for our choices in [Choosing how to publish a research dataset](https://github.com/BMClab/dataset-publication-study).

## How to cite

Cite the manuscript and dataset when you use the recordings or derived data. If you also use the Python toolkit or example notebooks, cite the software release alongside them.

- **Manuscript** — Fukuchi, R. K., Fukuchi, C. A., & Duarte, M. (2026). *Barefoot plantar pressure in gait and standing, and three-dimensional foot scans of 95 adults*. Manuscript submitted for publication.
- **Dataset** — Fukuchi, R., Fukuchi, C., & Duarte, M. (2026). *PPDS: plantar pressure data set* (v1.1.1). Zenodo. [10.5281/zenodo.24544934](https://doi.org/10.5281/zenodo.24544934)
- **Software** — Duarte, M., & Fukuchi, R. K. (2026). *Python toolkit and example notebooks for the plantar pressure data set (PPDS)* (v0.4.0). Zenodo. [10.5281/zenodo.24490656](https://doi.org/10.5281/zenodo.24490656)

The software DOI resolves to the latest release. The Zenodo page lists the DOI of each version.
