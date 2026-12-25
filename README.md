# Prompted Persona

Code for **Language model personas express traits despite attenuated person–situation dynamics**.

## Four places to look

| Folder | Purpose | Start here |
| --- | --- | --- |
| generation/ | Create personas and generate LLM questionnaire responses | generation/README.md |
| analysis/ | Behavioural statistics: PCA geometry, factor structure, reliability and random slopes | geometry.py, factor_model.R, reliability.R, random_slopes.py |
| sae/ | SAE validation/extraction, representations and interventions | pipeline.py, representations.py, interventions.py |
| figures/ | Main figures and Supplementary plots | figure2.py through figure6.py; Figure4 is produced by analysis/reliability.R |

**Use run.py at repository root to choose a task.** You do not need to navigate nested numbered directories.

## System requirements and installation

### Synthetic demo

A standard CPU computer is sufficient. The demo needs no GPU, API key or study data. The demo and its four cluster tests passed on Debian GNU/Linux 13 (x86-64) and macOS 26.6 (arm64) with Python 3.12.16, NumPy 2.3.5, pandas 2.2.3, SciPy 1.17.0 and scikit-learn 1.8.0. These versions describe the demo checks only. The demo itself imports NumPy and pandas.

From the repository root, with Python 3.12 installed, run the following in a Linux or macOS shell.

```sh
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements/demo.txt
python scripts/demo_cluster.py
python -m unittest discover -s tests -p 'test_figure2_cluster.py' -v
```

**Installation time.** Creating the environment and installing the demo packages with the pip cache disabled took about 23 seconds on the Mac. This excludes installing Python and downloading the repository. Network speed and wheel availability affect installation time.

**Expected output.** The script reads [the synthetic CSV](examples/synthetic_cluster_profiles.csv), prints JSON and writes the same result to `outputs/demo_cluster/summary.json`. Expect 48 observations from 12 people, a mean near `[0.169684, 0.040853]`, a 2 × 2 person-cluster covariance matrix and coordinate-wise 95% percentile intervals from 1,999 whole-person bootstrap draws (seed 20261022). The rows of `coordinate_percentile95` give the lower and upper bounds, respectively. The test command should report four tests and `OK`.

**Demo runtime.** The script took about 0.6 seconds on the Debian CPU system. On the Mac it took 10.6 seconds on first launch and 0.4 seconds on a repeat run. These times exclude installation and tests.

### Study workflows

For CPU analysis, use a separate Python 3.11+ environment. From the repository root, run:

```sh
python3 -m venv .analysis-venv
source .analysis-venv/bin/activate
python -m pip install -r requirements.txt
python run.py --help
```

- [Analysis dependencies](requirements/analysis.txt) include factor-analyzer for factor diagnostics and umap-learn and adjustText for SAE projections. Run `python -m sae.umap --help` from the repository root to avoid shadowing the installed umap package.
- For R analyses, run `conda env create -f requirements/environment.yml` and `conda activate linguistic-persona` to use the combined Python and R 4.4 environment. For Figure 3 PDF/PNG export, install Node.js and run `npm install` using [package.json](package.json).
- For generation clients, run `python -m pip install -r requirements/generation.txt`. Proprietary models require API access. Full local open-weight inference, hidden-state extraction and SAE perturbations require compatible GPUs and model weights. The SAE pipeline also uses PyTorch, Transformers, Accelerate, huggingface-hub, OpenSAE and PyYAML for YAML configuration. See [environment provenance](docs/ENVIRONMENT_PROVENANCE.md) for the server package snapshot, model identifiers and limits of the run records.
- For Figure 6 v7 statistics alone, use `python -m pip install -r requirements/sae_cpu.txt`. Full reproduction requires the separate reviewer archive. The demo timings and test results do not cover these workflows.

### SAE hardware and software environment

The synthetic demo and CPU-based statistical analyses require no GPU. The laboratory server had three NVIDIA A40 GPUs (48 GB per GPU). The 25 December 2026 server check confirmed Ubuntu 20.04.1 LTS, NVIDIA driver 535.261.03, driver-reported CUDA 12.2 and Python 3.12.13 in the OpenSAE environment. This describes the available hardware and checked environment, not a minimum GPU count.

The archived V7 environment snapshot dated 31 August 2026 records PyTorch `2.4.1+cu121` (CUDA 12.1 build), Transformers `4.44.1`, Accelerate `1.14.0` and the exact OpenSAE software revision. See [environment provenance](docs/ENVIRONMENT_PROVENANCE.md) for additional core package versions. The snapshot postdates the July 2026 runs, and the December check is later still; the exact per-run software versions remain unverified. Full GPU workloads have not been rerun for this documentation update.

## Run on your own data

For a CSV with one response per row and columns Q1 through Q60 in BFI-2 item order, run the following command. It adds five domain scores to a new CSV. See [scoring instructions](docs/BFI2_SCORING.md) for accepted values and item ordering.

```sh
python generation/score_bfi2.py --input /path/to/item_responses.csv --output /path/to/rescored.csv
```

## Generate data

Configure model endpoint/credentials and input/output locations with environment variables (see generation/README.md and .env.example), then run only the required stage:

```sh
python run.py generate-personas
python run.py assess-traits
python run.py generate-responses
```

These stages invoke external models; installing dependencies and running statistical commands does not launch generation.

## Reproduce figures

Point to the separately supplied reviewer archive:

```sh
python run.py figure2 --data-root /path/to/reviewer_archive/code/data/raw
python run.py figure3 --reference-root /path/to/reviewer_archive/code/data/reference
python run.py figure4 --data-root /path/to/reviewer_archive/code/data/raw --reference-root /path/to/reviewer_archive/code/data/reference
python run.py figure5 --reference-root /path/to/reviewer_archive/code/data/reference
python run.py figure6 --reference-root /path/to/reviewer_archive/code/data/reference
```

Use --output-root to choose where results are written. Figure3 creates SVG; scripts/export_figure3.cjs additionally exports PDF/PNG.

## Reproduce statistical results

```sh
python run.py figure2-cluster --data-root /path/to/reviewer_archive/code/data/raw
python run.py figure6-v7-statistics --reference-root /path/to/reviewer_archive/code/data/reference
```

Figure2 inference uses 199,999 whole-person draws, seed 20261021. Figure6d uses three formal v7 shards and 5,000 crossed-bootstrap draws, seed 20260720. Figure redraws and statistical computations are separate tasks. See docs/PAPER_CODE_MAP.md for detailed correspondence.

## Supporting folders

- data/: instructions for external raw and reference inputs.
- config/: paths and Figure2 dataset mapping.
- requirements/: analysis, generation and SAE CPU dependencies.
- scripts/: small export/demo helpers.
- tests/: offline checks.
- examples/: synthetic input.
- outputs/: generated results (ignored by Git).
- docs/: paper-to-code map and environment/configuration notes.

Human source: Kuper et al.(2024), https://doi.org/10.1037/pspp0000473 ; https://osf.io/4ps29/ . Third-party terms apply. Set service credentials and local assets yourself; no private server configuration is included. Original project source code is released under the [MIT License](LICENSE). Third-party code, model and SAE weights, datasets and other separately licensed materials remain subject to their respective terms; see [LICENSE_NOTICE.md](LICENSE_NOTICE.md).

## BFI-2 scoring

Full 60-item domain scoring is shared by the generation clients. See [scoring instructions](docs/BFI2_SCORING.md). Existing item-level CSVs can be rescored with generation/score_bfi2.py.
