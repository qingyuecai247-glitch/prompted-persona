# Environment provenance

## CPU workflows

Use [the demo requirements](../requirements/demo.txt) for the synthetic example, [analysis requirements](../requirements/analysis.txt) for Python analyses, or [the Conda environment](../requirements/environment.yml) for Python and R. The [Figure 6 v7 statistics](../requirements/sae_cpu.txt) use only NumPy and pandas. These CPU workflows require no GPU.

## Historical SAE hardware

A laboratory server record from 13 December 2025 identifies an Inspur NF5468M6 with three NVIDIA A40 GPUs (48 GB each, 46,068 MiB reported per GPU). The NVIDIA driver was 535.261.03. The CUDA 12.2 value in `nvidia-smi` describes driver support and does not identify the installed CUDA toolkit. Early SAE experiments used Python 3.10. The record does not establish the minimum GPU count or the devices used for every subsequent run.

## Model and SAE weights

The three completed July 2026 v7 shard logs identify Meta-Llama-3.1-8B Base and a layer-16 SAE. The repository configuration names `THU-KEG/OpenSAE-LLaMA-3.1-Layer_16`. Historical project notes give the short SAE revision `6e966594`. The completed logs do not independently establish that revision or the exact base-model weight hash.

## Server software snapshot

The reviewer archive contains `code/04_sae/environment_server_snapshot_20260831.txt`, identical to the pip freeze retained with the v7 logs. The snapshot is dated 31 August 2026, after the July runs.

| Package | Recorded version |
| --- | --- |
| PyTorch | `2.4.1+cu121` |
| Transformers | `4.44.1` |
| Accelerate | `1.14.0` |
| Triton | `3.0.0` |
| NumPy | `2.4.6` |
| pandas | `3.0.3` |
| OpenSAE source | `978f094a7e2c6e0b09566fa35d6ead42110d5a35` |

The OpenSAE commit identifies the software. SAE weights have a separate revision. The PyTorch build tag `cu121` refers to CUDA 12.1 and is distinct from the driver capability reported above.

The snapshot contains machine-specific dependencies and is unsuitable as a portable installation file. The exact Linux distribution and release, Python version and package versions for each July run remain unverified. Full GPU generation has not been rerun for this documentation update.
