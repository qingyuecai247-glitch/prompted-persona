# Environment provenance

## CPU workflows

Use [the demo requirements](../requirements/demo.txt) for the synthetic example, [analysis requirements](../requirements/analysis.txt) for Python analyses, or [the Conda environment](../requirements/environment.yml) for Python and R. The [Figure 6 v7 statistics](../requirements/sae_cpu.txt) use only NumPy and pandas. These CPU workflows require no GPU.

## SAE hardware and operating system

Hardware records from 13 December 2025 and 25 December 2026 agree on three NVIDIA A40 GPUs (48 GB per GPU), NVIDIA driver 535.261.03 and driver-reported CUDA 12.2. The 25 December 2026 check reported Ubuntu 20.04.1 LTS and Python 3.12.13 in the OpenSAE environment. The CUDA value reported by the driver does not identify the installed toolkit. These records do not establish the minimum GPU count or the exact software versions for each July 2026 run.

## Model and SAE weights

The three completed July 2026 v7 shard logs identify Meta-Llama-3.1-8B Base and a layer-16 SAE. The repository configuration names `THU-KEG/OpenSAE-LLaMA-3.1-Layer_16`. Historical project notes give the short SAE revision `6e966594`. The completed logs do not independently establish that revision or the exact base-model weight hash.

## Server software snapshot

The archived V7 package snapshot is dated 31 August 2026, after the July runs. Selected core package versions are listed below; the full server snapshot is not published here.

| Package | Recorded version |
| --- | --- |
| PyTorch | `2.4.1+cu121` |
| Transformers | `4.44.1` |
| Accelerate | `1.14.0` |
| Triton | `3.0.0` |
| NumPy | `2.4.6` |
| pandas | `3.0.3` |
| SciPy | `1.18.0` |
| scikit-learn | `1.9.0` |
| safetensors | `0.8.0` |
| huggingface-hub | `0.36.2` |
| tokenizers | `0.19.1` |
| PyYAML | `6.0.3` |
| ModelScope | `1.38.1` |
| UMAP-learn | `0.5.12` |
| OpenSAE source | `978f094a7e2c6e0b09566fa35d6ead42110d5a35` |

The OpenSAE commit identifies the software. SAE weights have a separate revision. The PyTorch build tag `cu121` refers to CUDA 12.1 and is distinct from the driver capability reported above.

The archived snapshot contains machine-specific dependencies and is unsuitable as a portable installation file. The exact Linux distribution, Python version and package versions on each July run date remain unverified. Full GPU generation has not been rerun for this documentation update.
