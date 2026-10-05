# SigFormer

SigFormer is a mutational-signature decomposition and analysis toolkit for SBS96 profiles. The repository contains the SigFormer model, synthetic benchmark generation, wrappers for comparison methods, and reproducible cohort-analysis notebooks for PCAWG and normal tissues.

## Repository layout

```text
SigFormer/
├── SigFormer/
│   ├── scripts/
│   │   ├── s01_Core.py          # Transformer model
│   │   ├── s02_Data.py          # SBS96/reference/data utilities
│   │   ├── s03_Util_train.py    # simulation + training utilities
│   │   ├── s04_Util_apply.py    # application utilities
│   │   ├── s05_Train.py         # training / fine-tuning entry point
│   │   ├── s06_wrapper.py       # SigFormer + comparison-method interfaces
│   │   ├── s07_bench_helper.py  # benchmark + reference-identifiability helpers
│   │   └── s09_bench_cli.py     # benchmark CLI
│   └── resource/                # local validation/model/reference resources
├── notebooks_no_anndata/        # one-to-one pandas-only notebook mirror
├── run_PCAWG/                   # demo to run PCAWG cohort
├── run_normal/                  # demo to run normal cohort
├── j00_data_generation_demo.ipynb
├── j01_1_benchmark_main_Dirichlet.ipynb
├── j01_2_benchmark_side_NB.ipynb
├── j01_3_benchmark_side_logistic_normal.ipynb
├── j01_4_benchmark_ext_Medo_SigFitTest.ipynb
├── j01_5_benchmark_ext_Jiang_900_cancer.ipynb
├── j02_demo_PCAWG.ipynb
└── j03_demo_normal.ipynb
```

## Installation

### A. CPU-only inference and Python workflows

CUDA, an NVIDIA driver, and GPU PyTorch are not required for pretrained inference.

```bash
mamba create -n SgF_cpu -y -c pytorch -c conda-forge \
    python=3.10 ipykernel jupyterlab pytorch=2.3 cpuonly \
    numpy pandas scipy scikit-learn matplotlib

conda activate SgF_cpu
python -m ipykernel install --user --name py_SgF_cpu
python -m pip install --no-deps -e ./
```

For UMAP/Leiden and the analysis notebooks:

```bash
mamba install -y -c conda-forge umap-learn leidenalg python-igraph scikit-misc seaborn
```

For the root AnnData notebooks, additionally install:

```bash
mamba install -y -c conda-forge anndata
```

If AnnData is not wanted, use the same-named notebook under `notebooks_no_anndata/`.

A minimal CPU check is:

```bash
python - <<'PY'
import torch, SigFormer
print("SigFormer:", SigFormer.__version__)
print("torch:", torch.__version__)
print("CUDA visible:", torch.cuda.is_available())
print("model:", SigFormer.DEFAULT_MODEL_PATH)
assert SigFormer.DEFAULT_MODEL_PATH.exists()
PY
```

### B. GPU full-training environment

If training a new model or finetuning the model is preferred, install pytorch with GPU:

```bash
mamba create -n SgF -y -c pytorch -c nvidia \
    python=3.10 ipykernel pytorch-gpu=2.3 \
    r-base=4.5.1 r-devtools r-remotes r-biocmanager r-rstan

conda activate SgF
python -m ipykernel install --user --name py_SgF
mamba install -y pandas matplotlib leidenalg scikit-misc scikit-learn umap-learn seaborn anndata
mamba install -y bioconda::sigprofilerassignment
python -m pip install --no-deps -e ./
```

### C. Other comparison methods

To use other methods, including: MuSiCal, SigProfilerAssignment, sigfit, sigLASSO, or signature.tools.lib, follow instructions below to install needed dependencies.

```bash
mamba install -y -c conda-forge -c bioconda \
    bioconductor-variantannotation bioconductor-summarizedexperiment \
    bioconductor-bsgenome bioconductor-bsgenome.hsapiens.ucsc.hg38 \
    bioconductor-bsgenome.hsapiens.1000genomes.hs37d5 r-factoextra
```

Then, in R:

```r
remotes::install_github("gersteinlab/siglasso", upgrade = "never")
remotes::install_github("kgori/sigfit", upgrade = "never", build_vignettes = FALSE)
remotes::install_github("Nik-Zainal-Group/signature.tools.lib", dependencies = TRUE, upgrade = "never")
```

MuSiCal:

```bash
python -m pip install --no-deps git+https://github.com/parklab/MuSiCal.git
```

## Simulated-data benchmarks

`j00_data_generation_demo.ipynb` demonstrates the shared simulation machinery. The `j01_*` notebooks then cover the paired native simulator, independent NB/Gamma-Poisson simulator, independent logistic-normal/Gaussian simulator, external Medo/SigFitTest benchmark, and published900/three-reference benchmark.

The command-line benchmark runner uses the same wrappers/helpers:

```bash
sigformer-benchmark \
    --mode no_ood \
    --depth-bin 1000-4000 \
    --noise-bin 0.95-1.00 \
    --compo-bin 1.0 \
    --n-samples 12 \
    --methods SgF_raw,SgF
```

The benchmark is designed in four modes:

1. `no_OOC`
2. `random_OOC`
3. `titration_COSMIC`
4. `titration_OOC`

## Wrapper names and method tags

Short tags are used only for compact internal identifiers such as UMAP columns. Logs and figure labels use full method names.

| Tag | Full name |
| --- | --- |
| `SgF` | SigFormer, refined by default |
| `Mus` | MuSiCal |
| `SPA` | SigProfilerAssignment |
| `sft` | sigfit |
| `sLS` | sigLASSO |
| `stl` | signature.tools.lib |

`R_env=None` resolves to the currently active Conda environment through `CONDA_DEFAULT_ENV`. Therefore, when Python is launched from `conda activate SgF`, `R_env=None` has the same effect as `R_env="SgF"`.

## PCAWG and normal-tissue manuscript workflows

`j02_demo_PCAWG.ipynb` and `j03_demo_normal.ipynb` contain the complete manuscript downstream workflows. Both notebooks default to:

```python
USE_CACHE = True
```

This loads the preserved inference outputs for speed. Setting `USE_CACHE = False` reruns the available methods through the original wrapper interfaces. The notebooks includes the manuscript reconstruction comparisons, UMAP/Leiden geometry, signature-composition dot/stacked plots, cohort-specific analyses, replacement tests, and residual analyses. 

## Pretrained inference on your own SBS96 dataset

Input counts are a pandas DataFrame with samples as rows and SBS96 contexts as columns. The reference is signatures as rows and the same SBS96 contexts as columns.

```python
import pandas as pd
from SigFormer import DEFAULT_MODEL_PATH
from SigFormer.scripts import s02_Data as data
from SigFormer.scripts.s06_wrapper import CLASS_wrapper_SigFormer

X = pd.read_csv("my_SBS96_counts.tsv", sep="\t", index_col=0)
R = pd.read_csv("SigFormer/resource/r_COSMIC_v3.4_SBS_GRCh38.tsv", sep="\t", index_col=0)
R = data.standardize_refsig(R)

model = CLASS_wrapper_SigFormer(str(DEFAULT_MODEL_PATH), device="cpu", simplex="softmax", refine=True)
composition, reconstruction, ood = model(X, R)
raw_composition, raw_reconstruction, raw_ood = model.predict_raw(X, R)
```

## Quick identifiability check for a custom reference

A new or de-novo signature can be nearly collinear with an existing signature even when its biological interpretation is different. To examine whether the reference set is identifiable, do a quick test with the identifiability check.

```python
import pandas as pd
from SigFormer.scripts import s02_Data as data
from SigFormer.scripts import s07_bench_helper as bench

R = pd.read_csv("my_custom_reference.tsv", sep="\t", index_col=0)
R = data.standardize_refsig(R)

qc = bench.reference_identifiability_check(
    R,
    focus_signatures=["my_deNovo_signature"],
    geometry_threshold=0.85,
    titer_steps=(0.25, 0.50, 1.00),
    n_reps=3,
    random_state=19970717,
)

print(qc["pairs"].head())       # closest reference pairs and cosine similarity
print(qc["recovery"])           # simulated self-recovery, leakage, MAE, top-1 recovery
```

By default, simulation is restricted to signatures whose nearest-reference cosine exceeds the geometry threshold, plus explicitly requested `focus_signatures`, so the check is cheap enough to use before a custom-reference analysis. `simulation_flag=True` is a warning about reference identifiability, not a declaration that either signature is biologically invalid.

## Fine-tuning on COSMIC + de-novo signatures

Fine-tuning uses the same trainer and the same model class. Build a replacement fundamental reference, then initialize from the released checkpoint:

```python
import pandas as pd
from SigFormer.scripts import s02_Data as data

R = pd.read_csv("SigFormer/resource/r_COSMIC_v3.4_SBS_GRCh38.tsv", sep="\t", index_col=0)
R = data.standardize_refsig(R)
new_sig = pd.read_csv("my_deNovo_SBS96.tsv", sep="\t", index_col=0).iloc[0]
R.loc["my_deNovo_signature"] = new_sig.reindex(R.columns).to_numpy(float)
R = data.standardize_refsig(R)
R.to_csv("custom_reference.tsv", sep="\t")
```

Then run a short continuation, for example 10 epochs:

```bash
python -m SigFormer.scripts.s05_Train \
    --out_dir run_train/finetune_custom \
    --device cuda \
    --seed 19970717 \
    --pretrained SigFormer/resource/sigformer_v9_epoch_1600.pt \
    --reference_path /absolute/path/custom_reference.tsv \
    --n_eps 10 \
    --lr_base 5e-5 \
    --lr_warm_ep 1 \
    --lr_cool_ep 10 \
    --save_every 5
```

## Training from scratch

Training uses the same `s05_Train.py`. A fundamental reference can be supplied with `--reference_path`.

```bash
python -m SigFormer.scripts.s05_Train \
    --out_dir run_train/custom_reference \
    --device cuda \
    --seed 19970717 \
    --reference_path /absolute/path/custom_reference.tsv \
    --n_eps 500 \
    --n_bch 1000 \
    --bch_size 64 \
    --lr_base 4e-4
```

The reference file may use either the normal COSMIC-style SBS96 table or SigFormer's internal `signatures x 96 contexts` layout. `--reference_paths` accepts comma-separated references and merges signature rows while keeping the first occurrence of duplicate names.


## Data and licensing

See `THIRD_PARTY_DATA.md` before publishing bundled COSMIC/reference/cohort/model resources. The root MIT license applies to SigFormer project source code; it does not override third-party data or model-training terms.
