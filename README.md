# SigFormer

SigFormer is a mutational-signature decomposition and analysis toolkit for SBS96 profiles. The repository contains the SigFormer model, synthetic benchmark generation, wrappers for comparison methods, and reproducible cohort-analysis notebooks for PCAWG and normal tissues.

## Repository layout

- `SigFormer/scripts/` contains the numbered model, simulation, training, analysis, wrapper and benchmark modules.
- `SigFormer/resource/` contains the pretrained checkpoint, COSMIC v3.4 profiles and two cohort folders, `PCAWG/` and `normal/`. Each includes SBS96 counts, annotations, reference data, exposures and archived geometry.
- Run the eight notebooks from the repository root.

## Installation

Use a fresh Python 3.12 environment. Cached cohort analyses do not require R. For GPU training, install a CUDA-compatible PyTorch build first.

```bash
python -m pip install -e ".[analysis]"
python -m jupyter lab
```

### Optional comparison methods

Install these only to rerun comparisons. Install SigProfilerAssignment with pip and R with the remotes package before running the R commands.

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

`j00_train_n_finetune_guide.ipynb` demonstrates the shared simulation machinery. The `j01_*` notebooks then cover the paired native simulator, independent NB/Gamma-Poisson simulator, independent logistic-normal/Gaussian simulator, external Medo/SigFitTest benchmark, and published900/three-reference benchmark.

The two external benchmarks (j01_4 and j01_5) clone SigFitTest and the Jiang benchmark on first use. They require Git and network access.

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

`conda_env=None` resolves to the currently active Conda environment through `CONDA_DEFAULT_ENV`. Therefore, when Python is launched from `conda activate SgF`, `conda_env=None` has the same effect as `conda_env="SgF"`.

## PCAWG and normal-tissue manuscript workflows

`j02_demo_PCAWG.ipynb` and `j03_demo_normal.ipynb` contain the complete manuscript downstream workflows. Both notebooks default to:

```python
USE_CACHE = True
```

With `REPLAY = USE_CACHE`, both notebooks load exposures and the original coordinates and Leiden labels from `embedding.tsv`. PCAWG official and MuSiCal published use their own archived coordinates. Set `REPLAY = False` to refit geometry. Set both flags to False to rerun inference as well. Software versions and random seeds may change UMAP layouts and Leiden assignments.

Outputs go to `run_PCAWG/` or `run_normal/`. Exposure tables and UMAP plots stay at the top level. Numbered subdirectories hold raw exports (`1_raw`), geometry (`2_UMAP`) and analyses under the selected grouping (`3_cluster_by_<group>`). Default Leiden resolutions are 2.0 for PCAWG and 1.2 for normal tissues.

## Pretrained inference on your own SBS96 dataset

Input counts are a pandas DataFrame with samples as rows and SBS96 contexts as columns. The reference is signatures as rows and the same SBS96 contexts as columns.

```python
import pandas as pd
from SigFormer import DEFAULT_MODEL_PATH
from SigFormer.scripts import s02_Data as s02_data
from SigFormer.scripts import s06_wrapper as s06_wrap

X = pd.read_csv("my_SBS96_counts.tsv", sep="\t", index_col=0)
R = pd.read_csv("SigFormer/resource/r_COSMIC_v3.4_SBS_GRCh38.tsv", sep="\t", index_col=0)
R = s02_data.standardize_refsig(R)

model = s06_wrap.CLASS_wrapper_SigFormer(str(DEFAULT_MODEL_PATH), device="cpu", simplex="softmax", refine=True)
composition, reconstruction, ood = model(X, R)
raw_composition, raw_reconstruction, raw_ood = model.predict_raw(X, R)
```

## Quick identifiability check for a custom reference

A new or de-novo signature can be nearly collinear with an existing signature even when its biological interpretation is different. To examine whether the reference set is identifiable, do a quick test with the identifiability check.

```python
import pandas as pd
from SigFormer.scripts import s02_Data as s02_data
from SigFormer.scripts import s07_bench_helper as s07_bench

R = pd.read_csv("my_custom_reference.tsv", sep="\t", index_col=0)
R = s02_data.standardize_refsig(R)

qc = s07_bench.reference_identifiability_check(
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
from SigFormer.scripts import s02_Data as s02_data

R = pd.read_csv("SigFormer/resource/r_COSMIC_v3.4_SBS_GRCh38.tsv", sep="\t", index_col=0)
R = s02_data.standardize_refsig(R)
new_sig = pd.read_csv("my_deNovo_SBS96.tsv", sep="\t", index_col=0).iloc[0]
R.loc["my_deNovo_signature"] = new_sig.reindex(R.columns).to_numpy(float)
R = s02_data.standardize_refsig(R)
R.to_csv("custom_reference.tsv", sep="\t")
```

Use 3 warm-up, 37 steady and 10 cool-down epochs with the final random OOC settings. Compare held-out recovery before and after adaptation.

```bash
python -m SigFormer.scripts.s05_Train \
    --out_dir run_train/finetune_custom --device cuda --seed 19970717 \
    --pretrained SigFormer/resource/sigformer_v9_epoch_1600.pt --reference_path custom_reference.tsv \
    --n_eps 50 --n_bch 1000 --bch_size 64 --lr_base 5e-5 --lr_warm_ep 3 --lr_cool_ep 10 \
    --ood_clean_ep 0 --ood_ramp_end_ep 1 --save_every 5 \
    --n_mock 5000 --n_mock_leaveout 200 --n_cosmic_per_batch 50 --n_seen_denovo_per_batch 50 \
    --basis_perturb_conc 2000 --basis_perturb_mix 0.02 --basis_perturb_mix_denovo 0.10 \
    --pcOOD_cosmic_fraction 0.25 --ood_stable_rate 0.50 --ood_min_compo 0.05
```

## Training from scratch

The recorded run used COSMIC v3.5 GRCh38 (97 signatures). Download this additional file from [COSMIC](https://cancer.sanger.ac.uk/signatures/downloads/) to the path below. The bundled v3.4 profiles are for evaluation. The command reproduces the training settings. Exact checkpoint equality has not been verified.

```bash
python -m SigFormer.scripts.s05_Train \
    --out_dir run_train/pretrain --device cuda --seed 1340609446 \
    --reference_path SigFormer/resource/COSMIC_v3.5_SBS_GRCh38.txt \
    --n_eps 1600 --n_bch 2000 --bch_size 64 --lr_base 5e-4 --lr_warm_ep 5 --lr_cool_ep 1200 \
    --model_d_model 128 --model_n_heads 8 --model_smp_n_lyr 1 --model_ref_n_lyr 3 \
    --model_smp_ref_n_lyr 2 --simplex entmax --ood_clean_ep 80 --ood_ramp_end_ep 200 \
    --n_mock 5000 --n_mock_leaveout 200 --n_cosmic_per_batch 50 --n_seen_denovo_per_batch 50 \
    --basis_perturb_conc 2000 --basis_perturb_mix 0.02 --basis_perturb_mix_denovo 0.10 \
    --pcOOD_cosmic_fraction 0.25 --ood_stable_rate 0.50 --ood_min_compo 0.05
```

## Data and licensing

The MIT license applies to project code. Check upstream redistribution terms before publishing the bundled data and derivatives.

* Obtain [PCAWG SBS counts](https://www.synapse.org/Synapse:syn11726620) and [official exposures](https://www.synapse.org/Synapse:syn11738669) from Synapse and published MuSiCal inputs from [Jin et al., Supplementary Table 4](https://doi.org/10.1038/s41588-024-01659-0). The PCAWG notebook expects `df_exp_PCAWG_official.tsv`, `df_exp_MuSiCal_published.tsv`, `external_df_ref_COSMIC_v3.0_SBS_GRCh37.tsv` and `external_df_ref_MuSiCal_customized.tsv`.
* Normal tissue sources and supplementary tables are [Machado](https://doi.org/10.1038/s41586-022-05072-7), [Nishimura](https://doi.org/10.1038/s41586-023-06333-9), [Lee-Six](https://doi.org/10.1038/s41586-019-1672-7), [Blokzijl](https://doi.org/10.1038/nature19768), [Kuijk](https://doi.org/10.1038/s41467-022-33663-5) and [Brunner](https://doi.org/10.1038/s41586-019-1670-9). The residual comparison requires `R_LeeSix_de_novo.tsv` with SBSD.
