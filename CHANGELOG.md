# Changelog

## v8.3 - 2026-10-04

- Restored the complete v8.0 PCAWG and normal-tissue manuscript notebook workflows while keeping v8.3's cache-first standardized analysis interface.
- Preserved all seven cohort inference interfaces: SigFormer raw/refined, MuSiCal, SigProfilerAssignment, sigfit, sigLASSO, and signature.tools.lib.
- Rebuilt the notebook set as nine AnnData root notebooks plus nine same-named pandas-only mirrors with no AnnData dependency.
- Retained the five reviewer benchmark workflows and their benchmark aggregation notebook.
- Added `reference_identifiability_check(...)` to the existing benchmark helper. It combines pairwise reference geometry with the existing titration simulator to flag confusable custom/de-novo signatures.
- Added preferred training aliases `--reference_path` and `--reference_paths` while retaining `--cosmic_path` and `--cosmic_paths` for backward compatibility.
- Formalized pretrained custom-reference fine-tuning using the existing `--pretrained` training path; no new model architecture or alternate trainer was introduced.
- Extended the reference loader to accept both standard COSMIC-style tables and SigFormer's internal signatures-by-SBS96 format.
- Removed the discontinued cohort-specific workflow and its generated result tree from the release.
- Removed nested repository metadata from bundled external benchmark code and removed remaining lab-specific notebook paths/helpers.
- Bumped the package version to 8.3.0 and expanded release validation for manuscript hashes, paired notebooks, identifiability diagnostics, fine-tuning, package install, and v8.0 numerical regression.

## v8.2 - 2026-10-03

- Cleaned synthetic-data, training, application, wrapper, and benchmark utilities.
- Added reviewer-requested paired, NB/Gamma-Poisson, logistic-normal/Gaussian, Medo/SigFitTest, and published900/three-reference benchmarks.
- Restored a deterministic v8.0-compatible `--smoke` training regression mode.
- Added CPU-only installation guidance and canonicalized the released checkpoint path.
- Removed lab-specific Python/Conda paths and restored the complete v8.0 PCAWG/normal manuscript-result trees in the validation handoff.
