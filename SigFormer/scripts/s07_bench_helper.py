#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Benchmark helpers for SigFormer.

Design rules: one benchmark bank, one per-batch pool, explicit model calls, deterministic
folder layout, deterministic reading. Method wrappers live in ``s06_wrapper``.
"""

from __future__ import annotations

import copy
import datetime as _dt
import hashlib
import inspect
import json
import math
import os
import pickle
import random
import re
import time
import warnings
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple, Union

from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from pandas.api.types import CategoricalDtype
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import matplotlib.ticker as mticker
from matplotlib.colors import to_hex, to_rgb
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter
from scipy.cluster.hierarchy import linkage, leaves_list, optimal_leaf_ordering
from scipy.optimize import minimize
from scipy.sparse import csr_matrix, eye, save_npz
from scipy.spatial.distance import cdist, pdist, squareform
from scipy.stats import spearmanr
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score, silhouette_score
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.neighbors import NearestNeighbors

try:
    from tqdm.auto import tqdm
except Exception:  # tqdm is optional; existing workflows remain unchanged without it.
    tqdm = None


from . import s02_Data as data_v9
from . import s04_Util_apply as SgF_util
from .s06_wrapper import (
    R_env,
    CLASS_wrapper_MuSiCal,
    CLASS_wrapper_SigFormer,
    CLASS_wrapper_SigProfilerAssignment,
    CLASS_wrapper_sigfit,
    CLASS_wrapper_SigLASSO,
    CLASS_wrapper_sig_tool_lib,
)

ensure_dir = SgF_util.ensure_dir


# ============================================================================
# Benchmark configuration and deterministic path helpers
# ============================================================================

METHOD_ORDER = ["SgF_raw", "SgF", "Mus", "SPA", "sft", "sLS", "stl"]
METHOD_LABELS = {
    "SgF_raw": "SigFormer raw",
    "SgF": "SigFormer",
    "Mus": "MuSiCal",
    "SPA": "SigProfilerAssignment",
    "sft": "sigfit",
    "sLS": "sigLASSO",
    "stl": "signature.tools.lib",
}
METHOD_COLORS = {
    "SigFormer raw": "#9ecae1",
    "SigFormer": "#6da6ce",
    "MuSiCal": "#ffac62",
    "SigProfilerAssignment": "#e47273",
    "sigfit": "#b4918a",
    "sigLASSO": "#eda6d7",
    "signature.tools.lib": "#d3d46f",
}
OOD_PRED_METHODS = ["SgF_raw", "SgF", "sLS", "stl"]
INTEGER_INPUT_METHODS = {"SPA", "sft", "sLS", "stl"}
BENCHMARK_MODES = ["no_ood", "random", "cosmic_titration", "ood_titration"]
MODE_ALIASES = {"denovo_titration": "ood_titration", "no_OOC": "no_ood", "random_OOC": "random", "titration_COSMIC": "cosmic_titration", "titration_OOC": "ood_titration"}


def log_msg(message, verbose=True):
    if verbose:
        stamp = _dt.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        print(f"[{stamp}] {message}", flush=True)

def normalize_mode(mode: str) -> str:
    mode = str(mode)
    return MODE_ALIASES.get(mode, mode)


def stable_seed(base_seed=0, *parts) -> int:
    txt = "|".join([str(base_seed)] + [str(x) for x in parts])
    return int(hashlib.md5(txt.encode("utf-8")).hexdigest()[:8], 16) % (2**31 - 1)


_sample_seed = stable_seed


def parse_ref_size(text_or_dict) -> Dict[str, int]:
    if isinstance(text_or_dict, dict):
        return {str(k).upper(): int(v) for k, v in text_or_dict.items()}
    out = {"COSMIC": 80, "MOCK": 20}
    if text_or_dict:
        out = {}
        for part in str(text_or_dict).split(","):
            if part.strip():
                k, v = part.split(":", 1)
                out[k.strip().upper()] = int(v)
    return out


def parse_steps(text_or_steps) -> List[float]:
    if isinstance(text_or_steps, (list, tuple, np.ndarray)):
        return [float(x) for x in text_or_steps]
    return [float(x) for x in str(text_or_steps).replace(" ", "").split(",") if x != ""]


def parse_signatures(text) -> List[str]:
    if text is None:
        return ["auto"]
    text = str(text).strip()
    if text in {"", "auto", "all_cosmic"}:
        return [text or "auto"]
    return [x for x in text.replace(";", ",").replace(" ", ",").split(",") if x]


def cosmic_version_label(cosmic_version="v3.4") -> str:
    s = str(cosmic_version)
    return s if s.startswith("v") else f"v{s}"


def benchmark_root(date_tag=None, cosmic_version="v3.4", base_dir=".") -> Path:
    day = date_tag or _dt.datetime.now().strftime("%Y%m%d")
    return Path(base_dir) / f"benchmark_{day}_COSMIC_{cosmic_version_label(cosmic_version)}"


def condition_slug(noise_bin, depth_bin, active_bin, compo_bin) -> str:
    return f"condition_noise-{noise_bin}_depth-{depth_bin}_active-{active_bin}_compo-{compo_bin}"


def condition_path(root, mode, noise_bin, depth_bin, active_bin, compo_bin, signature=None) -> Path:
    mode = normalize_mode(mode)
    active = active_bin if mode in {"no_ood", "random"} else "NA"
    path = Path(root) / f"mode_{mode}" / condition_slug(noise_bin, depth_bin, active, compo_bin)
    if mode == "cosmic_titration" and signature not in {None, "", "auto", "all_cosmic"}:
        path = path / str(signature)
    return path


def MAKE_config_batch(mode="no_ood", BSize=64, depth_bin="401-7000", noise_bin="0.90-0.95", compo_bin=1.0,
                      active_bin="1-3", REF_size=None, pcNOM=0.30, random_ood_frac=0.30,
                      random_ood_max_compo=0.60, titer_steps=None, titer_std=0.05, titer_nsmps=10,
                      **kwargs):
    mode = normalize_mode(mode)
    cfg = copy.deepcopy(data_v9.DEFAULT_CONFIG_SINGLE)
    cfg.update(dict(mode=mode, BSize=int(BSize), pcNOM=float(pcNOM), pcOOD=0.0,
                    random_ood_frac=float(random_ood_frac), random_ood_max_compo=float(random_ood_max_compo),
                    titer_std=float(titer_std), titer_nsmps=int(titer_nsmps)))
    cfg["REF_size"] = parse_ref_size(REF_size or cfg.get("REF_size", {"COSMIC": 50, "MOCK": 50}))
    cfg["DEPTH"] = {str(depth_bin): 1}
    cfg["ACTVE"] = {str(active_bin): 1}
    cfg["COMPO"] = {float(compo_bin): 1}
    default_noise = data_v9.DEFAULT_CONFIG_SINGLE.get("NOISE", {})
    cfg["NOISE"] = {str(noise_bin): float(default_noise.get(str(noise_bin), kwargs.get("noise_alpha", 500.0)))}
    cfg["titer_steps"] = parse_steps(titer_steps if titer_steps is not None else [0, 0.05, 0.1, 0.15, 0.2, 0.3, 0.4, 0.5, 0.6])
    cfg["ood_min_compo"] = float(kwargs.get("ood_min_compo", 0.03))
    cfg["titration_bg_active"] = kwargs.get("titration_bg_active", "1-10")
    cfg["denovo_source"] = kwargs.get("denovo_source", "leaveout_mock")
    cfg["titer_signature"] = kwargs.get("titer_signature", None)
    cfg["noise_in_band_min"] = float(kwargs.get("noise_in_band_min", 0.90))
    cfg["ref_mask_policy"] = "full_reference_except_ood"
    cfg["cosmic_version"] = kwargs.get("cosmic_version", "v3.4")
    return cfg


# ============================================================================
# Reference-bank construction and benchmark data generation
# ============================================================================


def load_or_build_bank(cosmic_path=None, cosmic_version="v3.4", n_mock=1000, random_state=2026,
                       cache_path=None, verbose=True, **mock_kwargs):
    cache = None if cache_path is None else Path(cache_path)
    if cache is not None and cache.exists():
        log_msg(f"Loading reference bank cache: {cache}", verbose)
        with open(cache, "rb") as f:
            bank, M_bank = pickle.load(f)
        log_msg(f"Loaded bank: n_ref={bank.shape[0]}, n_context={bank.shape[1]}", verbose)
        return bank, M_bank
    log_msg(f"Building reference bank: COSMIC={cosmic_version_label(cosmic_version)}, n_mock={int(n_mock)}, seed={random_state}", verbose)
    df_COSMIC = data_v9.get_COSMIC(version=cosmic_version_label(cosmic_version), path=cosmic_path)
    bank, M_bank = data_v9.build_grand_ref_pool(df_COSMIC, n_mock=int(n_mock), random_state=random_state,
                                                verbose=verbose, **mock_kwargs)
    log_msg(f"Built bank: n_ref={bank.shape[0]}, n_context={bank.shape[1]}", verbose)
    if cache is not None:
        ensure_dir(cache.parent)
        with open(cache, "wb") as f:
            pickle.dump((bank, M_bank), f)
        log_msg(f"Saved reference bank cache: {cache}", verbose)
    return bank, M_bank


def downsample_pool(bank, M_bank, cfg, rng):
    return data_v9.downsample_batch_refpool(bank, M_bank, rng=rng,
                                            n_cosmic=int(cfg["REF_size"].get("COSMIC", 0)),
                                            n_mock=int(cfg["REF_size"].get("MOCK", 0)))


def force_signature_into_pool(pool, M_pool, bank, M_bank, signature, rng):
    if signature is None or signature in set(pool.index):
        return pool, M_pool
    if signature not in set(bank.index):
        raise KeyError(f"requested signature not found in bank: {signature}")
    sig_meta = M_bank.loc[signature] if M_bank is not None and signature in set(M_bank.index) else pd.Series(dtype=object)
    want_cos = bool(sig_meta.get("is_cosmic", not str(signature).startswith("MOK")))
    cand = M_pool.index[M_pool.get("is_cosmic", pd.Series(False, index=M_pool.index)).astype(bool)] if want_cos else M_pool.index[M_pool.get("is_mock", pd.Series(False, index=M_pool.index)).astype(bool)]
    cand = [x for x in cand if x != signature]
    replace = cand[int(rng.integers(0, len(cand)))] if cand else pool.index[-1]
    pool = pd.concat([pool.drop(index=replace, errors="ignore"), bank.loc[[signature]]], axis=0)
    M_pool = pd.concat([M_pool.drop(index=replace, errors="ignore"), M_bank.loc[[signature]]], axis=0).reindex(index=pool.index)
    return pool, M_pool


def in_band_ratio(batch) -> float:
    return float(batch["M_sampl_meta"]["noise_status"].astype(str).eq("in_band").mean())


def generate_single_mode_batch(bank, M_bank, cfg, mode, rng, batch_id):
    best_batch = None
    best_ratio = -1.0
    local = copy.deepcopy(cfg)
    local["pcOOD"] = 0.0
    for trial in range(int(cfg.get("noise_qc_max_trials", 20))):
        pool, M_pool = downsample_pool(bank, M_bank, local, rng)
        seed = int(rng.integers(1, 2**31 - 1))
        batch = data_v9.generate_single_batch(pool, M_pool, config=local, random_state=seed, batch_id=batch_id)
        batch["Y_prior_mask"] = pd.DataFrame(True, index=batch["Y_prior_mask"].index, columns=batch["Y_prior_mask"].columns)
        batch["Y_compo_mask"] = pd.DataFrame(True, index=batch["Y_compo_mask"].index, columns=batch["Y_compo_mask"].columns)
        batch["Y__OOD__mask"] = pd.DataFrame(False, index=batch["Y__OOD__mask"].index, columns=batch["Y__OOD__mask"].columns)
        ratio = in_band_ratio(batch)
        if ratio > best_ratio:
            best_batch, best_ratio = batch, ratio
        if ratio >= float(cfg.get("noise_in_band_min", 0.90)):
            break
    if mode == "random":
        apply_random_ood(best_batch, cfg, rng)
    best_batch["M_sampl_meta"]["benchmark_mode"] = mode
    best_batch["M_sampl_meta"]["noise_in_band_ratio"] = best_ratio
    return best_batch


def apply_random_ood(batch, cfg, rng):
    y = batch["Y_compo_true"].astype(float)
    min_compo = float(cfg.get("ood_min_compo", 0.03))
    max_compo = float(cfg.get("random_ood_max_compo", cfg.get("ood_max_compo", 0.60)))
    eligible = (y >= min_compo) & (y <= max_compo)
    rows = eligible.index[eligible.any(axis=1)].to_numpy()
    frac = float(cfg.get("random_ood_frac", cfg.get("pcOOD", 0.30)))
    n_pick = min(len(rows), int(math.ceil(frac * y.shape[0])))
    chosen = rows if len(rows) <= n_pick else rng.choice(rows, size=n_pick, replace=False)
    for sid in chosen:
        sigs = eligible.columns[eligible.loc[sid].to_numpy(bool)].to_numpy()
        sig = str(rng.choice(sigs))
        batch["Y__OOD__mask"].loc[sid, sig] = True
        batch["Y_prior_mask"].loc[sid, sig] = False
        batch["Y_compo_mask"].loc[sid, sig] = False
        batch["M_sampl_meta"].loc[sid, "n_ood"] = int(batch["Y__OOD__mask"].loc[sid].sum())
        batch["M_sampl_meta"].loc[sid, "ood_refs"] = json.dumps([sig])
        batch["M_sampl_meta"].loc[sid, "benchmark_ood_source"] = "random_leaveout"
        batch["M_sampl_meta"].loc[sid, "random_ood_compo"] = float(y.loc[sid, sig])
    not_chosen = batch["M_sampl_meta"].index.difference(pd.Index(chosen))
    batch["M_sampl_meta"].loc[not_chosen, "benchmark_ood_source"] = "no_ood"


def choose_titration_signature(pool, M_pool, bank, M_bank, cfg, mode, rng):
    requested = cfg.get("titer_signature", None)
    if requested not in {None, "", "auto"}:
        sig = str(requested)
    elif mode == "cosmic_titration":
        sig = str(M_bank.index[M_bank["is_cosmic"].astype(bool)][0])
    else:
        mock_pool = M_bank.index[M_bank["is_mock"].astype(bool)].to_numpy()
        sig = str(rng.choice(mock_pool))
    pool, M_pool = force_signature_into_pool(pool, M_pool, bank, M_bank, sig, rng)
    return sig, pool, M_pool


def sample_background_composition(n_bg, bg_mass, alpha, min_frac, rng):
    if n_bg <= 0 or bg_mass <= 0:
        return np.array([], dtype=float)
    floor = min(float(min_frac), 0.80 * bg_mass / max(n_bg, 1))
    for _ in range(200):
        comp = rng.dirichlet(np.full(n_bg, float(alpha))) * bg_mass
        if np.all(comp >= floor):
            return comp
    comp = rng.dirichlet(np.full(n_bg, float(alpha))) * bg_mass
    return comp


def make_titration_row(sid, pool, cfg, mode, titer_signature, step, rng, rep):
    ood_idx = int(pool.index.get_loc(titer_signature))
    target = 0.0 if float(step) <= 0 else float(np.clip(rng.normal(float(step), float(cfg.get("titer_std", 0.05))), 0.0, 1.0))
    bg_lo, bg_hi = data_v9.parse_range_key(cfg.get("titration_bg_active", "1-10"))
    n_bg = 0 if target >= 0.999 else int(rng.integers(bg_lo, bg_hi + 1))
    n_bg = min(n_bg, max(0, pool.shape[0] - 1))
    bg_idx = data_v9.sample_active_indices(pool.shape[0], n_bg, rng, exclude=[ood_idx]) if n_bg > 0 else np.array([], dtype=int)
    depth, depth_band = data_v9.sample_depth(cfg, max(1, n_bg + int(target > 0)), rng)
    alpha = float(data_v9.weighted_choice(cfg["COMPO"], rng))
    bg_mass = max(0.0, 1.0 - target)
    bg_comp = sample_background_composition(n_bg, bg_mass, alpha, cfg.get("ood_min_compo", 0.03), rng)
    active_idx = np.r_[([ood_idx] if target > 0 else []), bg_idx].astype(int)
    comp = np.r_[([target] if target > 0 else []), bg_comp].astype(float)
    if active_idx.size == 0:
        bg_idx = data_v9.sample_active_indices(pool.shape[0], 1, rng, exclude=[ood_idx])
        active_idx = bg_idx.astype(int)
        comp = np.array([1.0], dtype=float)
    comp = data_v9.normalize_arr(comp)
    x_true = data_v9.profile_from_composition(pool, active_idx, comp)
    x_noisy, noise_band, noise_alpha, noise_status, noise_cosine = data_v9.perturb_profile(x_true, cfg, rng)
    depth, depth_band = data_v9.sample_depth(cfg, len(active_idx), rng)
    counts = rng.multinomial(depth, x_noisy)
    x_data = counts / max(int(counts.sum()), 1) if rng.random() < float(cfg.get("pcNOM", 0.0)) else counts.astype(float)
    y = np.zeros(pool.shape[0], dtype=float)
    y[active_idx] = comp
    y_ood = np.zeros(pool.shape[0], dtype=bool)
    if mode == "ood_titration" and target > 0:
        y_ood[ood_idx] = True
    y_prior = np.ones(pool.shape[0], dtype=bool)
    y_mask = y_prior & ~y_ood
    ood_refs = [str(titer_signature)] if bool(y_ood[ood_idx]) else []
    active_refs = pool.index[active_idx].tolist()
    return {"meta": {"sample_id": sid, "scheme": "titration", "benchmark_mode": mode,
                      "titer_step": float(step), "titer_actual": float(target),
                      "titer_signature": str(titer_signature),
                      "titer_source": "COSMIC" if mode == "cosmic_titration" else str(cfg.get("denovo_source", "leaveout_mock")),
                      "titer_rep": int(rep), "n_active": int(len(active_idx)), "depth": int(depth),
                      "depth_band": depth_band, "comp_alpha": alpha, "n_pruned_active": 0,
                      "noise_band": noise_band, "noise_alpha": noise_alpha, "noise_status": noise_status,
                      "noise_cosine": noise_cosine, "normalized_input": bool(np.isclose(x_data.sum(), 1.0)),
                      "prior_target_size": int(pool.shape[0]), "prior_actual_size": int(y_prior.sum()),
                      "n_ood": int(y_ood.sum()), "active_refs": json.dumps(active_refs),
                      "ood_refs": json.dumps(ood_refs), "profile_entropy": data_v9.shannon_entropy(x_true),
                      "profile_gini": data_v9.gini_coef(x_true), "input_total": float(x_data.sum())},
            "y_compo": y, "y_count": y * depth, "y_active": y > 0, "y_prior": y_prior,
            "y_ood": y_ood, "y_mask": y_mask, "x_true": x_true, "x_noisy": x_noisy,
            "x_count": counts, "x_data": x_data}


def generate_titration_batch(bank, M_bank, cfg, mode, rng, batch_id):
    pool, M_pool = downsample_pool(bank, M_bank, cfg, rng)
    titer_signature, pool, M_pool = choose_titration_signature(pool, M_pool, bank, M_bank, cfg, mode, rng)
    rows = []
    for step in cfg.get("titer_steps", [0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6]):
        for rep in range(int(cfg.get("titer_nsmps", 12))):
            sid = f"T{len(rows):06d}"
            rows.append(make_titration_row(sid, pool, cfg, mode, titer_signature, step, rng, rep))
    batch = data_v9.assemble_batch(rows, pool, M_pool, batch_kind="titration", batch_id=batch_id)
    batch["M_sampl_meta"]["noise_in_band_ratio"] = in_band_ratio(batch)
    return batch


def add_observed_cosine(batch):
    obs = []
    for sid in batch["X_count_data"].index:
        p = data_v9.normalize_arr(batch["X_count_data"].loc[sid].to_numpy(float))
        t = batch["X_profl_true"].loc[sid].to_numpy(float)
        obs.append(float(data_v9.cosine_vec_mat(p, t.reshape(1, -1))[0]))
    batch["M_sampl_meta"]["observed_cosine"] = obs
    return batch


def generate_benchmark_batch(bank, M_bank, cfg=None, mode="random", random_state=None, batch_id="benchmark_v7_3"):
    mode = normalize_mode(mode)
    rng = np.random.default_rng(random_state)
    cfg = MAKE_config_batch(mode=mode) if cfg is None else copy.deepcopy(cfg)
    if mode in {"no_ood", "random"}:
        batch = generate_single_mode_batch(bank, M_bank, cfg, mode, rng, batch_id)
    elif mode in {"cosmic_titration", "ood_titration"}:
        batch = generate_titration_batch(bank, M_bank, cfg, mode, rng, batch_id)
    else:
        raise ValueError(f"unknown benchmark mode: {mode}")
    add_observed_cosine(batch)
    batch["batch_info"].update({"benchmark_mode": mode, "ref_mask_policy": cfg.get("ref_mask_policy")})
    return batch


def generate_paired_ooc_batches(bank, M_bank, cfg=None, random_state=None, batch_id="paired", variants=("no_OOC", "random_OOC")):
    """Generate one synthetic batch and evaluate it with and without a paired random OOC leave-out.

    Counts, clean/noisy profiles, true composition, reference pool, and sample IDs are identical between
    the two arms.  The random-OOC arm only changes the per-sample fitting mask.  ``Y_pair_OOD_mask``
    stores the same future-OOC target mask in both arms so paired metrics use identical coordinates.
    """
    variants = [str(x) for x in variants]
    bad = [x for x in variants if x not in {"no_OOC", "random_OOC"}]
    if bad:
        raise ValueError(f"paired variants must be no_OOC/random_OOC, got {bad}")
    cfg = MAKE_config_batch(mode="no_ood") if cfg is None else copy.deepcopy(cfg)
    seed = 0 if random_state is None else int(random_state)
    base = generate_benchmark_batch(bank, M_bank, cfg=cfg, mode="no_ood", random_state=seed, batch_id=f"{batch_id}_base")

    ooc = copy.deepcopy(base)
    ooc_rng = np.random.default_rng(stable_seed(seed, batch_id, "paired_random_ood"))
    apply_random_ood(ooc, cfg, ooc_rng)
    pair_mask = ooc["Y__OOD__mask"].astype(bool).copy()

    base["Y_pair_OOD_mask"] = pair_mask.copy()
    ooc["Y_pair_OOD_mask"] = pair_mask.copy()
    base["M_sampl_meta"]["use_OOC"] = False
    ooc["M_sampl_meta"]["use_OOC"] = True
    base["M_sampl_meta"]["paired_variant"] = "no_OOC"
    ooc["M_sampl_meta"]["paired_variant"] = "random_OOC"
    base["M_sampl_meta"]["paired_has_OOC"] = pair_mask.any(axis=1).to_numpy(bool)
    ooc["M_sampl_meta"]["paired_has_OOC"] = pair_mask.any(axis=1).to_numpy(bool)
    base["batch_info"].update({"benchmark_mode": "paired", "paired_variant": "no_OOC"})
    ooc["batch_info"].update({"benchmark_mode": "paired", "paired_variant": "random_OOC"})

    all_batches = {"no_OOC": base, "random_OOC": ooc}
    return {k: all_batches[k] for k in variants}


def ref_mask_from_benchmark(batch, full_reference=True):
    mask = pd.DataFrame(True, index=batch["X_profl_data"].index, columns=batch["R_refsigpool"].index)
    if not full_reference and "Y_compo_mask" in batch:
        mask = batch["Y_compo_mask"].astype(bool).copy()
    if "Y__OOD__mask" in batch:
        mask &= ~batch["Y__OOD__mask"].astype(bool)
    return mask


# ============================================================================
# Method execution and standardized outputs
# ============================================================================


def r_seconds(runner):
    path = getattr(runner, "output_dir", None)
    name = getattr(runner, "method_name", None)
    if path is None or name is None:
        return None
    for suffix in ["__runtime.tsv", "__python_wall_runtime.tsv"]:
        f = Path(path) / f"{name}{suffix}"
        if f.exists():
            df = pd.read_csv(f, sep="\t")
            col = "seconds" if "seconds" in df.columns else df.columns[-1]
            return float(df[col].iloc[0])
    return None


def standardize_method_result(out, sample_index=None, ref_index=None, context_index=None):
    """Return one explicit result dictionary: composition, reconstruction and OOD mass."""
    if isinstance(out, dict):
        comp = out.get("compo", out.get("composition"))
        recon, ood = out.get("recon"), out.get("ood")
    elif isinstance(out, (tuple, list)) and len(out) >= 2:
        comp, recon = out[:2]
        ood = out[2] if len(out) > 2 else None
    else:
        raise ValueError(f"Unsupported method result: {type(out)}")
    if comp is None or recon is None:
        raise ValueError("A method result must contain composition and reconstruction")
    comp, recon = comp.copy(), recon.copy()
    if sample_index is not None:
        comp = comp.reindex(index=sample_index, columns=ref_index, fill_value=0.0)
        recon = recon.reindex(index=sample_index, columns=context_index, fill_value=0.0)
    if ood is None:
        ood = pd.DataFrame(0.0, index=comp.index, columns=["OOD"])
    else:
        ood = ood.copy().reindex(index=comp.index, columns=["OOD"], fill_value=0.0)
    return {"compo": comp, "recon": recon, "ood": ood}


def RUN_method_timed(key, runner, batch, ref_mask, method_results=None, timing_rows=None, label=None,
                     unit_label=None, verbose=True):
    """Run one method and store a standardized, visibly named result dictionary."""
    label = label or METHOD_LABELS.get(key, key)
    n = int(batch["X_profl_data"].shape[0])
    prefix = f"{unit_label} | " if unit_label else ""
    log_msg(f"{prefix}{label} start: n_samples={n}", verbose)
    t0 = time.perf_counter()
    X_input = batch["X_count_data"] if key in INTEGER_INPUT_METHODS else batch["X_profl_data"]
    input_repr = "integer_counts" if key in INTEGER_INPUT_METHODS else "mixed_count_or_profile"
    out = standardize_method_result(runner(X_input, batch["R_refsigpool"], ref_mask),
                                    X_input.index, batch["R_refsigpool"].index, X_input.columns)
    wall = time.perf_counter() - t0
    rt = r_seconds(runner)
    sec = rt if rt is not None else wall
    note = "method internal runtime" if rt is not None else "Python wall runtime"
    row = {"method": key, "method_label": label, "wall_seconds": wall,
           "inference_seconds": sec, "sec_per_1000_samples": sec / max(n, 1) * 1000,
           "timer_note": note, "input_representation": input_repr}
    log_msg(f"{prefix}{label} done: {sec:.2f}s, {row['sec_per_1000_samples']:.2f}s / 1000 samples", verbose)
    if method_results is not None:
        method_results[key] = out
    if timing_rows is not None:
        timing_rows.append(row)
    return out

def prefix_batch_sample_ids(batch, unit_label):
    out = copy.deepcopy(batch)
    old = list(out["X_profl_data"].index)
    new = [f"{unit_label}__{x}" for x in old]
    mapper = dict(zip(old, new))
    for key, val in out.items():
        if isinstance(val, pd.DataFrame) and list(val.index) == old:
            val.index = new
    out["M_sampl_meta"].index = new
    out["M_sampl_meta"].loc[:, "unit_label"] = unit_label
    out["batch_info"]["unit_label"] = unit_label
    return out, mapper


def rename_method_result_samples(method_results, mapper):
    renamed = {}
    for key, out in method_results.items():
        out = standardize_method_result(out)
        renamed[key] = {name: frame.rename(index=mapper) for name, frame in out.items()}
    return renamed


def combine_benchmark_units(unit_records):
    batches, method_pieces, timing = [], {}, []
    for rec in unit_records:
        batch, mapper = prefix_batch_sample_ids(rec["batch"], rec["unit_label"])
        batches.append(batch)
        for key, out in rename_method_result_samples(rec["method_results"], mapper).items():
            method_pieces.setdefault(key, []).append(out)
        if "timing" in rec and rec["timing"] is not None and not rec["timing"].empty:
            t = rec["timing"].copy()
            t["unit_label"] = rec["unit_label"]
            timing.append(t)
    ref_names = pd.Index([])
    for batch in batches:
        ref_names = ref_names.union(batch["R_refsigpool"].index)
    combined = {"R_refsigpool": pd.concat([b["R_refsigpool"] for b in batches]).loc[lambda x: ~x.index.duplicated()].reindex(ref_names),
                "M_refsigpool": pd.concat([b["M_refsigpool"] for b in batches]).loc[lambda x: ~x.index.duplicated()].reindex(ref_names),
                "M_context_meta": batches[0]["M_context_meta"]}
    for key in ["M_sampl_meta", "X_profl_true", "X_profl_noisy", "X_count_data", "X_profl_data"]:
        combined[key] = pd.concat([b[key] for b in batches])
    for key in ["Y_compo_true", "Y_count_true", "Y_active_mask", "Y_prior_mask", "Y__OOD__mask", "Y_compo_mask"]:
        combined[key] = pd.concat([b[key].reindex(columns=ref_names, fill_value=0) for b in batches])
    combined["batch_info"] = {"batch_id": "combined", "batch_kind": "combined",
        "n_samples": len(combined["X_profl_data"]), "n_ref": len(ref_names),
        "n_context": combined["X_profl_data"].shape[1], "n_units": len(batches),
        "benchmark_mode": batches[0]["batch_info"].get("benchmark_mode")}
    results = {}
    for key, pieces in method_pieces.items():
        results[key] = {"compo": pd.concat([x["compo"].reindex(columns=ref_names, fill_value=0.0) for x in pieces]),
                        "recon": pd.concat([x["recon"] for x in pieces]),
                        "ood": pd.concat([x["ood"] for x in pieces])}
    timing_df = pd.concat(timing, ignore_index=True) if timing else pd.DataFrame()
    return combined, results, timing_df

def external_catalog_batch(X_count, Y_compo, R_refsigpool, M_refsigpool=None, *, ood_signatures=(), batch_id="external"):
    """Adapt externally simulated SBS96 counts + ground truth to the benchmark batch schema."""
    X_count = X_count.astype(float).copy()
    R = data_v9.standardize_refsig(R_refsigpool)
    X_count = X_count.reindex(columns=R.columns, fill_value=0.0)
    Y = Y_compo.reindex(index=X_count.index, columns=R.index, fill_value=0.0).astype(float)
    row_sum = Y.sum(axis=1).replace(0, np.nan)
    Y = Y.div(row_sum, axis=0).fillna(0.0)
    X_prof = X_count.div(X_count.sum(axis=1).replace(0, np.nan), axis=0).fillna(0.0)
    ood_set = set(map(str, ood_signatures))
    y_ood = pd.DataFrame(False, index=Y.index, columns=Y.columns)
    if ood_set:
        cols = [c for c in Y.columns if str(c) in ood_set]
        y_ood.loc[:, cols] = Y.loc[:, cols].gt(0)
    y_prior = pd.DataFrame(True, index=Y.index, columns=Y.columns)
    y_mask = y_prior & ~y_ood
    M_ref = pd.DataFrame(index=R.index) if M_refsigpool is None else M_refsigpool.reindex(R.index).copy()
    meta = pd.DataFrame(index=X_count.index)
    meta["depth"] = X_count.sum(axis=1).astype(int)
    meta["normalized_input"] = False
    meta["benchmark_mode"] = "external"
    meta["n_active"] = Y.gt(0).sum(axis=1)
    meta["n_ood"] = y_ood.sum(axis=1)
    meta["noise_cosine"] = np.nan
    meta["observed_cosine"] = np.nan
    batch = {
        "R_refsigpool": R, "M_refsigpool": M_ref, "M_context_meta": data_v9.build_context_meta(), "M_sampl_meta": meta,
        "Y_compo_true": Y, "Y_count_true": Y.mul(meta["depth"], axis=0), "Y_active_mask": Y.gt(0).astype(int),
        "Y_prior_mask": y_prior.astype(int), "Y__OOD__mask": y_ood.astype(int), "Y_compo_mask": y_mask.astype(int),
        "X_profl_true": X_prof.copy(), "X_profl_noisy": X_prof.copy(), "X_count_data": X_count, "X_profl_data": X_count.astype(float),
    }
    batch["batch_info"] = {"batch_id": batch_id, "batch_kind": "external", "n_samples": len(X_count), "n_ref": len(R), "n_context": R.shape[1]}
    return batch


# ============================================================================
# Benchmark metrics and visualization
# ============================================================================


def metric_mse(a, b):
    return float(np.mean((np.asarray(a, dtype=float) - np.asarray(b, dtype=float)) ** 2))


def metric_cos(a, b):
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    d = float(np.linalg.norm(a) * np.linalg.norm(b))
    if d < 1e-12:
        return 1.0 if np.linalg.norm(a - b) < 1e-12 else 0.0
    return float(np.dot(a, b) / d)


def metric_r2(a, b):
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    ss = float(np.sum((a - b) ** 2))
    tt = float(np.sum((a - np.mean(a)) ** 2))
    if tt < 1e-12:
        return 1.0 if ss < 1e-12 else 0.0
    return float(1.0 - ss / tt)


def active_metrics(y_true, y_pred, threshold=0.01, return_precision=False):
    yt = np.asarray(y_true, dtype=float).ravel() > threshold
    yp = np.asarray(y_pred, dtype=float).ravel() > threshold
    tp = float(np.sum(yt & yp))
    fp = float(np.sum(~yt & yp))
    fn = float(np.sum(yt & ~yp))
    tn = float(np.sum(~yt & ~yp))
    sens = tp / max(tp + fn, 1e-12)
    spec = tn / max(tn + fp, 1e-12)
    prec = tp / max(tp + fp, 1e-12)
    f1 = 2 * prec * sens / max(prec + sens, 1e-12)
    return (sens, spec, prec, f1) if return_precision else (sens, spec, f1)


def _backfill_active_binary_metrics(metrics, Y_true, result_dir, threshold=0.01, overwrite=False):
    """Recover binary activity metrics directly from saved truth/predictions.

    Older caches/results may miss ``active_precision`` (notably some Medo runs). Inferring
    precision from *mean* recall/F1 is mathematically invalid because F1 is nonlinear and the
    averaging happens before the inversion. Recomputing per sample from saved compositions is
    cheap and keeps old benchmark outputs usable without rerunning any fitting method.
    """
    if metrics is None or metrics.empty or not isinstance(Y_true, pd.DataFrame):
        return pd.DataFrame() if metrics is None else metrics
    out = metrics.copy()
    out["sample_id"] = out["sample_id"].astype(str)
    Y_true = Y_true.astype(float).copy(); Y_true.index = Y_true.index.astype(str)

    need_cols = ["active_sensitivity", "active_specificity", "active_precision", "active_F1"]
    need_recompute = overwrite or any(c not in out.columns for c in need_cols)
    if not need_recompute:
        need_recompute = out[need_cols].isna().any().any()
    if not need_recompute:
        return out

    have_methods = set(out["method"].dropna().astype(str))
    pieces = []
    for method in sorted(have_methods, key=natural_sort_key):
        pred_path = Path(result_dir) / f"{method}__pred_compo.tsv"
        if not pred_path.exists():
            continue
        try:
            pred = pd.read_csv(pred_path, sep="	", index_col=0).astype(float)
        except Exception:
            continue
        pred.index = pred.index.astype(str)
        pred = pred.reindex(index=Y_true.index, columns=Y_true.columns, fill_value=0.0).fillna(0.0)
        rows = []
        for sid in Y_true.index:
            sens, spec, prec, f1 = active_metrics(Y_true.loc[sid].to_numpy(float), pred.loc[sid].to_numpy(float),
                                                  threshold=threshold, return_precision=True)
            rows.append({"sample_id": sid, "method": method,
                         "active_sensitivity": sens, "active_specificity": spec,
                         "active_precision": prec, "active_F1": f1})
        pieces.append(pd.DataFrame(rows))
    if not pieces:
        return out
    back = pd.concat(pieces, ignore_index=True)
    out = out.merge(back, on=["sample_id", "method"], how="left", suffixes=("", "__recalc"))
    for col in need_cols:
        rec = f"{col}__recalc"
        if rec not in out.columns:
            continue
        if col not in out.columns:
            out[col] = out[rec]
        else:
            out[col] = out[col].where(out[col].notna() & (~overwrite), out[rec])
        out = out.drop(columns=[rec])
    return out


def _active_bin_label(n):
    n = int(n)
    if n <= 3: return "1-3"
    if n <= 6: return "4-6"
    if n <= 10: return "7-10"
    return "11+"


def compute_benchmark_metrics(batch, method_results):
    smp = batch["Y_compo_true"].index
    ref = batch["R_refsigpool"].index
    ctx = batch["R_refsigpool"].columns
    results = {key: standardize_method_result(out, smp, ref, ctx) for key, out in method_results.items()}
    compo = {key: out["compo"] for key, out in results.items()}
    recon = {key: out["recon"] for key, out in results.items()}
    ood = {key: out["ood"] for key, out in results.items()}
    true_all = batch["Y_compo_true"].reindex(index=smp, columns=ref, fill_value=0.0).astype(float)
    true_ood_mask = batch["Y__OOD__mask"].reindex(index=smp, columns=ref, fill_value=False).astype(bool)
    pair_mask = batch.get("Y_pair_OOD_mask", true_ood_mask)
    pair_mask = pair_mask.reindex(index=smp, columns=ref, fill_value=False).astype(bool)
    true_known = true_all.mask(true_ood_mask, 0.0)
    true_ood_mass = true_all.where(true_ood_mask, 0.0).sum(1)
    x_true = batch["X_profl_true"].astype(float)
    meta = batch.get("M_sampl_meta", pd.DataFrame(index=smp)).reindex(smp)
    rows, residuals = [], {}
    R = batch["R_refsigpool"].to_numpy(float)
    for key in compo:
        c = compo[key].clip(lower=0).fillna(0.0)
        r = recon[key].clip(lower=0).fillna(0.0)
        oo = ood[key]["OOD"].clip(lower=0).fillna(0.0)
        pos_resid = (x_true - r).clip(lower=0.0)
        residuals[key] = pos_resid
        for sid in smp:
            yt = true_known.loc[sid].to_numpy(float)
            yp = c.loc[sid].to_numpy(float)
            sens, spec, prec, f1 = active_metrics(yt, yp, return_precision=True)
            rt = x_true.loc[sid].to_numpy(float)
            rp = r.loc[sid].to_numpy(float)
            pr = pos_resid.loc[sid].to_numpy(float)
            ood_vec = true_all.loc[sid].where(true_ood_mask.loc[sid], 0.0).to_numpy(float) @ R

            known_keep = ~true_ood_mask.loc[sid].to_numpy(bool)
            y_all = true_all.loc[sid].to_numpy(float)
            y_pred_all = c.loc[sid].to_numpy(float)
            known_mse = metric_mse(y_all[known_keep], y_pred_all[known_keep]) if known_keep.any() else np.nan
            known_r2 = metric_r2(y_all[known_keep], y_pred_all[known_keep]) if known_keep.any() else np.nan

            p_mask = pair_mask.loc[sid].to_numpy(bool)
            shared_keep = ~p_mask
            paired_has = bool(p_mask.any())
            paired_known_mse = metric_mse(y_all[shared_keep], y_pred_all[shared_keep]) if shared_keep.any() else np.nan
            paired_known_r2 = metric_r2(y_all[shared_keep], y_pred_all[shared_keep]) if shared_keep.any() else np.nan
            paired_known_cos = metric_cos(y_all[shared_keep], y_pred_all[shared_keep]) if shared_keep.any() else np.nan
            target_true = float(y_all[p_mask].sum()) if paired_has else 0.0
            use_ooc = bool(meta.loc[sid, "use_OOC"]) if "use_OOC" in meta.columns else bool(true_ood_mask.loc[sid].any())
            target_pred = float(oo.loc[sid]) if use_ooc else (float(y_pred_all[p_mask].sum()) if paired_has else 0.0)
            collapsed_true = np.r_[y_all[shared_keep], target_true]
            collapsed_pred = np.r_[y_pred_all[shared_keep], target_pred]

            n_active = int((y_all > 0).sum())
            depth_actual = float(meta.loc[sid, "depth"]) if "depth" in meta.columns and pd.notna(meta.loc[sid, "depth"]) else np.nan
            rows.append({"sample_id": sid, "method": key, "method_label": METHOD_LABELS.get(key, key),
                         "composition_mse": metric_mse(yt, yp), "composition_sse": float(np.sum((yt - yp) ** 2)),
                         "oracle_full_mse": metric_mse(y_all, y_pred_all), "oracle_full_sse": float(np.sum((y_all - y_pred_all) ** 2)),
                         "oracle_full_rmse": float(np.sqrt(metric_mse(y_all, y_pred_all))), "oracle_full_tae": float(np.sum(np.abs(y_all - y_pred_all))),
                         "composition_r2": metric_r2(yt, yp), "composition_r2_clip0": max(0.0, metric_r2(yt, yp)), "composition_cos": metric_cos(yt, yp),
                         "known_signature_mse": known_mse, "known_signature_r2": known_r2,
                         "recon_mse": metric_mse(rt, rp), "recon_r2": metric_r2(rt, rp),
                         "recon_r2_clip0": max(0.0, metric_r2(rt, rp)), "recon_cos": metric_cos(rt, rp),
                         "true_ood_mass": float(true_ood_mass.loc[sid]), "pred_ood_mass": float(oo.loc[sid]),
                         "positive_residual_mass": float(pr.sum()), "residual_ood_profile_mse": metric_mse(ood_vec, pr),
                         "residual_ood_profile_r2": metric_r2(ood_vec, pr), "residual_ood_profile_cos": metric_cos(ood_vec, pr),
                         "active_sensitivity": sens, "active_specificity": spec, "active_precision": prec, "active_F1": f1,
                         "true_n_active": n_active, "active_bin_actual": _active_bin_label(n_active), "depth_actual": depth_actual,
                         "use_OOC": use_ooc, "paired_variant": meta.loc[sid, "paired_variant"] if "paired_variant" in meta.columns else ("random_OOC" if use_ooc else "no_OOC"),
                         "paired_has_OOC": paired_has, "paired_known_mse": paired_known_mse, "paired_known_r2": paired_known_r2,
                         "paired_known_cos": paired_known_cos, "paired_target_true": target_true, "paired_target_pred": target_pred,
                         "paired_target_sqerr": (target_true - target_pred) ** 2,
                         "paired_collapsed_mse": metric_mse(collapsed_true, collapsed_pred),
                         "paired_collapsed_sse": float(np.sum((collapsed_true - collapsed_pred) ** 2))})
    metrics = pd.DataFrame(rows)
    summary = summarize_metrics(metrics)
    return metrics, summary, compo, recon, ood, residuals


def summarize_metrics(metrics):
    if metrics.empty:
        return pd.DataFrame()
    group_cols = ["method", "method_label"]
    nonmetric = {"sample_id", "method", "method_label", "active_bin_actual", "paired_variant", "use_OOC", "paired_has_OOC",
                 "true_n_active", "depth_actual", "paired_target_true", "paired_target_pred"}
    cols = [c for c in metrics.select_dtypes(include=[np.number]).columns if c not in nonmetric]
    summary = metrics.groupby(group_cols, as_index=False)[cols].agg(["mean", "median", "std"])
    summary.columns = ["_".join([x for x in col if x]) for col in summary.columns.to_flat_index()]
    summary = summary.reset_index()
    nmap = metrics.groupby(group_cols).size().rename("n_samples").reset_index()
    summary = summary.merge(nmap, on=group_cols, how="left")

    if {"paired_target_true", "paired_target_pred", "paired_has_OOC"}.issubset(metrics.columns):
        extra = []
        for keys, g in metrics.groupby(group_cols):
            gg = g[g["paired_has_OOC"].astype(bool)]
            if len(gg):
                yt = gg["paired_target_true"].to_numpy(float); yp = gg["paired_target_pred"].to_numpy(float)
                extra.append({"method": keys[0], "method_label": keys[1], "paired_target_mse": metric_mse(yt, yp),
                              "paired_target_r2": metric_r2(yt, yp), "paired_target_n": int(len(gg))})
        if extra:
            summary = summary.merge(pd.DataFrame(extra), on=group_cols, how="left")
    return summary


def plot_profile_noise_qc(batch, span=0.005, ax=None, title="Profile-noise QC"):
    if ax is None:
        fig, ax = plt.subplots(figsize=(7.2, 4.2), constrained_layout=True)
    else:
        fig = ax.figure
    for x in [0.85, 0.90, 0.95, 0.98, 1.00]:
        ax.axvline(x, ls="--", lw=1, color="#616161")
    bins = np.arange(0.75 - span / 2, 1 + span, span)
    meta = batch["M_sampl_meta"]
    ax.hist(meta["noise_cosine"].astype(float), bins=bins, alpha=0.55, label="expected perturbed profile")
    ax.hist(meta["observed_cosine"].astype(float), bins=bins, alpha=0.45, label="observed count profile")
    ok = meta["noise_status"].astype(str).eq("in_band").mean()
    ax.set(xlabel="cosine to clean profile", ylabel="samples", title=f"{title} | in-bin ratio={ok:.1%}")
    ax.legend(frameon=False)
    return fig, ax


def plot_compo_scatter_grid(true_compo, pred_compo, methods=None, title_prefix="", max_points=8000):
    methods = methods or [m for m in METHOD_ORDER if m in pred_compo]
    n = max(1, len(methods))
    ncols = min(3, n)
    nrows = int(math.ceil(n / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(4.7 * ncols, 4.2 * nrows), constrained_layout=True)
    axes = np.asarray(axes).reshape(-1)
    for ax, key in zip(axes, methods):
        SgF_util.plot_scatter_compo(true_compo, pred_compo[key].reindex_like(true_compo).fillna(0.0),
                                    max_points=max_points, title=f"{title_prefix}{METHOD_LABELS.get(key, key)}", fig=fig, ax=ax)
    for ax in axes[len(methods):]:
        ax.axis("off")
    return fig, axes


def plot_metric_hist_grid(metrics, metric_cols=None, methods=None, title="Per-sample metric distributions"):
    metric_cols = metric_cols or ["composition_mse", "composition_r2", "composition_cos", "recon_mse", "recon_r2", "recon_cos"]
    methods = methods or [m for m in METHOD_ORDER if m in set(metrics["method"])]
    fig, axes = plt.subplots(max(1, len(methods)), len(metric_cols), figsize=(3.0 * len(metric_cols), 2.0 * max(1, len(methods))),
                             sharex="col", sharey="col", constrained_layout=True)
    axes = np.atleast_2d(axes)
    bins_by = {}
    for col in metric_cols:
        vals = metrics[col].replace([np.inf, -np.inf], np.nan).dropna().to_numpy(float)
        if col.endswith("r2") or col.endswith("cos"):
            bins_by[col] = np.r_[-0.015, -0.005, np.arange(0.005, 1.015, 0.01)]
        else:
            hi = float(np.nanquantile(vals, 0.99)) if vals.size else 1.0
            hi = max(hi, float(np.nanmax(vals)) if vals.size else 1.0, 1e-12)
            bw = hi / 40.0
            bins_by[col] = np.arange(-bw / 2, hi + bw, bw)
    for i, method in enumerate(methods):
        dat = metrics.loc[metrics["method"].eq(method)]
        for j, col in enumerate(metric_cols):
            ax = axes[i, j]
            v = dat[col].replace([np.inf, -np.inf], np.nan).dropna().to_numpy(float)
            if col.endswith("r2") or col.endswith("cos"):
                ax.hist(np.where(v < 0, -0.01, np.clip(v, 0, 1)), bins=bins_by[col], alpha=0.85)
            else:
                ax.hist(v, bins=bins_by[col], alpha=0.85)
            if i == 0:
                ax.set_title(col.replace("_", "\n"), fontsize=9)
            if j == 0:
                ax.set_ylabel(METHOD_LABELS.get(method, method))
    fig.suptitle(title)
    return fig, axes


def plot_ood_scatter_grid(true_ood_mass, pred_ood, methods=None, title_prefix="OOD mass | "):
    methods = methods or [m for m in OOD_PRED_METHODS if m in pred_ood]
    fig, axes = plt.subplots(1, max(1, len(methods)), figsize=(4.6 * max(1, len(methods)), 4.2), constrained_layout=True)
    axes = np.atleast_1d(axes)
    for ax, method in zip(axes, methods):
        y = pred_ood[method].reindex(index=true_ood_mass.index, columns=["OOD"], fill_value=0.0)["OOD"]
        ax.scatter(true_ood_mass, y, s=16, alpha=0.70)
        ax.plot([-0.02, 1.02], [-0.02, 1.02], "k--", lw=1)
        ax.set(xlim=(-0.02, 1.02), ylim=(-0.02, 1.02), xlabel="true OOD mass", ylabel="predicted OOD mass",
               title=f"{title_prefix}{METHOD_LABELS.get(method, method)}")
    return fig, axes


def _condition_cols(col):
    return [col] if isinstance(col, str) else list(col)


def _tuple_key_frame(df, cols):
    if len(cols) == 1:
        return df[cols[0]].astype(object)
    return pd.Series(list(map(tuple, df[cols].astype(object).to_numpy())), index=df.index, dtype=object)


def _format_condition_key(value):
    vals = value if isinstance(value, tuple) else (value,)
    return "\n".join(str(x) for x in vals)


def _filter_method(df, method):
    label = METHOD_LABELS.get(method, method)
    return df[df["method"].eq(method) | df["method_label"].eq(method) | df["method_label"].eq(label)]


def plot_metric_heatmap(summary_all, ax, x_col, y_col, method, metric="composition_r2_mean", x_order=None, y_order=None,
                        vlim=None, cmap=None, filters=None, annotate=False):
    """Heatmap over one or more condition columns; ``method=(A, B)`` plots A - B."""
    df = summary_all.copy()
    if filters:
        for key, val in filters.items():
            vals = val if isinstance(val, (list, tuple, set)) else [val]
            df = df[df[key].isin(vals)]
    x_cols = _condition_cols(x_col); y_cols = _condition_cols(y_col)
    missing = [c for c in x_cols + y_cols if c not in df.columns]
    if missing: raise KeyError(f"heatmap condition columns not found: {missing}")

    def one(m):
        z = _filter_method(df, m)
        return z.pivot_table(index=y_cols, columns=x_cols, values=metric, aggfunc="mean")

    is_diff = isinstance(method, (list, tuple)) and len(method) == 2
    if is_diff:
        a, b = method
        ma, mb = one(a), one(b)
        ma, mb = ma.align(mb, join="outer")
        mat = ma - mb
        title = f"{METHOD_LABELS.get(a,a)} - {METHOD_LABELS.get(b,b)}: {metric}"
        if cmap is None: cmap = "coolwarm"
        if vlim is None:
            vmax = np.nanmax(np.abs(mat.to_numpy(float))) if np.isfinite(mat.to_numpy(float)).any() else 1.0
            vmax = max(float(vmax), 1e-12); vlim = (-vmax, vmax)
    else:
        mat = one(method)
        title = f"{METHOD_LABELS.get(method,method)}: {metric}"
        if cmap is None: cmap = "viridis"
        if vlim is None and ("r2" in metric.lower() or "cos" in metric.lower() or "f1" in metric.lower() or "precision" in metric.lower() or "sensitivity" in metric.lower()):
            vlim = (0, 1)
    if x_order is not None: mat = mat.reindex(columns=list(x_order))
    if y_order is not None: mat = mat.reindex(index=list(y_order))
    vals = mat.to_numpy(float)
    im = ax.imshow(vals, vmin=None if vlim is None else vlim[0], vmax=None if vlim is None else vlim[1], cmap=cmap, aspect="auto")
    fmt = lambda v: " | ".join(map(str, v)) if isinstance(v, tuple) else str(v)
    ax.set_xticks(range(mat.shape[1]), [fmt(v) for v in mat.columns], rotation=45, ha="right")
    ax.set_yticks(range(mat.shape[0]), [fmt(v) for v in mat.index])
    ax.set_xlabel(" × ".join(x_cols)); ax.set_ylabel(" × ".join(y_cols)); ax.set_title(title)
    ax.figure.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    if annotate: annotate_matrix(ax, mat)
    return mat


def annotate_matrix(ax, mat):
    vals = mat.to_numpy(float)
    for i in range(vals.shape[0]):
        for j in range(vals.shape[1]):
            if np.isfinite(vals[i, j]):
                ax.text(j, i, f"{vals[i, j]:.2f}", ha="center", va="center", fontsize=8)


def plot_grouped_method_boxplot(summary_all, ax, condition_col, metric="composition_r2_mean", condition_order=None,
                                method_order=None, filters=None, showfliers=False, method_colors=None, legend=True,
                                box_width=0.72, group_gap=0.35, x_axis="condition", condition_colors=None):
    """Grouped boxplot. condition_col may be a string or list; x_axis may be condition or method."""
    df = summary_all.copy()
    if filters:
        for key, val in filters.items():
            vals = val if isinstance(val, (list, tuple, set)) else [val]
            df = df[df[key].isin(vals)]
    cond_cols = _condition_cols(condition_col)
    missing = [c for c in cond_cols if c not in df.columns]
    if missing: raise KeyError(f"boxplot condition columns not found: {missing}")
    df = df.copy(); df["__condition__"] = _tuple_key_frame(df, cond_cols)
    available = list(dict.fromkeys(df["__condition__"].dropna().tolist()))
    condition_order = list(condition_order or available)
    method_order = list(method_order or [m for m in METHOD_ORDER if m in set(df["method"])])
    if not condition_order or not method_order: return {"positions": [], "labels": [], "data": []}

    method_colors = METHOD_COLORS if method_colors is None else method_colors
    cycle = plt.rcParams["axes.prop_cycle"].by_key().get("color", [f"C{i}" for i in range(10)])
    mcolors = {m: method_colors.get(m, method_colors.get(METHOD_LABELS.get(m,m), cycle[j % len(cycle)])) for j,m in enumerate(method_order)}
    ccolors = {c: (condition_colors or {}).get(c, cycle[j % len(cycle)]) for j,c in enumerate(condition_order)}

    x_axis = str(x_axis).lower()
    if x_axis not in {"condition", "method"}: raise ValueError("x_axis must be 'condition' or 'method'")
    majors = condition_order if x_axis == "condition" else method_order
    minors = method_order if x_axis == "condition" else condition_order
    cluster_width = min(0.82, max(0.45, len(minors) * 0.11)); one_width = cluster_width / max(len(minors), 1)
    centers = np.arange(len(majors), dtype=float) * (1.0 + float(group_gap))
    positions, data, labels = [], [], []
    for i, major in enumerate(majors):
        for j, minor in enumerate(minors):
            cond, method = (major, minor) if x_axis == "condition" else (minor, major)
            vals = df.loc[df["__condition__"].map(lambda x: x == cond) & df["method"].eq(method), metric].dropna().to_numpy(float)
            if not vals.size: continue
            pos = centers[i] + (j - (len(minors)-1)/2.0) * one_width
            color = mcolors[method] if x_axis == "condition" else ccolors[cond]
            bp = ax.boxplot([vals], positions=[pos], widths=one_width*box_width, showfliers=showfliers, patch_artist=True, manage_ticks=False,
                            medianprops={"color":"#222222","linewidth":1.8}, whiskerprops={"color":"#222222","linewidth":1.2},
                            capprops={"color":"#222222","linewidth":1.2}, boxprops={"edgecolor":"#222222","linewidth":1.2})
            bp["boxes"][0].set_facecolor(color)
            positions.append(pos); data.append(vals); labels.append(METHOD_LABELS.get(method,method))
    ticklabels = [_format_condition_key(x) for x in majors] if x_axis == "condition" else [METHOD_LABELS.get(x,x) for x in majors]
    ax.set_xticks(centers, ticklabels)
    ax.set_xlabel(" × ".join(c.replace("_bin","").replace("_"," ").title() for c in cond_cols) if x_axis=="condition" else "Method")
    ax.set_ylabel(metric)
    if legend:
        if x_axis == "condition":
            handles=[patches.Patch(facecolor=mcolors[m],edgecolor="#222222",label=METHOD_LABELS.get(m,m)) for m in method_order]
        else:
            handles=[patches.Patch(facecolor=ccolors[c],edgecolor="#222222",label=" | ".join(map(str,c)) if isinstance(c,tuple) else str(c)) for c in condition_order]
        ax.legend(handles=handles, frameon=False, ncol=min(4,len(handles)))
    return {"positions":positions,"labels":labels,"data":data,"centers":centers,"method_colors":mcolors,"condition_colors":ccolors}


def plot_grouped_method_violin(metrics_all, ax, condition_col, metric="composition_r2", condition_order=None, method_order=None,
                               filters=None, split=None, split_order=None, method_colors=None, legend=True, show_median=True,
                               violin_width=0.88, group_gap=0.35):
    """Violin analogue of plot_grouped_method_boxplot; optional two-level split draws left/right halves."""
    df=metrics_all.copy()
    if filters:
        for key,val in filters.items():
            vals=val if isinstance(val,(list,tuple,set)) else [val]; df=df[df[key].isin(vals)]
    cond_cols=_condition_cols(condition_col); missing=[c for c in cond_cols if c not in df.columns]
    if missing: raise KeyError(f"violin condition columns not found: {missing}")
    df=df.copy(); df["__condition__"]=_tuple_key_frame(df,cond_cols)
    condition_order=list(condition_order or list(dict.fromkeys(df["__condition__"].dropna().tolist())))
    method_order=list(method_order or [m for m in METHOD_ORDER if m in set(df["method"])])
    method_colors=METHOD_COLORS if method_colors is None else method_colors
    cycle=plt.rcParams["axes.prop_cycle"].by_key().get("color",[f"C{i}" for i in range(10)])
    colors={m:method_colors.get(m,method_colors.get(METHOD_LABELS.get(m,m),cycle[j%len(cycle)])) for j,m in enumerate(method_order)}
    split_cols=[] if split is None else _condition_cols(split)
    if len(split_cols)>1: raise ValueError("split currently accepts one column with exactly two levels")
    split_col=split_cols[0] if split_cols else None
    split_vals=[] if split_col is None else list(split_order or list(dict.fromkeys(df[split_col].dropna().tolist())))
    if split_col is not None and len(split_vals)!=2: raise ValueError(f"split column {split_col} must have exactly two plotted levels; got {split_vals}")
    centers=np.arange(len(condition_order),dtype=float)*(1.0+float(group_gap)); cluster_width=min(0.82,max(0.45,len(method_order)*0.11)); one_width=cluster_width/max(len(method_order),1)
    split_alpha=[0.48,0.90]
    for i,cond in enumerate(condition_order):
        for j,method in enumerate(method_order):
            pos=centers[i]+(j-(len(method_order)-1)/2.0)*one_width
            base=df[df["__condition__"].eq(cond)&df["method"].eq(method)]
            groups=[(None,base)] if split_col is None else [(sv,base[base[split_col].eq(sv)]) for sv in split_vals]
            for k,(sv,g) in enumerate(groups):
                vals=g[metric].dropna().to_numpy(float)
                if not len(vals): continue
                vp=ax.violinplot([vals],positions=[pos],widths=one_width*violin_width,showmedians=False,showextrema=False)
                body=vp["bodies"][0]; body.set_facecolor(colors[method]); body.set_edgecolor("#222222"); body.set_linewidth(1.0); body.set_alpha(split_alpha[k] if split_col else 0.82)
                if split_col is not None:
                    verts=body.get_paths()[0].vertices
                    verts[:,0]=np.minimum(verts[:,0],pos) if k==0 else np.maximum(verts[:,0],pos)
                if show_median:
                    med=float(np.median(vals)); half=one_width*violin_width*0.18
                    if split_col is None: ax.plot([pos-half,pos+half],[med,med],color="#222222",lw=1.4,zorder=4)
                    elif k==0: ax.plot([pos-half,pos],[med,med],color="#222222",lw=1.3,zorder=4)
                    else: ax.plot([pos,pos+half],[med,med],color="#222222",lw=1.3,zorder=4)
    ax.set_xticks(centers,[_format_condition_key(x) for x in condition_order]); ax.set_xlabel(" × ".join(c.replace("_bin","").replace("_"," ").title() for c in cond_cols)); ax.set_ylabel(metric)
    if legend:
        mh=[patches.Patch(facecolor=colors[m],edgecolor="#222222",label=METHOD_LABELS.get(m,m)) for m in method_order]
        leg1=ax.legend(handles=mh,frameon=False,ncol=min(4,len(mh)),loc="upper left"); ax.add_artist(leg1)
        if split_col is not None:
            sh=[patches.Patch(facecolor="#888888",edgecolor="#222222",alpha=split_alpha[k],label=f"{split_col}={sv}") for k,sv in enumerate(split_vals)]
            ax.legend(handles=sh,frameon=False,loc="upper right")
    return {"centers":centers,"method_colors":colors,"split_values":split_vals}


# ============================================================================
# Result persistence and batch-result loading
# ============================================================================


def save_benchmark_outputs(batch, method_results, condition_dir, timing=None, make_plots=True, prefix="benchmark"):
    condition_dir = ensure_dir(condition_dir)
    with open(condition_dir / f"{prefix}__batch.pkl", "wb") as f:
        pickle.dump(batch, f)
    for key, val in batch.items():
        if isinstance(val, pd.DataFrame):
            data_v9.dataframe_for_tsv(val).to_csv(condition_dir / f"{prefix}__{key}.tsv", sep="\t")
    metrics, summary, compo, recon, ood, residuals = compute_benchmark_metrics(batch, method_results)
    metrics.to_csv(condition_dir / "per_sample_metrics.tsv", sep="\t", index=False)
    summary.to_csv(condition_dir / "summary.tsv", sep="\t", index=False)
    if timing is not None:
        timing.to_csv(condition_dir / "method_runtime.tsv", sep="\t", index=False)
    for key in compo:
        compo[key].to_csv(condition_dir / f"{key}__pred_compo.tsv", sep="\t")
        recon[key].to_csv(condition_dir / f"{key}__pred_recon.tsv", sep="\t")
        ood[key].to_csv(condition_dir / f"{key}__pred_ood.tsv", sep="\t")
        residuals[key].to_csv(condition_dir / f"{key}__positive_residual.tsv", sep="\t")
    if make_plots:
        save_standard_plots(batch, metrics, compo, ood, condition_dir)
    return metrics, summary


def save_standard_plots(batch, metrics, compo, ood, condition_dir):
    figs = {}
    figs["profile_noise_qc"] = plot_profile_noise_qc(batch)[0]
    true_known = batch["Y_compo_true"].mask(batch["Y__OOD__mask"].astype(bool), 0.0)
    figs["composition_scatter_grid"] = plot_compo_scatter_grid(true_known, compo)[0]
    figs["metric_hist_grid"] = plot_metric_hist_grid(metrics)[0]
    true_ood = batch["Y_compo_true"].where(batch["Y__OOD__mask"].astype(bool), 0.0).sum(1)
    figs["ood_scatter_grid"] = plot_ood_scatter_grid(true_ood, ood)[0]
    for name, fig in figs.items():
        fig.savefig(Path(condition_dir) / f"{name}.png", dpi=180, bbox_inches="tight")
        fig.savefig(Path(condition_dir) / f"{name}.pdf", bbox_inches="tight")
        plt.close(fig)


def _normalise_methods_spec(methods):
    """Return a clean list of method names from list-like, comma text, JSON text, or repr text."""
    if methods is None:
        return list(METHOD_ORDER)
    if isinstance(methods, float) and np.isnan(methods):
        return list(METHOD_ORDER)
    if isinstance(methods, np.ndarray):
        methods = methods.tolist()
    if isinstance(methods, str):
        text = methods.strip()
        if text in {"", "auto", "None", "nan"}:
            return list(METHOD_ORDER)
        parsed = None
        if (text.startswith("[") and text.endswith("]")) or (text.startswith("(") and text.endswith(")")):
            try:
                import ast
                parsed = ast.literal_eval(text)
            except Exception:
                parsed = None
        if isinstance(parsed, (list, tuple, set, np.ndarray)):
            methods = parsed
        else:
            methods = [x for x in text.replace(";", ",").replace(" ", ",").split(",") if x]
    if isinstance(methods, (set, tuple)):
        methods = list(methods)
    if not isinstance(methods, list):
        try:
            methods = list(methods)
        except TypeError:
            methods = [methods]
    return [str(x) for x in methods]


def expected_files(condition_dir, methods):
    methods = _normalise_methods_spec(methods)
    base = ["benchmark__batch.pkl", "per_sample_metrics.tsv", "summary.tsv", "method_runtime.tsv"]
    method_files = []
    for method in methods:
        method_files.extend([f"{method}__pred_compo.tsv", f"{method}__pred_recon.tsv", f"{method}__pred_ood.tsv"])
    return [Path(condition_dir) / x for x in base + method_files]


def read_condition_outputs(condition_dir, methods=None):
    condition_dir = Path(condition_dir)
    methods = _normalise_methods_spec(methods or METHOD_ORDER)
    files = expected_files(condition_dir, methods)
    exists = {p.name: p.exists() for p in files}
    complete = all(exists.values())
    summary = pd.read_csv(condition_dir / "summary.tsv", sep="\t") if (condition_dir / "summary.tsv").exists() else pd.DataFrame()
    metrics = pd.read_csv(condition_dir / "per_sample_metrics.tsv", sep="\t") if (condition_dir / "per_sample_metrics.tsv").exists() else pd.DataFrame()
    timing = pd.read_csv(condition_dir / "method_runtime.tsv", sep="\t") if (condition_dir / "method_runtime.tsv").exists() else pd.DataFrame()
    status = pd.DataFrame([{"condition_dir": str(condition_dir), "complete": complete,
                            "n_expected_files": len(files), "n_done_files": int(sum(exists.values())),
                            "missing_files": json.dumps([k for k, v in exists.items() if not v])}])
    return status, summary, metrics, timing


def _config_scalar_for_column(value):
    """Make a job-table metadata value safe for assignment to a DataFrame column."""
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, np.ndarray):
        value = value.tolist()
    if isinstance(value, set):
        value = sorted(value)
    if isinstance(value, (list, tuple, dict)):
        return json.dumps(value, default=str)
    return value


def attach_config_columns(df, config_row):
    if df.empty:
        return df
    out = df.copy()
    for key, value in config_row.items():
        if key not in out.columns:
            out[key] = _config_scalar_for_column(value)
    return out


def read_submitted_results(job_table, methods=None):
    statuses, summaries, metrics, timings = [], [], [], []
    for _, row in job_table.iterrows():
        row_methods = methods if methods is not None else row.get("methods", METHOD_ORDER)
        status, summary, metric, timing = read_condition_outputs(row["condition_dir"], methods=row_methods)
        row_dict = row.to_dict()
        statuses.append(attach_config_columns(status, row_dict))
        summaries.append(attach_config_columns(summary, row_dict))
        metrics.append(attach_config_columns(metric, row_dict))
        timings.append(attach_config_columns(timing, row_dict))
    return pd.concat(statuses, ignore_index=True), pd.concat(summaries, ignore_index=True), pd.concat(metrics, ignore_index=True), pd.concat(timings, ignore_index=True)

# ============================================================================
# Batch-job bookkeeping and programmatic benchmark entry points
# ============================================================================


def make_job_table(root, modes, depth_bins, noise_bins, compo_bins, active_bins, cosmic_signatures=None, methods_by_mode=None):
    rows = []
    for mode in modes:
        mode = normalize_mode(mode)
        active_values = active_bins if mode in {"no_ood", "random"} else ["NA"]
        signatures = cosmic_signatures if mode == "cosmic_titration" and cosmic_signatures else [None]
        for depth in depth_bins:
            for noise in noise_bins:
                for compo in compo_bins:
                    for active in active_values:
                        for sig in signatures:
                            cdir = condition_path(root, mode, noise, depth, active, compo, signature=sig)
                            rows.append({"mode": mode, "depth": depth, "noise": noise, "compo": str(compo),
                                         "active": active, "signature": sig, "condition_dir": str(cdir),
                                         "methods": (methods_by_mode or {}).get(mode, METHOD_ORDER)})
    return pd.DataFrame(rows)

def batch_progress_summary(batch):
    meta = batch["M_sampl_meta"]
    n_sample = int(batch["X_profl_data"].shape[0])
    n_ref = int(batch["R_refsigpool"].shape[0])
    n_ood = int(batch["Y__OOD__mask"].astype(bool).any(axis=1).sum()) if "Y__OOD__mask" in batch else 0
    ratio = float(meta["noise_status"].astype(str).eq("in_band").mean()) if "noise_status" in meta else float("nan")
    sig = meta["titer_signature"].iloc[0] if "titer_signature" in meta and len(meta) else None
    target = f", titer_signature={sig}" if sig not in {None, "", "nan"} else ""
    return f"n_samples={n_sample}, n_ref_pool={n_ref}, n_ood_samples={n_ood}, noise_in_band={ratio:.3f}{target}"


def run_benchmark_unit(bank, M_bank, cfg, mode, unit_label, runners, method_keys=None, seed=0,
                       save_dir=None, make_plots=True, verbose=True):
    mode = normalize_mode(mode)
    method_keys = method_keys or list(runners.keys())
    log_msg(f"{unit_label} | generate batch start: mode={mode}, seed={seed}", verbose)
    t0 = time.perf_counter()
    batch = generate_benchmark_batch(bank, M_bank, cfg=cfg, mode=mode, random_state=seed, batch_id=f"{mode}_{unit_label}")
    log_msg(f"{unit_label} | generate batch done in {time.perf_counter() - t0:.2f}s: {batch_progress_summary(batch)}", verbose)
    ref_mask = ref_mask_from_benchmark(batch, full_reference=True)
    method_results, timing_rows = {}, []
    for j, key in enumerate(method_keys, 1):
        log_msg(f"{unit_label} | method {j}/{len(method_keys)} queued: {METHOD_LABELS.get(key, key)}", verbose)
        RUN_method_timed(key, runners[key], batch, ref_mask, method_results, timing_rows, unit_label=unit_label, verbose=verbose)
    timing = pd.DataFrame(timing_rows)
    record = {"unit_label": unit_label, "batch": batch, "method_results": method_results, "timing": timing}
    if save_dir is not None:
        save_dir = ensure_dir(save_dir)
        ref_mask.astype(int).to_csv(save_dir / "ref_mask.tsv", sep="\t")
        log_msg(f"{unit_label} | saving unit outputs: {save_dir}", verbose)
        save_benchmark_outputs(batch, method_results, save_dir, timing=timing, make_plots=make_plots)
    return record





# ============================================================================
# Rebuttal plotting V2: compact plot-cache, natural ordering, AI/A4 styling
# ============================================================================

PLOT_CACHE_VERSION = "2.3"
DEFAULT_MSE_YLIM = (0.0, 0.0105)
A4_PORTRAIT_IN = (8.2677, 11.6929)
A4_LANDSCAPE_IN = (11.6929, 8.2677)

# Deliberately compact: these are enough for the rebuttal plots and avoid
# serializing dozens of unused mean/median/std columns plus long paths/JSON.
DEFAULT_PLOT_METRICS = [
    "composition_mse_mean",
    "known_signature_mse_mean",
    "oracle_full_mse_mean",
    "oracle_full_sse_mean",
    "oracle_full_rmse_mean",
    "oracle_full_tae_mean",
    "catalog_collapsed_mse_mean",
    "catalog_collapsed_sse_mean",
    "ood_mass_abs_error_mean",
    "ood_mass_sqerr_mean",
    "paired_known_mse_mean",
    "paired_collapsed_mse_mean",
    "recon_mse_mean",
    "active_sensitivity_mean",
    "active_specificity_mean",
    "active_precision_mean",
    "active_F1_mean",
    "true_ood_mass_mean",
    "pred_ood_mass_mean",
    "paired_target_mse",
    "paired_target_r2",
]
DEFAULT_DIAGNOSTIC_METRICS = [
    "generator_profile_cosine_mean",
    "generator_profile_tv_mean",
    "profile_effective_channels_mean",
    "active_pair_max_cosine_mean",
    "weighted_nearest_ref_cosine_mean",
    "reference_nn_cosine_mean",
    "reference_nn_cosine_median",
    "reference_nn_cosine_max",
    "true_effective_signatures_mean",
    "true_min_active_weight_mean",
    "true_max_active_weight_mean",
]
DEFAULT_PLOT_META = [
    "plot_cache_version", "benchmark", "aggregation", "condition_id", "manifest_row", "batch_idx", "summary_unit",
    "paired_variant", "use_OOC", "ooc_scheme", "use_OOR", "oor_total", "oor_each", "oor_scheme",
    "depth_bin", "active_bin", "active_bin_actual", "compo_alpha", "noise_bin", "ref_label",
    "cancer_type", "reference_scheme", "method", "method_label", "n_samples",
]


def apply_ai_style(font_size=6.5):
    """Matplotlib defaults that survive direct placement into an A4 Illustrator file.

    The figure dimensions are kept in physical inches; save PDFs without bbox_inches='tight'
    if exact panel dimensions matter. Type-42 embedding keeps text editable in Illustrator.
    """
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "Liberation Sans", "DejaVu Sans"],
        "font.size": float(font_size),
        "axes.labelsize": float(font_size),
        "axes.titlesize": float(font_size) + 0.5,
        "xtick.labelsize": float(font_size) - 0.5,
        "ytick.labelsize": float(font_size) - 0.5,
        "legend.fontsize": float(font_size) - 0.5,
        "axes.linewidth": 0.55,
        "xtick.major.width": 0.55,
        "ytick.major.width": 0.55,
        "xtick.major.size": 2.5,
        "ytick.major.size": 2.5,
        "lines.linewidth": 0.70,
        "patch.linewidth": 0.55,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "svg.fonttype": "none",
        "savefig.transparent": False,
    })




def new_a4_canvas(orientation="portrait", nrows=3, ncols=2, **kwargs):
    """Exact A4 canvas for assembling multiple rebuttal panels without later scaling."""
    size = A4_PORTRAIT_IN if str(orientation).lower().startswith("p") else A4_LANDSCAPE_IN
    return plt.subplots(int(nrows), int(ncols), figsize=size, constrained_layout=True, **kwargs)


def save_ai_figure(fig, path, dpi=600):
    """Save while preserving the figure's exact physical dimensions."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=dpi, bbox_inches=None)
    return path


def natural_sort_key(value):
    """Natural order for ranges such as 100-300, 1000-4000 and 1-3, 4-6, 7-10."""
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return ((9, ""),)
    if isinstance(value, (bool, np.bool_)):
        return ((0, int(value)),)
    if isinstance(value, (int, float, np.integer, np.floating)) and np.isfinite(value):
        return ((0, float(value)),)
    if isinstance(value, tuple):
        return tuple(x for item in value for x in natural_sort_key(item))
    text = str(value).strip()
    parts = re.split(r"(-?\d+(?:\.\d+)?)", text)
    key = []
    for x in parts:
        if not x:
            continue
        try:
            key.append((0, float(x)))
        except ValueError:
            key.append((1, x.lower()))
    return tuple(key)


def resolve_condition_order(df, condition_col, manual_order=None):
    """Return observed condition keys in natural order, unless a manual list is supplied."""
    cols = _condition_cols(condition_col)
    if manual_order is not None:
        out = []
        for x in manual_order:
            if len(cols) == 1 and isinstance(x, tuple) and len(x) == 1:
                x = x[0]
            out.append(x)
        return out
    tmp = df.dropna(subset=cols, how="any")
    vals = _tuple_key_frame(tmp, cols).drop_duplicates().tolist()
    return sorted(vals, key=natural_sort_key)


def _apply_filters(df, filters=None):
    if not filters:
        return df
    out = df
    for key, val in filters.items():
        if key not in out.columns:
            raise KeyError(f"filter column not found: {key}")
        vals = val if isinstance(val, (list, tuple, set, np.ndarray, pd.Series)) else [val]
        out = out[out[key].isin(list(vals))]
    return out


def _pretty_metric_label(metric):
    labels = {
        "composition_mse_mean": "Composition MSE",
        "known_signature_mse_mean": "Known-signature MSE",
        "oracle_full_mse_mean": "Full-truth MSE",
        "oracle_full_rmse_mean": "Full-truth RMSE",
        "oracle_full_tae_mean": "Full-truth total absolute error",
        "catalog_collapsed_mse_mean": "Known + OOC-bin MSE",
        "paired_known_mse_mean": "Paired shared-known MSE",
        "paired_collapsed_mse_mean": "Paired known + OOC MSE",
        "recon_mse_mean": "Reconstruction MSE",
    }
    return labels.get(metric, str(metric).replace("_mean", "").replace("_", " ").title())


def _set_xtick_rotation(ax, rotation=0):
    for tick in ax.get_xticklabels():
        tick.set_rotation(rotation)
        tick.set_ha("right" if rotation else "center")


def plot_grouped_method_boxplot(summary_all, ax, condition_col, metric="composition_mse_mean", condition_order=None,
                                method_order=None, filters=None, showfliers=False, method_colors=None, legend=True,
                                box_width=0.72, group_gap=0.28, x_axis="condition", condition_colors=None,
                                natural_sort=True, ylim=None, xlabel=None, ylabel=None, xtick_rotation=0,
                                legend_kwargs=None):
    """Publication-sized grouped boxplot with deterministic condition ordering.

    ``condition_order`` accepts scalar values for one condition column and tuples for multiple
    columns. Without an explicit order, ranges are sorted numerically rather than lexically.
    """
    df = _apply_filters(summary_all.copy(), filters)
    cond_cols = _condition_cols(condition_col)
    missing = [c for c in cond_cols if c not in df.columns]
    if missing:
        raise KeyError(f"boxplot condition columns not found: {missing}")
    if metric not in df.columns:
        raise KeyError(f"metric not found: {metric}")
    df["__condition__"] = _tuple_key_frame(df, cond_cols)
    if condition_order is None:
        condition_order = resolve_condition_order(df, cond_cols) if natural_sort else list(dict.fromkeys(df["__condition__"].dropna()))
    condition_order = list(condition_order)
    method_order = list(method_order or [m for m in METHOD_ORDER if m in set(df["method"])])
    if not condition_order or not method_order:
        return {"positions": [], "labels": [], "data": []}

    method_colors = METHOD_COLORS if method_colors is None else method_colors
    cycle = plt.rcParams["axes.prop_cycle"].by_key().get("color", [f"C{i}" for i in range(10)])
    mcolors = {m: method_colors.get(m, method_colors.get(METHOD_LABELS.get(m, m), cycle[j % len(cycle)])) for j, m in enumerate(method_order)}
    ccolors = {c: (condition_colors or {}).get(c, cycle[j % len(cycle)]) for j, c in enumerate(condition_order)}

    x_axis = str(x_axis).lower()
    if x_axis not in {"condition", "method"}:
        raise ValueError("x_axis must be 'condition' or 'method'")
    majors = condition_order if x_axis == "condition" else method_order
    minors = method_order if x_axis == "condition" else condition_order
    cluster_width = min(0.84, max(0.50, len(minors) * 0.11))
    one_width = cluster_width / max(len(minors), 1)
    centers = np.arange(len(majors), dtype=float) * (1.0 + float(group_gap))
    positions, data, labels = [], [], []

    for i, major in enumerate(majors):
        for j, minor in enumerate(minors):
            cond, method = (major, minor) if x_axis == "condition" else (minor, major)
            mask = df["__condition__"].map(lambda x: x == cond) & df["method"].eq(method)
            vals = df.loc[mask, metric].replace([np.inf, -np.inf], np.nan).dropna().to_numpy(float)
            if not vals.size:
                continue
            pos = centers[i] + (j - (len(minors) - 1) / 2.0) * one_width
            color = mcolors[method] if x_axis == "condition" else ccolors[cond]
            bp = ax.boxplot(
                [vals], positions=[pos], widths=one_width * box_width, showfliers=showfliers,
                patch_artist=True, manage_ticks=False,
                medianprops={"color": "#222222", "linewidth": 0.85},
                whiskerprops={"color": "#222222", "linewidth": 0.55},
                capprops={"color": "#222222", "linewidth": 0.55},
                boxprops={"edgecolor": "#222222", "linewidth": 0.55},
            )
            bp["boxes"][0].set_facecolor(color)
            positions.append(pos); data.append(vals); labels.append(METHOD_LABELS.get(method, method))

    ticklabels = [_format_condition_key(x) for x in majors] if x_axis == "condition" else [METHOD_LABELS.get(x, x) for x in majors]
    ax.set_xticks(centers, ticklabels)
    _set_xtick_rotation(ax, xtick_rotation)
    default_xlabel = " × ".join(c.replace("_bin", "").replace("_", " ").title() for c in cond_cols) if x_axis == "condition" else "Method"
    ax.set_xlabel(default_xlabel if xlabel is None else xlabel)
    ax.set_ylabel(_pretty_metric_label(metric) if ylabel is None else ylabel)
    if ylim is not None:
        ax.set_ylim(*ylim)
    if legend:
        if x_axis == "condition":
            handles = [patches.Patch(facecolor=mcolors[m], edgecolor="#222222", linewidth=0.45, label=METHOD_LABELS.get(m, m)) for m in method_order]
        else:
            handles = [patches.Patch(facecolor=ccolors[c], edgecolor="#222222", linewidth=0.45, label=_format_condition_key(c).replace("\n", " | ")) for c in condition_order]
        lk = {"frameon": False, "ncol": min(4, len(handles)), "loc": "best", "handlelength": 1.0, "columnspacing": 0.8, "handletextpad": 0.35}
        if legend_kwargs:
            lk.update(legend_kwargs)
        ax.legend(handles=handles, **lk)
    return {"positions": positions, "labels": labels, "data": data, "centers": centers,
            "condition_order": condition_order, "method_colors": mcolors, "condition_colors": ccolors}


def plot_method_metric_heatmap(summary_all, ax, condition_col, metric="composition_mse_mean", condition_order=None,
                               method_order=None, filters=None, aggfunc="median", vlim=DEFAULT_MSE_YLIM,
                               cmap="viridis", annotate=True, annotation_fmt=".4f", colorbar=True,
                               xlabel=None, ylabel="Method", xtick_rotation=45):
    """One heatmap per dataset: rows are methods and columns are naturally ordered conditions."""
    df = _apply_filters(summary_all.copy(), filters)
    cols = _condition_cols(condition_col)
    missing = [c for c in cols if c not in df.columns]
    if missing:
        raise KeyError(f"heatmap condition columns not found: {missing}")
    if metric not in df.columns:
        raise KeyError(f"metric not found: {metric}")
    df["__condition__"] = _tuple_key_frame(df, cols)
    condition_order = list(condition_order or resolve_condition_order(df, cols))
    method_order = list(method_order or [m for m in METHOD_ORDER if m in set(df["method"])])
    mat = df.pivot_table(index="method", columns="__condition__", values=metric, aggfunc=aggfunc)
    mat = mat.reindex(index=method_order, columns=condition_order)
    vals = mat.to_numpy(float)
    im = ax.imshow(vals, aspect="auto", cmap=cmap,
                   vmin=None if vlim is None else vlim[0], vmax=None if vlim is None else vlim[1])
    ax.set_xticks(range(len(condition_order)), [_format_condition_key(x) for x in condition_order])
    _set_xtick_rotation(ax, xtick_rotation)
    ax.set_yticks(range(len(method_order)), [METHOD_LABELS.get(m, m) for m in method_order])
    ax.set_xlabel(" × ".join(c.replace("_bin", "").replace("_", " ").title() for c in cols) if xlabel is None else xlabel)
    ax.set_ylabel(ylabel)
    if annotate:
        for i in range(vals.shape[0]):
            for j in range(vals.shape[1]):
                if np.isfinite(vals[i, j]):
                    ax.text(j, i, format(vals[i, j], annotation_fmt), ha="center", va="center", fontsize=max(4.5, plt.rcParams["font.size"] - 1.5))
    if colorbar:
        cb = ax.figure.colorbar(im, ax=ax, fraction=0.026, pad=0.018)
        cb.set_label(_pretty_metric_label(metric))
        cb.outline.set_linewidth(0.45)
    return mat


def plot_grouped_method_violin(metrics_all, ax, condition_col, metric="composition_mse_mean", condition_order=None,
                               method_order=None, filters=None, split=None, split_order=None, method_colors=None,
                               legend=True, show_median=True, violin_width=0.88, group_gap=0.28,
                               natural_sort=True, ylim=None, xlabel=None, ylabel=None, xtick_rotation=0,
                               split_labels=None, legend_kwargs=None):
    """Two-level split violin for batch/mini-batch summaries.

    Split violins intentionally accept exactly two levels. Three-level comparisons should use
    ``plot_grouped_method_boxplot`` so that no level is encoded by a fake third 'half'.
    """
    df = _apply_filters(metrics_all.copy(), filters)
    cond_cols = _condition_cols(condition_col)
    missing = [c for c in cond_cols if c not in df.columns]
    if missing:
        raise KeyError(f"violin condition columns not found: {missing}")
    if metric not in df.columns:
        raise KeyError(f"metric not found: {metric}")
    df["__condition__"] = _tuple_key_frame(df, cond_cols)
    if condition_order is None:
        condition_order = resolve_condition_order(df, cond_cols) if natural_sort else list(dict.fromkeys(df["__condition__"].dropna()))
    condition_order = list(condition_order)
    method_order = list(method_order or [m for m in METHOD_ORDER if m in set(df["method"])])
    method_colors = METHOD_COLORS if method_colors is None else method_colors
    cycle = plt.rcParams["axes.prop_cycle"].by_key().get("color", [f"C{i}" for i in range(10)])
    colors = {m: method_colors.get(m, method_colors.get(METHOD_LABELS.get(m, m), cycle[j % len(cycle)])) for j, m in enumerate(method_order)}
    split_cols = [] if split is None else _condition_cols(split)
    if len(split_cols) > 1:
        raise ValueError("split accepts one column with exactly two levels")
    split_col = split_cols[0] if split_cols else None
    split_vals = [] if split_col is None else list(split_order or sorted(df[split_col].dropna().unique().tolist(), key=natural_sort_key))
    if split_col is not None and len(split_vals) != 2:
        raise ValueError(f"split column {split_col} must have exactly two plotted levels; got {split_vals}. Use a boxplot for 3+ levels.")

    centers = np.arange(len(condition_order), dtype=float) * (1.0 + float(group_gap))
    cluster_width = min(0.84, max(0.50, len(method_order) * 0.11))
    one_width = cluster_width / max(len(method_order), 1)
    split_alpha = [0.42, 0.92]
    for i, cond in enumerate(condition_order):
        for j, method in enumerate(method_order):
            pos = centers[i] + (j - (len(method_order) - 1) / 2.0) * one_width
            base = df[df["__condition__"].map(lambda x: x == cond) & df["method"].eq(method)]
            groups = [(None, base)] if split_col is None else [(sv, base[base[split_col].eq(sv)]) for sv in split_vals]
            for k, (_, g) in enumerate(groups):
                vals = g[metric].replace([np.inf, -np.inf], np.nan).dropna().to_numpy(float)
                if not len(vals):
                    continue
                vp = ax.violinplot([vals], positions=[pos], widths=one_width * violin_width, showmedians=False, showextrema=False)
                body = vp["bodies"][0]
                body.set_facecolor(colors[method]); body.set_edgecolor("#222222"); body.set_linewidth(0.50)
                body.set_alpha(split_alpha[k] if split_col else 0.82)
                if split_col is not None:
                    verts = body.get_paths()[0].vertices
                    verts[:, 0] = np.minimum(verts[:, 0], pos) if k == 0 else np.maximum(verts[:, 0], pos)
                if show_median:
                    med = float(np.median(vals)); half = one_width * violin_width * 0.18
                    if split_col is None:
                        ax.plot([pos - half, pos + half], [med, med], color="#222222", lw=0.80, zorder=4)
                    elif k == 0:
                        ax.plot([pos - half, pos], [med, med], color="#222222", lw=0.75, zorder=4)
                    else:
                        ax.plot([pos, pos + half], [med, med], color="#222222", lw=0.75, zorder=4)
    ax.set_xticks(centers, [_format_condition_key(x) for x in condition_order])
    _set_xtick_rotation(ax, xtick_rotation)
    ax.set_xlabel(" × ".join(c.replace("_bin", "").replace("_", " ").title() for c in cond_cols) if xlabel is None else xlabel)
    ax.set_ylabel(_pretty_metric_label(metric) if ylabel is None else ylabel)
    if ylim is not None:
        ax.set_ylim(*ylim)
    if legend:
        mh = [patches.Patch(facecolor=colors[m], edgecolor="#222222", linewidth=0.45, label=METHOD_LABELS.get(m, m)) for m in method_order]
        lk = {"frameon": False, "ncol": min(4, len(mh)), "loc": "upper left", "handlelength": 1.0, "columnspacing": 0.8, "handletextpad": 0.35}
        if legend_kwargs:
            lk.update(legend_kwargs)
        leg1 = ax.legend(handles=mh, **lk); ax.add_artist(leg1)
        if split_col is not None:
            split_labels = split_labels or {split_vals[0]: str(split_vals[0]), split_vals[1]: str(split_vals[1])}
            sh = [patches.Patch(facecolor="#888888", edgecolor="#222222", linewidth=0.45, alpha=split_alpha[k], label=split_labels.get(sv, str(sv))) for k, sv in enumerate(split_vals)]
            ax.legend(handles=sh, frameon=False, loc="upper right", handlelength=1.0, handletextpad=0.35)
    return {"centers": centers, "condition_order": condition_order, "method_colors": colors, "split_values": split_vals}


def _scalar_plot_meta(value):
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, np.ndarray):
        value = value.tolist()
    if isinstance(value, (list, tuple, dict, set)):
        return json.dumps(list(value) if isinstance(value, set) else value, default=str)
    return value


def _parse_oor_meta(row):
    raw = row.get("oor_weights_json", "[]")
    try:
        weights = json.loads(str(raw)) if pd.notna(raw) else []
    except Exception:
        weights = []
    weights = [float(x) for x in weights]
    total = float(sum(weights))
    each = float(weights[0]) if weights and np.allclose(weights, weights[0]) else np.nan
    if not weights:
        label = "no OOR"
    elif np.isfinite(each):
        label = f"OOR {total:g} total"
    else:
        label = "OOR " + "+".join(f"{x:g}" for x in weights)
    return {"use_OOR": bool(total > 0), "oor_total": total, "oor_each": each, "oor_scheme": label}


def resolve_manifest_condition_dir(manifest_path, raw_condition_dir):
    """Resolve an absolute path from the original machine against a copied/extracted run root."""
    manifest_path = Path(manifest_path).expanduser().resolve()
    root = manifest_path.parent
    raw = Path(str(raw_condition_dir)).expanduser()
    if raw.exists():
        return raw
    parts = list(raw.parts)
    if root.name in parts:
        i = len(parts) - 1 - parts[::-1].index(root.name)
        cand = root.joinpath(*parts[i + 1:])
        if cand.exists():
            return cand
    for cand in (root / raw.name, root / "medo" / raw.name):
        if cand.exists():
            return cand
    return root / raw.name


def _row_cosine(A, B):
    A = np.asarray(A, float); B = np.asarray(B, float)
    den = np.linalg.norm(A, axis=1) * np.linalg.norm(B, axis=1)
    return np.divide((A * B).sum(1), den, out=np.zeros(len(A), float), where=den > 1e-12)


def augment_saved_metrics(metrics, result_dir, include_oracle=True, include_diagnostics=True):
    """Add metrics derivable from saved truth/predictions, without rerunning any method.

    In particular ``oracle_full_mse`` keeps OOC/OOR truth instead of zeroing it. That makes
    matched complete-vs-incomplete-reference comparisons use the same target vector.
    """
    if metrics is None or metrics.empty:
        return pd.DataFrame() if metrics is None else metrics
    result_dir = Path(result_dir)
    pkl = result_dir / "benchmark__batch.pkl"
    if not pkl.exists():
        return metrics.copy()
    try:
        with open(pkl, "rb") as fh:
            batch = pickle.load(fh)
    except Exception as exc:
        warnings.warn(f"Could not read {pkl}: {exc}")
        return metrics.copy()

    out = metrics.copy()
    out["sample_id"] = out["sample_id"].astype(str)
    Y = batch.get("Y_compo_true")
    R = batch.get("R_refsigpool")
    X = batch.get("X_count_data")
    O = batch.get("Y__OOD__mask")
    if not isinstance(Y, pd.DataFrame):
        return out
    Y = Y.astype(float).copy(); Y.index = Y.index.astype(str)
    # Binary support recovery is evaluated on observable/catalogued signatures. OOC/OOR truth
    # is evaluated separately as residual mass, matching compute_benchmark_metrics().
    Y_binary = Y
    if isinstance(O, pd.DataFrame):
        O_binary = O.reindex(index=Y.index, columns=Y.columns, fill_value=False).astype(bool)
        Y_binary = Y.mask(O_binary, 0.0)
    out = _backfill_active_binary_metrics(out, Y_binary, result_dir, threshold=0.01, overwrite=False)
    smap = out["sample_id"]
    nactive = Y.gt(0).sum(1)
    out["true_n_active"] = smap.map(nactive)
    out["active_bin_actual"] = out["true_n_active"].map(lambda z: _active_bin_label(int(z)) if pd.notna(z) else np.nan)
    yarr = Y.to_numpy(float)
    eff_sig = 1.0 / np.maximum((yarr ** 2).sum(1), 1e-12)
    pos = yarr > 1e-12
    min_w = np.where(pos, yarr, np.nan)
    max_w = np.where(pos, yarr, np.nan)
    truth_diag = pd.DataFrame({
        "true_effective_signatures": eff_sig,
        "true_min_active_weight": np.nanmin(min_w, axis=1),
        "true_max_active_weight": np.nanmax(max_w, axis=1),
    }, index=Y.index)
    for col in truth_diag.columns:
        out[col] = smap.map(truth_diag[col])

    if isinstance(X, pd.DataFrame):
        X = X.astype(float).copy(); X.index = X.index.astype(str)
        out["depth_actual"] = smap.map(X.sum(1))

    if include_diagnostics and isinstance(R, pd.DataFrame) and isinstance(X, pd.DataFrame):
        R = R.astype(float)
        common = [s for s in Y.index if s in X.index]
        YY = Y.reindex(index=common, columns=R.index, fill_value=0.0)
        XX = X.reindex(index=common, columns=R.columns, fill_value=0.0)
        expected = YY.to_numpy(float) @ R.to_numpy(float)
        expected = expected / np.maximum(expected.sum(1, keepdims=True), 1e-12)
        observed = XX.to_numpy(float)
        observed = observed / np.maximum(observed.sum(1, keepdims=True), 1e-12)
        diag = pd.DataFrame(index=common)
        diag["generator_profile_cosine"] = _row_cosine(observed, expected)
        diag["generator_profile_tv"] = 0.5 * np.abs(observed - expected).sum(1)
        diag["profile_effective_channels"] = 1.0 / np.maximum((expected ** 2).sum(1), 1e-12)

        Rarr = R.to_numpy(float)
        Rn = Rarr / np.maximum(np.linalg.norm(Rarr, axis=1, keepdims=True), 1e-12)
        C = Rn @ Rn.T
        np.fill_diagonal(C, np.nan)
        ref_nn = np.nanmax(C, axis=1) if len(C) else np.asarray([], float)
        ref_stats = {
            "reference_nn_cosine_mean": float(np.nanmean(ref_nn)) if ref_nn.size else np.nan,
            "reference_nn_cosine_median": float(np.nanmedian(ref_nn)) if ref_nn.size else np.nan,
            "reference_nn_cosine_max": float(np.nanmax(ref_nn)) if ref_nn.size else np.nan,
        }
        for col, val in ref_stats.items():
            out[col] = val
        max_pair = []; weighted_nearest = []
        for sid in common:
            y = YY.loc[sid].to_numpy(float)
            act = np.flatnonzero(y > 1e-12)
            if len(act) >= 2:
                sub = C[np.ix_(act, act)]
                finite = sub[np.isfinite(sub)]
                max_pair.append(float(np.max(finite)) if finite.size else np.nan)
            else:
                max_pair.append(np.nan)
            if len(act):
                nearest = np.nanmax(C[act, :], axis=1)
                weighted_nearest.append(float(np.average(nearest, weights=y[act])))
            else:
                weighted_nearest.append(np.nan)
        diag["active_pair_max_cosine"] = max_pair
        diag["weighted_nearest_ref_cosine"] = weighted_nearest
        for col in diag.columns:
            out[col] = smap.map(diag[col])

    if include_oracle:
        oracle_rows = []
        O_bool = None
        if isinstance(O, pd.DataFrame):
            O_bool = O.reindex(index=Y.index, columns=Y.columns, fill_value=False).astype(bool)
        for method in out["method"].dropna().astype(str).unique():
            pred_path = result_dir / f"{method}__pred_compo.tsv"
            if not pred_path.exists():
                continue
            try:
                pred = pd.read_csv(pred_path, sep="\t", index_col=0).astype(float)
            except Exception:
                continue
            pred.index = pred.index.astype(str)
            pred = pred.reindex(index=Y.index, columns=Y.columns, fill_value=0.0).fillna(0.0)
            err = pred.to_numpy(float) - Y.to_numpy(float)
            tmp = pd.DataFrame({
                "sample_id": Y.index,
                "method": method,
                "oracle_full_mse": np.mean(err ** 2, axis=1),
                "oracle_full_sse": np.sum(err ** 2, axis=1),
                "oracle_full_rmse": np.sqrt(np.mean(err ** 2, axis=1)),
                "oracle_full_tae": np.sum(np.abs(err), axis=1),
            })

            # Catalog-aware error: all signatures marked OOD/OOR are collapsed into one
            # unknown-mass bin. This gives residual-aware methods credit for detecting that
            # mass without pretending they can name a signature absent from the fitting catalog.
            # It is directly comparable across conditions only when the OOD mask denotes the
            # same excluded catalog coordinates (e.g. Medo no-OOR vs OOR). Native paired
            # simulations should instead use paired_collapsed_mse, because Y_pair_OOD_mask
            # fixes the exact held-out target coordinate across the two variants.
            if O_bool is not None:
                ood_path = result_dir / f"{method}__pred_ood.tsv"
                pred_ood = pd.Series(0.0, index=Y.index)
                if ood_path.exists():
                    try:
                        oo_df = pd.read_csv(ood_path, sep="\t", index_col=0)
                        oo_df.index = oo_df.index.astype(str)
                        if oo_df.shape[1]:
                            pred_ood = pd.to_numeric(oo_df.iloc[:, 0], errors="coerce").reindex(Y.index).fillna(0.0)
                    except Exception:
                        pass
                cmse, csse, true_mass = [], [], []
                for sid in Y.index:
                    mask = O_bool.loc[sid].to_numpy(bool)
                    yt = Y.loc[sid].to_numpy(float)
                    yp = pred.loc[sid].to_numpy(float)
                    known = ~mask
                    t_mass = float(yt[mask].sum())
                    ctrue = np.r_[yt[known], t_mass]
                    cpred = np.r_[yp[known], float(pred_ood.loc[sid])]
                    diff = cpred - ctrue
                    cmse.append(float(np.mean(diff ** 2)))
                    csse.append(float(np.sum(diff ** 2)))
                    true_mass.append(t_mass)
                tmp["catalog_collapsed_mse"] = cmse
                tmp["catalog_collapsed_sse"] = csse
                tmp["ood_mass_abs_error"] = np.abs(np.asarray(true_mass) - pred_ood.reindex(Y.index).to_numpy(float))
                tmp["ood_mass_sqerr"] = (np.asarray(true_mass) - pred_ood.reindex(Y.index).to_numpy(float)) ** 2
            oracle_rows.append(tmp)
        if oracle_rows:
            oracle = pd.concat(oracle_rows, ignore_index=True)
            derived_cols = [
                "oracle_full_mse", "oracle_full_sse", "oracle_full_rmse", "oracle_full_tae",
                "catalog_collapsed_mse", "catalog_collapsed_sse", "ood_mass_abs_error", "ood_mass_sqerr",
            ]
            cols_to_drop = [c for c in derived_cols if c in out.columns]
            if cols_to_drop:
                out = out.drop(columns=cols_to_drop)
            out = out.merge(oracle, on=["sample_id", "method"], how="left")
    return out


def _summary_from_metrics(metrics, meta, aggregation="batch"):
    if metrics.empty:
        return pd.DataFrame()
    core = metrics.copy()
    # metadata is attached after aggregation, so strings/manifest fields never get mistaken for metrics
    summ = summarize_metrics(core)
    for k, v in meta.items():
        if k not in summ.columns:
            summ[k] = _scalar_plot_meta(v)
    summ["aggregation"] = aggregation
    return summ


def compact_plot_summary(summary, metrics=None, include_diagnostics=True, extra_columns=None):
    if summary is None or summary.empty:
        return pd.DataFrame()
    metrics = list(DEFAULT_PLOT_METRICS if metrics is None else metrics)
    if include_diagnostics:
        metrics += [x for x in DEFAULT_DIAGNOSTIC_METRICS if x not in metrics]
    wanted = list(DEFAULT_PLOT_META) + metrics + list(extra_columns or [])
    cols = [c for c in wanted if c in summary.columns]
    out = summary.loc[:, list(dict.fromkeys(cols))].copy()
    out.insert(0, "plot_cache_version", PLOT_CACHE_VERSION) if "plot_cache_version" not in out.columns else None
    # Shrink verbose object fields to categories in memory; TSV remains plain and portable.
    for c in out.select_dtypes(include="object").columns:
        if out[c].nunique(dropna=False) < max(100, len(out) // 10):
            out[c] = out[c].astype("category")
    return out


def _manifest_meta(label, row, row_idx, batch_idx=None, variant=None, reference_scheme=None):
    keep = ["condition_id", "depth_bin", "active_bin", "compo_alpha", "noise_bin", "ref_label", "cancer_type"]
    meta = {"benchmark": label, "manifest_row": int(row_idx)}
    for k in keep:
        if k in row.index and pd.notna(row[k]):
            meta[k] = _scalar_plot_meta(row[k])
    if batch_idx is not None:
        meta["batch_idx"] = int(batch_idx)
        meta["summary_unit"] = f"batch_{int(batch_idx):03d}"
    if variant is not None:
        meta["paired_variant"] = str(variant)
        meta["use_OOC"] = str(variant) != "no_OOC"
        meta["ooc_scheme"] = str(variant)
    if str(label).lower() == "medo" or str(row.get("mode", "")).lower() == "medo" or "oor_weights_json" in row.index:
        meta.update(_parse_oor_meta(row))
    if reference_scheme is not None:
        meta["reference_scheme"] = str(reference_scheme)
    return meta


def _existing_batch_dirs(condition_dir, n_batches=None):
    condition_dir = Path(condition_dir)
    dirs = sorted([x for x in condition_dir.glob("batch_*") if x.is_dir()], key=lambda x: natural_sort_key(x.name)) if condition_dir.exists() else []
    if dirs:
        return dirs
    if n_batches is None:
        return []
    return [condition_dir / f"batch_{i:03d}" for i in range(int(n_batches))]


def build_plot_summary_from_manifest(label, manifest_path, kind="auto", active_strata=False, n_minibatches=10,
                                     jiang_reference_schemes=("cancer_prior", "full_union", "full_exclusive"),
                                     rozen_reference_schemes=None,
                                     include_oracle=True, include_diagnostics=True, verbose=True, progress=False):
    """Read completed results once and return a compact batch-level plotting table.

    For Medo (or any dataset where realized complexity matters), ``active_strata=True`` adds
    ``aggregation='batch_active'`` rows. The resulting TSV is self-contained for plotting.
    """
    manifest_path = Path(manifest_path).expanduser().resolve()
    man = pd.read_csv(manifest_path, sep="\t")
    if str(kind).lower() == "auto":
        kind = "jiang" if ("n_batches" not in man.columns and {"cancer_type", "n_samples", "condition_dir"}.issubset(man.columns)) else "batched"
    kind = str(kind).lower()
    # Backwards compatibility: older notebooks may still pass the old reference-scheme keyword
    # or kind label. New code and user-facing labels consistently use Jiang (first author).
    if rozen_reference_schemes is not None:
        jiang_reference_schemes = rozen_reference_schemes
    pieces = []

    if kind == "batched":
        row_iter = man.iterrows()
        if progress and tqdm is not None:
            row_iter = tqdm(row_iter, total=len(man), desc=f"{label}: conditions", unit="condition")
        for row_idx, row in row_iter:
            cdir = resolve_manifest_condition_dir(manifest_path, row["condition_dir"])
            variants = [None]
            if "paired_variants_json" in man.columns and pd.notna(row.get("paired_variants_json")):
                try:
                    variants = json.loads(str(row["paired_variants_json"]))
                except Exception:
                    variants = [None]
            bdirs = _existing_batch_dirs(cdir, row.get("n_batches", None))
            batch_iter = bdirs
            if progress and tqdm is not None:
                batch_iter = tqdm(bdirs, desc=f"{label}: batches", unit="batch", leave=False)
            for bdir in batch_iter:
                m = re.search(r"(\d+)$", bdir.name)
                bidx = int(m.group(1)) if m else 0
                for variant in variants:
                    rdir = bdir if variant is None else bdir / str(variant)
                    mp = rdir / "per_sample_metrics.tsv"
                    if not mp.exists():
                        continue
                    met = pd.read_csv(mp, sep="\t")
                    met = augment_saved_metrics(met, rdir, include_oracle=include_oracle, include_diagnostics=include_diagnostics)
                    meta = _manifest_meta(label, row, row_idx, bidx, variant=variant)
                    pieces.append(_summary_from_metrics(met, meta, aggregation="batch"))
                    if active_strata and "active_bin_actual" in met.columns:
                        for abin, g in met.groupby("active_bin_actual", dropna=True, sort=False):
                            meta2 = dict(meta); meta2["active_bin_actual"] = abin
                            pieces.append(_summary_from_metrics(g, meta2, aggregation="batch_active"))
        if verbose:
            print(f"{label}: loaded {len(pieces)} completed batch summaries from {manifest_path}")

    elif kind in {"jiang", "rozen"}:
        row_iter = man.iterrows()
        if progress and tqdm is not None:
            row_iter = tqdm(row_iter, total=len(man), desc=f"{label}: conditions", unit="condition")
        for row_idx, row in row_iter:
            base = resolve_manifest_condition_dir(manifest_path, row["condition_dir"])
            for scheme in jiang_reference_schemes:
                rdir = base / str(scheme)
                mp = rdir / "per_sample_metrics.tsv"
                if not mp.exists():
                    continue
                met = pd.read_csv(mp, sep="\t")
                met = augment_saved_metrics(met, rdir, include_oracle=include_oracle, include_diagnostics=include_diagnostics)
                sample_ids = sorted(met["sample_id"].astype(str).unique(), key=natural_sort_key)
                chunks = np.array_split(np.asarray(sample_ids, dtype=object), int(n_minibatches))
                sid_to_mb = {str(s): i for i, chunk in enumerate(chunks) for s in chunk}
                met["mini_batch_idx"] = met["sample_id"].astype(str).map(sid_to_mb).astype(int)
                for mb, g in met.groupby("mini_batch_idx", sort=True):
                    meta = _manifest_meta(label, row, row_idx, int(mb), reference_scheme=scheme)
                    meta["summary_unit"] = f"mini_{int(mb):02d}"
                    pieces.append(_summary_from_metrics(g, meta, aggregation="mini_batch"))
        if verbose:
            print(f"{label}: loaded {len(pieces)} Jiang mini-batch summaries from {manifest_path}")
    else:
        raise ValueError(f"Unknown benchmark kind={kind}")

    if not pieces:
        return pd.DataFrame()
    full = pd.concat(pieces, ignore_index=True, sort=False)
    return compact_plot_summary(full, include_diagnostics=include_diagnostics)


def save_plot_summary(summary, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    compression = "gzip" if str(path).endswith(".gz") else None
    summary.to_csv(path, sep="\t", index=False, float_format="%.8g", compression=compression)
    return path


def load_plot_summary(path):
    path = Path(path)
    out = pd.read_csv(path, sep="\t", low_memory=False)
    if "plot_cache_version" in out.columns:
        versions = set(out["plot_cache_version"].dropna().astype(str))
        if versions and versions != {PLOT_CACHE_VERSION}:
            warnings.warn(f"Plot cache version {sorted(versions)} differs from helper version {PLOT_CACHE_VERSION}; rebuild if required metrics are missing.")
    return out


def load_or_build_plot_summary(label, summary_path, manifest_path=None, kind="auto", active_strata=False,
                               rebuild=False, require_columns=None, **kwargs):
    """Fast path for plotting: use the cache if present; touch the manifest only to build/rebuild it.

    ``require_columns`` provides a light-touch forward-compatibility hook for older compact
    caches. If the cache exists but misses a requested derived metric (for example
    ``active_precision_mean`` in older Medo summaries), we rebuild it from saved batch outputs
    rather than silently plotting an inferred or stale surrogate. With ``require_columns=None``,
    existing caches are left untouched, preserving the historical fast-path behavior.
    """
    summary_path = Path(summary_path).expanduser()
    required = list(require_columns or [])
    if summary_path.exists() and not rebuild:
        out = load_plot_summary(summary_path)
        if "benchmark" not in out.columns:
            out["benchmark"] = label
        missing = [c for c in required if c not in out.columns]
        if not missing:
            return out
        if manifest_path is None:
            warnings.warn(f"Plot summary {summary_path} is missing columns {missing} but no manifest_path was provided; returning the old cache as-is.")
            return out
        warnings.warn(f"Plot summary {summary_path} is missing columns {missing}; rebuilding from manifest.")
    if manifest_path is None:
        raise FileNotFoundError(f"Plot summary not found: {summary_path}; manifest_path is required for first build")
    out = build_plot_summary_from_manifest(label, manifest_path, kind=kind, active_strata=active_strata, **kwargs)
    save_plot_summary(out, summary_path)
    return out


def plot_cache_size_report(summary, path=None):
    """Small QC report useful before writing a large full-run cache."""
    mem = int(summary.memory_usage(deep=True).sum()) if summary is not None else 0
    return {
        "rows": 0 if summary is None else int(len(summary)),
        "columns": 0 if summary is None else int(summary.shape[1]),
        "memory_MB": mem / 1024**2,
        "file_MB": (Path(path).stat().st_size / 1024**2) if path is not None and Path(path).exists() else np.nan,
        "cache_version": PLOT_CACHE_VERSION,
    }


# ============================================================================
# Binary-support tradeoff plots for rebuttal follow-ups
# ============================================================================


def _f1_from_precision_recall(precision, recall, eps=1e-12):
    precision = np.asarray(precision, float)
    recall = np.asarray(recall, float)
    return 2.0 * precision * recall / np.maximum(precision + recall, eps)


def _draw_f1_isocurves(ax, levels=(0.2, 0.4, 0.6, 0.8), xlim=(0.0, 1.0), color="#9a9a9a", lw=0.45):
    """Overlay iso-F1 contours in precision-recall space."""
    x = np.linspace(max(float(xlim[0]), 1e-4), float(xlim[1]), 500)
    for f1 in levels:
        denom = 2.0 * x - float(f1)
        y = np.divide(float(f1) * x, denom, out=np.full_like(x, np.nan), where=denom > 1e-12)
        mask = np.isfinite(y) & (y >= 0.0) & (y <= 1.0)
        if not np.any(mask):
            continue
        ax.plot(x[mask], y[mask], color=color, lw=lw, zorder=0)
        xi = x[mask][-1]; yi = y[mask][-1]
        ax.text(xi - 0.02, yi + 0.012, f"F1={float(f1):.1f}", fontsize=max(4.5, plt.rcParams["font.size"] - 1.5),
                color=color, ha="right", va="bottom", rotation=-18)


def summarize_binary_tradeoff(summary_all, condition_col="depth_bin", filters=None, method_order=None,
                              x_metric="active_sensitivity_mean", y_metric="active_precision_mean",
                              composition_metric=None, error="sd"):
    """Aggregate batch-level support metrics for precision-recall style plots.

    This helper works on the compact plot-cache table, so it does not require reopening every
    sample file or rerunning any method. ``composition_metric`` can be any batch-level mean error
    column already present in the summary, such as ``oracle_full_mse_mean`` or
    ``catalog_collapsed_mse_mean``.
    """
    df = _apply_filters(summary_all.copy(), filters)
    cols = _condition_cols(condition_col)
    for c in cols:
        if c not in df.columns:
            raise KeyError(f"tradeoff condition column not found: {c}")
    for c in [x_metric, y_metric]:
        if c not in df.columns:
            raise KeyError(f"tradeoff metric not found: {c}")
    if composition_metric is not None and composition_metric not in df.columns:
        raise KeyError(f"composition metric not found: {composition_metric}")
    df = df.copy()
    df["__condition__"] = _tuple_key_frame(df, cols)
    if method_order is None:
        method_order = [m for m in METHOD_ORDER if m in set(df["method"])]
    recs = []
    for method in method_order:
        sub = df[df["method"].eq(method)]
        if sub.empty:
            continue
        for cond, g in sub.groupby("__condition__", sort=False):
            x = pd.to_numeric(g[x_metric], errors="coerce").replace([np.inf, -np.inf], np.nan).dropna().to_numpy(float)
            y = pd.to_numeric(g[y_metric], errors="coerce").replace([np.inf, -np.inf], np.nan).dropna().to_numpy(float)
            if not len(x) or not len(y):
                continue
            x_mean = float(np.nanmean(x)); y_mean = float(np.nanmean(y))
            if str(error).lower() == "sem":
                x_err = float(np.nanstd(x, ddof=1) / math.sqrt(max(len(x), 1))) if len(x) > 1 else 0.0
                y_err = float(np.nanstd(y, ddof=1) / math.sqrt(max(len(y), 1))) if len(y) > 1 else 0.0
            elif error in {None, False, "none"}:
                x_err = 0.0; y_err = 0.0
            else:
                x_err = float(np.nanstd(x, ddof=1)) if len(x) > 1 else 0.0
                y_err = float(np.nanstd(y, ddof=1)) if len(y) > 1 else 0.0
            row = {"method": method, "method_label": METHOD_LABELS.get(method, method), "condition": cond,
                   "n": int(min(len(x), len(y))), x_metric: x_mean, y_metric: y_mean,
                   f"{x_metric}_err": x_err, f"{y_metric}_err": y_err,
                   "derived_F1": float(_f1_from_precision_recall(y_mean, x_mean))}
            if composition_metric is not None:
                comp = pd.to_numeric(g[composition_metric], errors="coerce").replace([np.inf, -np.inf], np.nan).dropna().to_numpy(float)
                if len(comp):
                    row[composition_metric] = float(np.nanmean(comp))
            recs.append(row)
    out = pd.DataFrame(recs)
    if out.empty:
        return out
    out["condition_label"] = out["condition"].map(_format_condition_key)
    return out


def plot_binary_precision_recall(summary_all, ax, condition_col="depth_bin", filters=None, method_order=None,
                                 condition_order=None, x_metric="active_sensitivity_mean",
                                 y_metric="active_precision_mean", error="sd", connect=True,
                                 method_colors=None, condition_markers=None, show_legend=True,
                                 legend_kwargs=None, composition_metric=None,
                                 composition_visual=None, composition_better="lower",
                                 composition_label=None, label_points=False,
                                 xlim=(0.0, 1.0), ylim=(0.0, 1.0), title=None):
    """Precision-recall summary plot with optional composition-aware marker sizing.

    The second channel is intentionally visual rather than a bespoke hybrid score: support
    recovery stays on the axes, while composition correctness can be added via marker size.
    This makes it clear when a method has good support recovery but worse weight estimation, or
    vice versa.
    """
    tab = summarize_binary_tradeoff(summary_all, condition_col=condition_col, filters=filters,
                                    method_order=method_order, x_metric=x_metric, y_metric=y_metric,
                                    composition_metric=composition_metric, error=error)
    if tab.empty:
        return tab
    cols = _condition_cols(condition_col)
    if condition_order is None:
        condition_order = resolve_condition_order(_apply_filters(summary_all.copy(), filters), cols)
    condition_order = list(condition_order)
    method_order = list(method_order or [m for m in METHOD_ORDER if m in set(tab["method"])])
    method_colors = METHOD_COLORS if method_colors is None else method_colors
    cycle = plt.rcParams["axes.prop_cycle"].by_key().get("color", [f"C{i}" for i in range(10)])
    mcolors = {m: method_colors.get(m, method_colors.get(METHOD_LABELS.get(m, m), cycle[j % len(cycle)])) for j, m in enumerate(method_order)}
    default_markers = ["o", "s", "^", "D", "v", "P", "X", "*"]
    cond_markers = {c: (condition_markers or {}).get(c, default_markers[j % len(default_markers)]) for j, c in enumerate(condition_order)}

    _draw_f1_isocurves(ax, xlim=xlim)
    ax.set_xlim(*xlim); ax.set_ylim(*ylim)
    ax.set_xlabel("Recall / sensitivity")
    ax.set_ylabel("Precision")
    if title is not None:
        ax.set_title(title)

    size_map = None
    if composition_metric is not None and composition_visual == "size" and composition_metric in tab.columns:
        vals = tab[composition_metric].to_numpy(float)
        finite = vals[np.isfinite(vals)]
        if finite.size:
            lo, hi = float(np.nanmin(finite)), float(np.nanmax(finite))
            def _size(v):
                if not np.isfinite(v) or hi <= lo + 1e-15:
                    return 45.0
                z = (v - lo) / (hi - lo)
                z = 1.0 - z if str(composition_better).lower().startswith("l") else z
                return float(28.0 + 70.0 * z)
            size_map = _size

    for method in method_order:
        g = tab[tab["method"].eq(method)].copy()
        if g.empty:
            continue
        g["__order__"] = g["condition"].map(lambda x: condition_order.index(x) if x in condition_order else 9999)
        g = g.sort_values("__order__")
        x = g[x_metric].to_numpy(float); y = g[y_metric].to_numpy(float)
        if connect and len(g) > 1:
            ax.plot(x, y, color=mcolors[method], lw=0.75, alpha=0.75, zorder=1)
        for _, row in g.iterrows():
            cond = row["condition"]
            ms = size_map(row[composition_metric]) if (size_map is not None and composition_metric in row.index) else 15.0
            ax.errorbar(float(row[x_metric]), float(row[y_metric]),
                        xerr=float(row[f"{x_metric}_err"]), yerr=float(row[f"{y_metric}_err"]),
                        fmt=cond_markers.get(cond, "o"), ms=math.sqrt(ms), lw=0.75, capsize=1.8,
                        color=mcolors[method], mec=mcolors[method], mfc=mcolors[method], alpha=0.95, zorder=3)
            if label_points:
                txt = _format_condition_key(cond).replace("\n", " | ")
                if composition_metric is not None and composition_metric in row.index and pd.notna(row[composition_metric]):
                    txt += f"\n{(composition_label or _pretty_metric_label(composition_metric))}={float(row[composition_metric]):.4f}"
                ax.text(float(row[x_metric]) + 0.012, float(row[y_metric]) + 0.012, txt,
                        fontsize=max(4.5, plt.rcParams["font.size"] - 1.5), color=mcolors[method])

    if show_legend:
        mh = [Line2D([0], [0], color=mcolors[m], marker="o", lw=0.9, markersize=4.2,
                     label=METHOD_LABELS.get(m, m)) for m in method_order if m in set(tab["method"])]
        ch = [Line2D([0], [0], color="#555555", marker=cond_markers[c], lw=0, markersize=4.2,
                     label=_format_condition_key(c).replace("\n", " | ")) for c in condition_order if c in set(tab["condition"])]
        lk = {"frameon": False, "loc": "lower left", "ncol": min(2, max(1, len(mh))), "handlelength": 1.2, "columnspacing": 0.8, "handletextpad": 0.35}
        if legend_kwargs:
            lk.update(legend_kwargs)
        leg1 = ax.legend(handles=mh, **lk); ax.add_artist(leg1)
        if ch:
            ax.legend(handles=ch, frameon=False, loc="upper left", handlelength=1.0, handletextpad=0.35, title="Condition")
        if size_map is not None:
            label = composition_label or _pretty_metric_label(composition_metric)
            ax.text(0.99, 0.02, f"Marker size proportional to better {label}", transform=ax.transAxes,
                    ha="right", va="bottom", fontsize=max(4.5, plt.rcParams["font.size"] - 1.4), color="#4b4b4b")
    return tab
# ============================================================================
# Custom-reference identifiability pre-flight
# ============================================================================

def reference_identifiability_check(reference: pd.DataFrame, model=None, model_path=None, *,
                                      focus_signatures=None, geometry_threshold=0.85,
                                      depth_bin="1000-4000", noise_bin="0.95-1.00",
                                      titer_steps=(0.25, 0.50, 1.00), n_reps=3,
                                      random_state=19970717, refine=False):
    """Fast geometry + simulation screen for a custom SBS96 reference.

    The geometry stage scans every signature pair.  The simulation stage reuses
    the existing benchmark titration generator and, by default, only simulates
    signatures whose nearest neighbor exceeds ``geometry_threshold``.  This is
    intended as a pre-flight diagnostic for confusable references (for example a
    de-novo signature close to SBS5), not as a replacement for a full benchmark.

    Parameters
    ----------
    reference
        Rows=signatures, columns=SigFormer SBS96 contexts.
    model / model_path
        Existing ``CLASS_wrapper_SigFormer`` instance or checkpoint path.  When
        neither is supplied the packaged default checkpoint is used.
    focus_signatures
        Optional signatures to simulate in addition to geometry-flagged ones.

    Returns
    -------
    dict with ``pairs``, ``recovery`` and ``sample_metrics`` DataFrames.
    """
    R = data_v9.standardize_refsig(reference)
    if R.index.duplicated().any():
        dup = R.index[R.index.duplicated()].astype(str).tolist()
        raise ValueError(f"reference contains duplicated signature names: {dup[:5]}")

    C = data_v9.cosine_matrix(R.to_numpy(float))
    pair_rows = []
    for i, j in combinations(range(len(R)), 2):
        pair_rows.append({"signature_a": str(R.index[i]), "signature_b": str(R.index[j]),
                          "cosine": float(C[i, j])})
    pairs = pd.DataFrame(pair_rows).sort_values("cosine", ascending=False, ignore_index=True)
    if len(pairs):
        pairs["geometry_flag"] = pairs["cosine"] >= float(geometry_threshold)
    else:
        pairs["geometry_flag"] = pd.Series(dtype=bool)

    nearest = {}
    for i, sig in enumerate(R.index):
        if len(R) <= 1:
            nearest[str(sig)] = (None, 0.0)
        else:
            row = C[i].copy(); row[i] = -np.inf; j = int(np.argmax(row))
            nearest[str(sig)] = (str(R.index[j]), float(row[j]))

    focus = [] if focus_signatures is None else [str(x) for x in focus_signatures]
    missing = [x for x in focus if x not in R.index]
    if missing:
        raise KeyError(f"focus signatures not found in reference: {missing}")
    targets = [str(sig) for sig in R.index if nearest[str(sig)][1] >= float(geometry_threshold)]
    targets = list(dict.fromkeys(targets + focus))
    if not targets:
        recovery = pd.DataFrame(columns=["signature", "nearest_signature", "nearest_cosine",
                                         "pure_self_recovery_median", "pure_max_leak_median",
                                         "target_mae", "top1_accuracy_pure", "simulation_flag"])
        return {"pairs": pairs, "recovery": recovery, "sample_metrics": pd.DataFrame()}

    M = data_v9.summarize_refsig(R)
    M["ref_type"], M["is_cosmic"], M["is_mock"] = "fundamental", True, False
    M["ref_index"] = np.arange(len(M))
    if model is None:
        if model_path is None:
            from .. import DEFAULT_MODEL_PATH
            model_path = DEFAULT_MODEL_PATH
        model = CLASS_wrapper_SigFormer(str(model_path), device=None, refine=bool(refine))

    sample_rows = []
    for k, target in enumerate(targets):
        cfg = MAKE_config_batch(mode="cosmic_titration", BSize=1,
                                REF_size={"COSMIC": len(R), "MOCK": 0},
                                depth_bin=depth_bin, noise_bin=noise_bin,
                                active_bin="1-3", compo_bin=1.0, pcNOM=0.0,
                                titer_steps=list(titer_steps), titer_std=0.0,
                                titer_nsmps=int(n_reps), titration_bg_active="1-2",
                                titer_signature=target, noise_in_band_min=0.0)
        batch = generate_benchmark_batch(R, M, cfg=cfg, mode="cosmic_titration",
                                         random_state=stable_seed(random_state, "reference_qc", target, k),
                                         batch_id=f"reference_qc_{k:04d}")
        ref_mask = ref_mask_from_benchmark(batch, full_reference=True)
        out = model(batch["X_count_data"], R, ref_mask)
        pred = out[0] if not isinstance(out, dict) else out.get("compo", out.get("composition"))
        pred = pred.reindex(index=batch["Y_compo_true"].index, columns=R.index, fill_value=0.0)
        truth = batch["Y_compo_true"].reindex(columns=R.index, fill_value=0.0)
        meta = batch["M_sampl_meta"]
        for sid in truth.index:
            p = pred.loc[sid]
            others = p.drop(index=target)
            top = str(p.idxmax()) if len(p) else ""
            sample_rows.append({
                "signature": target, "sample_id": str(sid),
                "titer_actual": float(meta.loc[sid, "titer_actual"]),
                "true_target": float(truth.loc[sid, target]),
                "pred_target": float(p[target]),
                "max_other": float(others.max()) if len(others) else 0.0,
                "top_pred_signature": top,
                "target_abs_error": abs(float(p[target]) - float(truth.loc[sid, target])),
            })

    sample_metrics = pd.DataFrame(sample_rows)
    rec_rows = []
    for target, g in sample_metrics.groupby("signature", sort=False):
        pure = g[g["true_target"] >= 0.999]
        near_name, near_cos = nearest[target]
        pure_self = float(pure["pred_target"].median()) if len(pure) else np.nan
        pure_leak = float(pure["max_other"].median()) if len(pure) else np.nan
        top1 = float((pure["top_pred_signature"] == target).mean()) if len(pure) else np.nan
        mae = float(g["target_abs_error"].median())
        sim_flag = bool((np.isfinite(pure_self) and pure_self < 0.70) or
                        (np.isfinite(pure_leak) and pure_leak > 0.20) or
                        (np.isfinite(top1) and top1 < 0.80))
        rec_rows.append({"signature": target, "nearest_signature": near_name,
                         "nearest_cosine": near_cos,
                         "pure_self_recovery_median": pure_self,
                         "pure_max_leak_median": pure_leak,
                         "target_mae": mae, "top1_accuracy_pure": top1,
                         "simulation_flag": sim_flag})
    recovery = pd.DataFrame(rec_rows).sort_values(["simulation_flag", "nearest_cosine"], ascending=[False, False], ignore_index=True)
    return {"pairs": pairs, "recovery": recovery, "sample_metrics": sample_metrics}

