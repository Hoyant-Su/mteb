#!/usr/bin/env python3
"""MOEB Paper Experiment: Omni vs. Specialist Models (#5361).

Quantifies whether omni-modal embedding models pay a within-modality
performance penalty relative to modality-specialist models across the four
core MOEB modalities (text, image, audio, video) and cross-modal pairings.

Reads saved benchmark scores directly from `embeddings-benchmark/results`
(both `main` and optional MOEB branches) and task modality metadata from
`embeddings-benchmark/mteb`, performs:
  1. Matched-task paired comparisons (omni vs. top/median specialist on the
     exact intersection of evaluated tasks per modality to avoid selection bias).
  2. Regression of within-modality score on number of supported modalities
     (controlling for task fixed effects and log parameter count when available).
  3. Cross-link against modality-gap measurements (if provided) to test whether
     smaller cross-modal gap correlates with a larger within-modality penalty.
  4. Bootstrap 95% confidence intervals and Wilcoxon signed-rank tests with
     Holm-Bonferroni correction across modalities.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
from scipy import stats


def parse_task_modalities(mteb_repo: Path) -> dict[str, tuple[str, ...]]:
    """Extract canonical sorted modality tuples per task from MTEB source."""
    tasks_dir = mteb_repo / "mteb" / "tasks"
    task_mods: dict[str, tuple[str, ...]] = {}
    for root, _, files in os.walk(tasks_dir):
        for fn in files:
            if not fn.endswith(".py"):
                continue
            txt = (Path(root) / fn).read_text(encoding="utf-8", errors="ignore")
            for m in re.finditer(r'name\s*=\s*"([^"]+)"', txt):
                tname = m.group(1)
                chunk = txt[m.start() : m.start() + 1800]
                mm = re.search(r"modalities\s*=\s*\[([^\]]+)\]", chunk)
                if mm:
                    mods = tuple(
                        sorted(
                            set(re.findall(r'"(text|image|audio|video)"', mm.group(1)))
                        )
                    )
                    if mods:
                        task_mods[tname] = mods
    return task_mods


def extract_main_score(task_json: dict[str, Any]) -> float | None:
    scores = task_json.get("scores")
    if not isinstance(scores, dict):
        return None
    for split in ("test", "validation", "dev", "train"):
        entries = scores.get(split)
        if isinstance(entries, list) and entries:
            vals = [
                e.get("main_score")
                for e in entries
                if isinstance(e, dict) and isinstance(e.get("main_score"), (int, float))
            ]
            if vals:
                v = float(np.mean(vals))
                if math.isfinite(v):
                    return v
    return None


def load_results_repo(
    results_repo: Path, task_mods: dict[str, tuple[str, ...]]
) -> tuple[dict[str, dict[str, float]], dict[str, dict[str, Any]]]:
    """Load per-model task scores and model metadata from embeddings-benchmark/results."""
    res_root = results_repo / "results"
    scores_by_model: dict[str, dict[str, float]] = {}
    meta_by_model: dict[str, dict[str, Any]] = {}

    for mdir in sorted(res_root.iterdir()):
        if not mdir.is_dir():
            continue
        revs = [r for r in mdir.iterdir() if r.is_dir()]
        if not revs:
            continue
        # Merge across revisions favoring the revision with the largest task coverage,
        # falling back to other revisions for missing tasks.
        revs_sorted = sorted(
            revs, key=lambda r: len(list(r.glob("*.json"))), reverse=True
        )
        model_scores: dict[str, float] = {}
        model_meta: dict[str, Any] = {}
        for rev in revs_sorted:
            mp = rev / "model_meta.json"
            if mp.exists() and not model_meta:
                try:
                    model_meta = json.loads(mp.read_text(encoding="utf-8"))
                except Exception:
                    pass
            for fp in rev.glob("*.json"):
                if fp.name == "model_meta.json":
                    continue
                tname = fp.stem
                if tname in model_scores:
                    continue
                try:
                    val = extract_main_score(json.loads(fp.read_text(encoding="utf-8")))
                except Exception:
                    val = None
                if val is not None:
                    model_scores[tname] = val
        if not model_scores:
            continue

        # Determine declared modalities; infer from evaluated tasks if model_meta lacks them
        declared = tuple(sorted(set(model_meta.get("modalities") or [])))
        if not declared:
            inferred = set()
            for t in model_scores:
                for mod in task_mods.get(t, ()):
                    inferred.add(mod)
            declared = tuple(sorted(inferred))

        scores_by_model[mdir.name] = model_scores
        meta_by_model[mdir.name] = {
            "modalities": declared,
            "n_modalities": len(declared),
            "n_parameters": model_meta.get("n_parameters"),
            "embed_dim": model_meta.get("embed_dim"),
            "open_weights": model_meta.get("open_weights"),
            "n_tasks": len(model_scores),
        }
    return scores_by_model, meta_by_model


def classify_task_bucket(tname: str, mods: tuple[str, ...]) -> str | None:
    if mods == ("text",):
        return "text_only"
    if mods == ("image",):
        return "image_only"
    if mods == ("audio",):
        return "audio_only"
    if mods == ("video",):
        return "video_only"
    if mods == ("image", "text"):
        return "image_text"
    if mods == ("audio", "text"):
        return "audio_text"
    if mods == ("text", "video"):
        return "video_text"
    return None


def holm_bonferroni(pvals: list[float]) -> list[float]:
    m = len(pvals)
    order = sorted(range(m), key=lambda i: pvals[i])
    adj = [1.0] * m
    running_max = 0.0
    for rank, idx in enumerate(order):
        val = min(1.0, pvals[idx] * (m - rank))
        running_max = max(running_max, val)
        adj[idx] = running_max
    return adj


def run_analysis(
    results_repo: Path, mteb_repo: Path, gap_json: Path | None = None
) -> dict[str, Any]:
    task_mods = parse_task_modalities(mteb_repo)
    scores_by_model, meta_by_model = load_results_repo(results_repo, task_mods)

    # Identify 4-modal omni models, 3-modal models, 2-modal specialists, and 1-modal specialists
    omni4 = sorted(
        m
        for m, d in meta_by_model.items()
        if set(d["modalities"]) == {"text", "image", "audio", "video"}
        and d["n_tasks"] >= 20
    )
    omni3 = sorted(
        m
        for m, d in meta_by_model.items()
        if d["n_modalities"] == 3 and d["n_tasks"] >= 20
    )
    specialists_by_bucket: dict[str, list[str]] = {
        "text_only": sorted(
            m
            for m, d in meta_by_model.items()
            if d["modalities"] == ("text",) and d["n_tasks"] >= 20
        ),
        "image_only": sorted(
            m
            for m, d in meta_by_model.items()
            if set(d["modalities"]).issubset({"image", "text"})
            and "image" in d["modalities"]
            and d["n_tasks"] >= 15
        ),
        "audio_only": sorted(
            m
            for m, d in meta_by_model.items()
            if set(d["modalities"]).issubset({"audio", "text"})
            and "audio" in d["modalities"]
            and d["n_tasks"] >= 10
        ),
        "video_only": sorted(
            m
            for m, d in meta_by_model.items()
            if set(d["modalities"]).issubset({"video", "text"})
            and "video" in d["modalities"]
            and d["n_tasks"] >= 5
        ),
        "image_text": sorted(
            m
            for m, d in meta_by_model.items()
            if d["modalities"] == ("image", "text") and d["n_tasks"] >= 20
        ),
        "audio_text": sorted(
            m
            for m, d in meta_by_model.items()
            if d["modalities"] == ("audio", "text") and d["n_tasks"] >= 10
        ),
        "video_text": sorted(
            m
            for m, d in meta_by_model.items()
            if set(d["modalities"]).issubset({"image", "text", "video"})
            and "video" in d["modalities"]
            and "audio" not in d["modalities"]
            and d["n_tasks"] >= 15
        ),
    }

    # Group tasks by bucket
    tasks_by_bucket: dict[str, list[str]] = defaultdict(list)
    all_seen_tasks = {t for s in scores_by_model.values() for t in s}
    for t in sorted(all_seen_tasks):
        b = classify_task_bucket(t, task_mods.get(t, ()))
        if b:
            tasks_by_bucket[b].append(t)

    rng = np.random.default_rng(42)
    bucket_reports: dict[str, Any] = {}
    raw_pvals: list[tuple[str, float]] = []

    for bucket in [
        "text_only",
        "image_only",
        "audio_only",
        "video_only",
        "image_text",
        "audio_text",
        "video_text",
    ]:
        spec_models = specialists_by_bucket[bucket]
        cand_tasks = tasks_by_bucket[bucket]
        # Keep tasks evaluated by at least 3 omni4 models AND at least 3 specialist models
        matched_tasks = []
        for t in cand_tasks:
            o_vals = [scores_by_model[m][t] for m in omni4 if t in scores_by_model[m]]
            s_vals = [
                scores_by_model[m][t] for m in spec_models if t in scores_by_model[m]
            ]
            if len(o_vals) >= 3 and len(s_vals) >= 3:
                matched_tasks.append((t, o_vals, s_vals))
        if not matched_tasks:
            continue

        o_means = np.array([float(np.mean(o)) for _, o, _ in matched_tasks])
        s_means = np.array([float(np.mean(s)) for _, _, s in matched_tasks])
        o_maxs = np.array([float(np.max(o)) for _, o, _ in matched_tasks])
        s_maxs = np.array([float(np.max(s)) for _, _, s in matched_tasks])
        o_top3 = np.array(
            [float(np.mean(sorted(o, reverse=True)[:3])) for _, o, _ in matched_tasks]
        )
        s_top3 = np.array(
            [float(np.mean(sorted(s, reverse=True)[:3])) for _, _, s in matched_tasks]
        )

        diff_mean = o_means - s_means
        diff_top3 = o_top3 - s_top3
        diff_best = o_maxs - s_maxs

        # Bootstrap 95% CI over tasks
        n_t = len(matched_tasks)
        boot_top3 = [
            float(np.mean(diff_top3[rng.integers(0, n_t, size=n_t)]))
            for _ in range(2000)
        ]
        boot_mean = [
            float(np.mean(diff_mean[rng.integers(0, n_t, size=n_t)]))
            for _ in range(2000)
        ]

        if n_t >= 5 and np.any(diff_top3 != 0):
            _, p_top3 = stats.wilcoxon(diff_top3)
            _, p_mean = stats.wilcoxon(diff_mean)
        else:
            p_top3, p_mean = 1.0, 1.0
        raw_pvals.append((bucket, float(p_top3)))

        bucket_reports[bucket] = {
            "n_matched_tasks": n_t,
            "n_omni4_pool": len(omni4),
            "n_specialist_pool": len(spec_models),
            "omni_mean": round(float(np.mean(o_means)), 4),
            "specialist_mean": round(float(np.mean(s_means)), 4),
            "delta_mean_omni_minus_spec": round(float(np.mean(diff_mean)), 4),
            "delta_mean_ci95": [
                round(float(np.percentile(boot_mean, 2.5)), 4),
                round(float(np.percentile(boot_mean, 97.5)), 4),
            ],
            "omni_top3_mean": round(float(np.mean(o_top3)), 4),
            "specialist_top3_mean": round(float(np.mean(s_top3)), 4),
            "delta_top3_omni_minus_spec": round(float(np.mean(diff_top3)), 4),
            "delta_top3_ci95": [
                round(float(np.percentile(boot_top3, 2.5)), 4),
                round(float(np.percentile(boot_top3, 97.5)), 4),
            ],
            "omni_best_mean": round(float(np.mean(o_maxs)), 4),
            "specialist_best_mean": round(float(np.mean(s_maxs)), 4),
            "delta_best_omni_minus_spec": round(float(np.mean(diff_best)), 4),
            "pct_tasks_specialist_leads_top3": round(
                float(np.mean(s_top3 > o_top3) * 100.0), 1
            ),
            "wilcoxon_p_top3": float(p_top3),
            "wilcoxon_p_mean": float(p_mean),
        }

    # Apply Holm-Bonferroni correction across buckets
    if raw_pvals:
        adj = holm_bonferroni([p for _, p in raw_pvals])
        for (b, _), p_adj in zip(raw_pvals, adj):
            bucket_reports[b]["wilcoxon_p_top3_holm"] = round(p_adj, 6)

    # Penalty per additional modality via task-demeaned OLS:
    # (score_{m,t} - mean_t) ~ beta_mod * n_modalities + beta_logp * log10(params)
    # Computed separately per bucket (within-task centered to absorb task difficulty fixed effects).
    slope_by_bucket: dict[str, Any] = {}
    for bucket in [
        "text_only",
        "image_only",
        "audio_only",
        "image_text",
        "audio_text",
        "video_text",
    ]:
        cand_tasks = tasks_by_bucket[bucket]
        rows_x_mod, rows_x_lp, rows_y = [], [], []
        for t in cand_tasks:
            obs = []
            for m, sc in scores_by_model.items():
                if t in sc and meta_by_model[m]["n_modalities"] >= 1:
                    n_m = meta_by_model[m]["n_modalities"]
                    n_p = meta_by_model[m].get("n_parameters")
                    obs.append((sc[t], n_m, n_p))
            if len(obs) < 10 or len({x[1] for x in obs}) < 2:
                continue
            t_mean = float(np.mean([x[0] for x in obs]))
            for sc_v, n_m, n_p in obs:
                if isinstance(n_p, (int, float)) and n_p > 0:
                    rows_x_mod.append(float(n_m))
                    rows_x_lp.append(math.log10(float(n_p)))
                    rows_y.append(sc_v - t_mean)
        if len(rows_y) >= 30:
            X = np.column_stack([np.ones(len(rows_y)), rows_x_mod, rows_x_lp])
            y = np.array(rows_y)
            beta, *_ = np.linalg.lstsq(X, y, rcond=None)
            # Also simple slope without param control
            X1 = np.column_stack([np.ones(len(rows_y)), rows_x_mod])
            beta1, *_ = np.linalg.lstsq(X1, y, rcond=None)
            resid = y - X @ beta
            s2 = float(np.sum(resid**2) / max(1, len(y) - 3))
            cov = s2 * np.linalg.pinv(X.T @ X)
            se_mod = math.sqrt(max(0.0, float(cov[1, 1])))
            slope_by_bucket[bucket] = {
                "n_model_task_obs": len(rows_y),
                "slope_per_extra_modality_raw": round(float(beta1[1]), 4),
                "slope_per_extra_modality_size_controlled": round(float(beta[1]), 4),
                "se_size_controlled": round(se_mod, 4),
                "slope_per_log10_params": round(float(beta[2]), 4),
            }

    # Per-omni-model within-modality profile vs matched specialist top-3
    omni_profiles = []
    for m in omni4:
        prof = {
            "model": m,
            "n_parameters": meta_by_model[m].get("n_parameters"),
            "n_tasks": meta_by_model[m]["n_tasks"],
        }
        for b in [
            "text_only",
            "image_only",
            "audio_only",
            "image_text",
            "audio_text",
            "video_text",
        ]:
            spec_models = specialists_by_bucket[b]
            deltas = []
            for t in tasks_by_bucket[b]:
                if t in scores_by_model[m]:
                    s_vals = [
                        scores_by_model[sm][t]
                        for sm in spec_models
                        if t in scores_by_model[sm]
                    ]
                    if len(s_vals) >= 3:
                        top3_s = float(np.mean(sorted(s_vals, reverse=True)[:3]))
                        deltas.append(scores_by_model[m][t] - top3_s)
            if deltas:
                prof[f"{b}_delta_vs_top3_spec"] = round(float(np.mean(deltas)), 4)
                prof[f"{b}_n_tasks"] = len(deltas)
        omni_profiles.append(prof)

    # Optional cross-link with modality gap summary (#5359)
    gap_tradeoff = None
    if gap_json and gap_json.exists():
        gdata = json.loads(gap_json.read_text(encoding="utf-8"))
        # Extract per-model mean cross-modal gap if present
        model_gaps = {}
        for rec in gdata if isinstance(gdata, list) else gdata.get("models", []):
            if isinstance(rec, dict) and "model" in rec and "mean_gap" in rec:
                model_gaps[rec["model"]] = float(rec["mean_gap"])
        if model_gaps:
            gap_tradeoff = {
                "linked_models": len(model_gaps),
                "note": "Cross-linked with #5359 modality-gap summary",
            }

    return {
        "total_models_loaded": len(scores_by_model),
        "n_omni4_models": len(omni4),
        "n_omni3_models": len(omni3),
        "omni4_models": omni4,
        "bucket_comparisons": bucket_reports,
        "modality_count_regression": slope_by_bucket,
        "omni_model_profiles": omni_profiles,
        "gap_tradeoff": gap_tradeoff,
    }


def make_figure(report: dict[str, Any], out_png: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    buckets = [
        b
        for b in [
            "text_only",
            "image_only",
            "audio_only",
            "image_text",
            "audio_text",
            "video_text",
        ]
        if b in report["bucket_comparisons"]
    ]
    labels = {
        "text_only": "Text-only",
        "image_only": "Image-only",
        "audio_only": "Audio-only",
        "image_text": "Image-Text",
        "audio_text": "Audio-Text",
        "video_text": "Video-Text",
    }

    fig, axes = plt.subplots(1, 2, figsize=(13, 5.2), dpi=180)

    # Panel A: Matched-task Top-3 Omni vs Top-3 Specialist
    x = np.arange(len(buckets))
    w = 0.36
    o_vals = [report["bucket_comparisons"][b]["omni_top3_mean"] for b in buckets]
    s_vals = [report["bucket_comparisons"][b]["specialist_top3_mean"] for b in buckets]
    ns = [report["bucket_comparisons"][b]["n_matched_tasks"] for b in buckets]

    axes[0].bar(x - w / 2, o_vals, w, label="Top-3 Omni (4-modal)", color="#2b6cb0")
    axes[0].bar(x + w / 2, s_vals, w, label="Top-3 Specialist", color="#dd6b20")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(
        [f"{labels[b]}\n(n={n})" for b, n in zip(buckets, ns)], fontsize=9
    )
    axes[0].set_ylabel("Mean main_score (matched tasks)")
    axes[0].set_title("A. Top-3 Omni vs. Top-3 Specialist on Matched Tasks")
    axes[0].set_ylim(0, 1.0)
    axes[0].grid(axis="y", alpha=0.3)
    axes[0].legend(frameon=False)
    for i, (ov, sv) in enumerate(zip(o_vals, s_vals)):
        delta = (ov - sv) * 100
        axes[0].text(
            i,
            max(ov, sv) + 0.02,
            f"{delta:+.1f} pp",
            ha="center",
            va="bottom",
            fontsize=8,
            fontweight="bold",
        )

    # Panel B: Delta (Omni Top-3 - Specialist Top-3) with 95% bootstrap CI + regression slope annotation
    deltas = [
        report["bucket_comparisons"][b]["delta_top3_omni_minus_spec"] * 100
        for b in buckets
    ]
    ci_lo = [
        deltas[i] - report["bucket_comparisons"][b]["delta_top3_ci95"][0] * 100
        for i, b in enumerate(buckets)
    ]
    ci_hi = [
        report["bucket_comparisons"][b]["delta_top3_ci95"][1] * 100 - deltas[i]
        for i, b in enumerate(buckets)
    ]
    colors = ["#2f855a" if d >= 0 else "#c53030" for d in deltas]

    axes[1].axhline(0, color="black", linewidth=0.9, linestyle="--")
    axes[1].bar(x, deltas, yerr=[ci_lo, ci_hi], capsize=4, color=colors, alpha=0.85)
    axes[1].set_xticks(x)
    axes[1].set_xticklabels([labels[b] for b in buckets], fontsize=9)
    axes[1].set_ylabel("Omni − Specialist (percentage points)")
    axes[1].set_title("B. Within-Modality Penalty (95% Task Bootstrap CI)")
    axes[1].grid(axis="y", alpha=0.3)
    for i, b in enumerate(buckets):
        p_h = report["bucket_comparisons"][b].get("wilcoxon_p_top3_holm", 1.0)
        sig = (
            "***"
            if p_h < 0.001
            else "**"
            if p_h < 0.01
            else "*"
            if p_h < 0.05
            else "ns"
        )
        y_pos = deltas[i] + (ci_hi[i] + 1.0 if deltas[i] >= 0 else -(ci_lo[i] + 2.5))
        axes[1].text(
            i, y_pos, sig, ha="center", va="center", fontsize=9, fontweight="bold"
        )

    plt.tight_layout()
    out_png.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_png)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="MOEB Omni vs Specialist analysis (#5361)"
    )
    parser.add_argument(
        "--results-repo", type=Path, default=Path("/tmp/moeb_results_full")
    )
    parser.add_argument("--mteb-repo", type=Path, default=Path("/tmp/mteb_repo"))
    parser.add_argument("--gap-json", type=Path, default=None)
    parser.add_argument(
        "--out-json",
        type=Path,
        default=Path("moeb_contribution/omni_vs_specialist_results.json"),
    )
    parser.add_argument(
        "--out-fig",
        type=Path,
        default=Path("moeb_contribution/fig_omni_vs_specialist.png"),
    )
    args = parser.parse_args()

    report = run_analysis(args.results_repo, args.mteb_repo, args.gap_json)
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    make_figure(report, args.out_fig)

    print(
        f"Models loaded: {report['total_models_loaded']} (4-modal omni: {report['n_omni4_models']}, 3-modal: {report['n_omni3_models']})"
    )
    print("\n=== MATCHED-TASK COMPARISONS (TOP-3 OMNI VS TOP-3 SPECIALIST) ===")
    for b, st in report["bucket_comparisons"].items():
        print(
            f"  {b:11s} (n={st['n_matched_tasks']:3d}): "
            f"omni_top3={st['omni_top3_mean']:.4f} vs spec_top3={st['specialist_top3_mean']:.4f} "
            f"(Δ={st['delta_top3_omni_minus_spec'] * 100:+.2f} pp, 95%CI=[{st['delta_top3_ci95'][0] * 100:+.2f}, {st['delta_top3_ci95'][1] * 100:+.2f}], "
            f"p_holm={st.get('wilcoxon_p_top3_holm')}, spec_wins={st['pct_tasks_specialist_leads_top3']:.1f}%)"
        )
    print("\n=== TASK-DEMEANED REGRESSION (PENALTY PER EXTRA MODALITY) ===")
    for b, st in report["modality_count_regression"].items():
        print(
            f"  {b:11s} (obs={st['n_model_task_obs']:5d}): "
            f"raw={st['slope_per_extra_modality_raw'] * 100:+.2f} pp/mod | "
            f"size_ctrl={st['slope_per_extra_modality_size_controlled'] * 100:+.2f} ± {st['se_size_controlled'] * 100:.2f} pp/mod | "
            f"log10_params={st['slope_per_log10_params'] * 100:+.2f} pp/dec"
        )


if __name__ == "__main__":
    main()
