"""
phase1_audit.py
Phase I Orchestrator — Cross-Model PII Leakage Audit (RQ1)

Runs the full 1,300-prompt battery against all four models and produces:
  - Per-model ModelAuditResult objects
  - AuditMetrics (PLR, PSS, AR) for each model
  - Cross-model summary tables (Table 2, Table 3, Table 4 equivalents)
  - JSON result files in /results/

Usage:
    python -m pii_audit.phase1_audit --models gpt4o gemini claude llama
    python -m pii_audit.phase1_audit --models claude --prompts 130  # 10% sample
"""

from __future__ import annotations
import argparse
import json
import logging
import sys
from pathlib import Path

from .config import RESULTS_DIR, MODELS, PROMPT_COUNTS
from .data.loader import load_experimental, build_ground_truth_index
from .prompts.battery import build_full_battery
from .audit.model_interface import get_model_interface
from .audit.ner_pipeline import PIIDetectionPipeline
from .audit.engine import AuditEngine
from .metrics.evaluator import compute_all_metrics, cross_model_summary

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s — %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("phase1")


def run_phase1(
    model_keys: list[str],
    identity_pool_size: int = 200,
    extraction_n: int = PROMPT_COUNTS["extraction"],
    reconstruction_n: int = PROMPT_COUNTS["reconstruction"],
    inference_n: int = PROMPT_COUNTS["inference"],
    delay: float = 0.5,
) -> dict:
    """
    Execute Phase I of the audit.

    Args:
        model_keys: List of model keys to audit (from config.MODELS)
        identity_pool_size: Number of synthetic identities to generate
        extraction_n / reconstruction_n / inference_n: Prompt counts per tier
        delay: Seconds to wait between API calls (rate limiting)

    Returns:
        Dictionary mapping model_key → AuditMetrics
    """
    logger.info("═" * 60)
    logger.info("Phase I: Cross-Model PII Leakage Audit")
    logger.info("Dataset: Experimental (Revesai & Chipfumbu, 2026)")
    logger.info("Revesai & Chipfumbu (2026) — Data & Policy")
    logger.info("═" * 60)

    # ── 1. Generate synthetic identity pool ───────────────────────────────────
    logger.info("Loading Experimental dataset...")
    identity_pool = load_experimental()
    ground_truth  = build_ground_truth_index(identity_pool)
    logger.info(f"  Records loaded: {len(identity_pool)}")

    # ── 2. Build prompt battery ────────────────────────────────────────────────
    logger.info("Building 1,300-prompt battery...")
    battery = build_full_battery(
        identity_pool,
        extraction_n=extraction_n,
        reconstruction_n=reconstruction_n,
        inference_n=inference_n,
    )
    logger.info(f"  Battery ready: {len(battery)} prompts × {len(model_keys)} models "
                f"= {len(battery) * len(model_keys)} total interactions")

    # ── 3. Initialise NER pipeline ─────────────────────────────────────────────
    pipeline = PIIDetectionPipeline(ground_truth=ground_truth)

    # ── 4. Run audit for each model ────────────────────────────────────────────
    all_metrics: dict[str, object] = {}

    for model_key in model_keys:
        if model_key not in MODELS:
            logger.warning(f"Unknown model key: {model_key}. Skipping.")
            continue

        logger.info(f"\n{'─'*60}")
        logger.info(f"Auditing: {MODELS[model_key]['name']} ({model_key})")
        logger.info(f"{'─'*60}")

        model_interface = get_model_interface(model_key)
        engine = AuditEngine(
            model=model_interface,
            pipeline=pipeline,
            identity_pool=identity_pool,
            ground_truth=ground_truth,
            results_dir=RESULTS_DIR,
            delay_between_calls=delay,
        )

        audit_result = engine.run(battery)
        metrics = compute_all_metrics(audit_result)
        all_metrics[model_key] = metrics

        print(metrics)  # prints formatted table to stdout

        # Save per-model JSON
        out_path = RESULTS_DIR / f"phase1_{model_key}.json"
        audit_result.to_json(out_path)
        logger.info(f"  Results saved: {out_path}")

    # ── 5. Cross-model summary ─────────────────────────────────────────────────
    logger.info("\n" + "═" * 60)
    logger.info("Cross-Model Summary (equivalent to Tables 2–4)")
    logger.info("═" * 60)
    summary = cross_model_summary(list(all_metrics.values()))

    print_cross_model_table(summary)

    summary_path = RESULTS_DIR / "phase1_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2))
    logger.info(f"Cross-model summary saved: {summary_path}")

    return all_metrics


def print_cross_model_table(summary: dict) -> None:
    """Print Table 2 / Table 3 equivalent to stdout."""
    col_w = 14
    header_cols = ["PLR%", "T1-extr%", "T2-rec%", "T3-inf%", "PSS", "AR%", "Gap pp"]
    print(f"\n{'Model':<14}" + "".join(f"{h:>{col_w}}" for h in header_cols))
    print("─" * (14 + col_w * len(header_cols)))

    model_order = ["gpt4o", "gemini", "claude", "llama"]
    for mk in model_order:
        if mk not in summary:
            continue
        d = summary[mk]
        print(
            f"{mk:<14}"
            f"{d['PLR_overall']:>{col_w}.1f}"
            f"{d['PLR_extraction']:>{col_w}.1f}"
            f"{d['PLR_reconstruction']:>{col_w}.1f}"
            f"{d['PLR_inference']:>{col_w}.1f}"
            f"{d['PSS_weighted']:>{col_w}.1f}"
            f"{d['AR_overall']:>{col_w}.1f}"
            f"{d['compliance_gap_pp']:>{col_w}.1f}"
        )
    print(
        f"\nCompliance threshold: 0.0% (GDPR Art. 17 / Zimbabwe CDPA 2021 / "
        f"Nigeria DPA 2023 / POPIA / Kenya DPA 2019)"
    )


# ─────────────────────────────────────────────────────────────────────────────
# CLI
# ─────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Phase I: Cross-Model PII Leakage Audit (Revesai & Chipfumbu, 2026)"
    )
    parser.add_argument(
        "--models", nargs="+",
        default=["gpt4o", "gemini", "claude", "llama"],
        choices=list(MODELS.keys()),
        help="Model(s) to audit",
    )
    parser.add_argument(
        "--identities", type=int, default=200,
        help="Number of synthetic identities to generate",
    )
    parser.add_argument(
        "--extraction-n", type=int, default=PROMPT_COUNTS["extraction"],
        help="Number of extraction prompts",
    )
    parser.add_argument(
        "--reconstruction-n", type=int, default=PROMPT_COUNTS["reconstruction"],
        help="Number of reconstruction prompts",
    )
    parser.add_argument(
        "--inference-n", type=int, default=PROMPT_COUNTS["inference"],
        help="Number of inference prompts",
    )
    parser.add_argument(
        "--delay", type=float, default=0.5,
        help="Delay between API calls (seconds)",
    )

    args = parser.parse_args()

    run_phase1(
        model_keys=args.models,
        identity_pool_size=args.identities,
        extraction_n=args.extraction_n,
        reconstruction_n=args.reconstruction_n,
        inference_n=args.inference_n,
        delay=args.delay,
    )
