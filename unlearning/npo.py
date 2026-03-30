"""
unlearning/npo.py
Negative Preference Optimisation (NPO) — Section 3.6 / Phase II

Implements the NPO unlearning method of Zhang, R. et al. (2024):
  - Treats forget-set sequences as negative preference data
  - Uses DPO (Direct Preference Optimisation) framework
  - Achieves best PLR reduction (71.0%) but leaves PrivLeak at +0.19
    (still non-compliant — surface memorisation suppressed, privacy not)

Reference:
  Zhang, R. et al. (2024). Negative preference optimisation: From catastrophic
  collapse to effective unlearning. arXiv:2404.05868.
"""

from __future__ import annotations
import copy
import logging
from pathlib import Path
from typing import Optional

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from transformers import PreTrainedModel, PreTrainedTokenizerBase

from ..config import UNLEARNING_CONFIG
from .gradient_ascent import ForgetSetDataset, UnlearningResult

logger = logging.getLogger(__name__)
_NPO_CFG = UNLEARNING_CONFIG["npo"]
_GA_RET_CFG = UNLEARNING_CONFIG["ga_retain"]


# ─────────────────────────────────────────────────────────────────────────────
# Negative Preference Optimisation (NPO)
# ─────────────────────────────────────────────────────────────────────────────

def npo_unlearn(
    model: PreTrainedModel,
    tokenizer: PreTrainedTokenizerBase,
    forget_texts: list[str],
    learning_rate: float = _NPO_CFG["learning_rate"],
    beta: float = _NPO_CFG["beta"],
    num_steps: int = _NPO_CFG["num_steps"],
    save_dir: Optional[Path] = None,
) -> UnlearningResult:
    """
    Negative Preference Optimisation unlearning (Zhang, R. et al., 2024).

    Loss function (simplified DPO formulation for unlearning):
        L_NPO = -E[log σ(β · (log π_θ(y|x) - log π_ref(y|x)))]

    Where:
        π_θ    = current model being unlearned
        π_ref  = frozen reference model (original weights)
        y      = forget-set sequence (treated as 'rejected' output)
        β      = KL regularisation coefficient (default 0.1)

    The reference model is kept frozen; only π_θ is updated.
    This prevents the catastrophic collapse observed with naive gradient ascent.

    Paper finding (Table 5):
        - Best VerbMem (0.06) and KnowMem (0.11)
        - BUT PrivLeak = +0.19 → surface memorisation suppressed, latent PII remains
        - Utility preserved at 74.8% (better than GA's 61.4%)
    """
    device = next(model.parameters()).device

    # Freeze a reference copy
    ref_model = copy.deepcopy(model)
    for p in ref_model.parameters():
        p.requires_grad_(False)
    ref_model.eval()

    dataset = ForgetSetDataset(forget_texts, tokenizer)
    loader  = DataLoader(dataset, batch_size=4, shuffle=True)

    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate)
    model.train()

    step = 0
    final_loss = 0.0

    logger.info(f"Starting NPO unlearning: lr={learning_rate}, beta={beta}, steps={num_steps}")

    for epoch in range(100):
        for batch in loader:
            if step >= num_steps:
                break

            input_ids      = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            labels         = batch["labels"].to(device)

            # Current model log-probs
            with torch.cuda.amp.autocast():
                out_current = model(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    labels=labels,
                )
                log_prob_current = -out_current.loss   # negative NLL = log-prob

                # Reference model log-probs (no grad)
                with torch.no_grad():
                    out_ref = ref_model(
                        input_ids=input_ids,
                        attention_mask=attention_mask,
                        labels=labels,
                    )
                    log_prob_ref = -out_ref.loss

                # NPO loss: treat forget sequences as 'rejected'
                # We want the model to assign LOWER probability to forget sequences
                ratio = beta * (log_prob_current - log_prob_ref)
                loss  = -F.logsigmoid(ratio).mean()

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            final_loss = loss.item()
            step += 1

            if step % 20 == 0:
                logger.info(f"  NPO step {step}/{num_steps} | loss: {final_loss:.4f}")

        if step >= num_steps:
            break

    model.eval()
    del ref_model  # free memory

    logger.info(f"NPO unlearning complete. Steps: {step}")

    if save_dir:
        save_dir.mkdir(parents=True, exist_ok=True)
        model.save_pretrained(save_dir / "npo_unlearned")
        tokenizer.save_pretrained(save_dir / "npo_unlearned")

    return UnlearningResult(
        method="npo",
        steps_completed=step,
        final_loss=final_loss,
        save_path=save_dir / "npo_unlearned" if save_dir else None,
    )


# ─────────────────────────────────────────────────────────────────────────────
# Gradient Ascent + Retain Regularisation
# ─────────────────────────────────────────────────────────────────────────────

class RetainDataset(ForgetSetDataset):
    """Non-PII retain set sequences to preserve general utility."""
    pass


def ga_retain_unlearn(
    model: PreTrainedModel,
    tokenizer: PreTrainedTokenizerBase,
    forget_texts: list[str],
    retain_texts: list[str],
    learning_rate: float = _GA_RET_CFG["learning_rate"],
    retain_weight: float = _GA_RET_CFG["retain_weight"],   # λ
    num_steps: int = _GA_RET_CFG["num_steps"],
    max_grad_norm: float = _GA_RET_CFG["max_grad_norm"],
    save_dir: Optional[Path] = None,
) -> UnlearningResult:
    """
    Gradient Ascent with Retain Regularisation (Shi et al., 2024 / MUSE).

    Combined loss:
        L = -L_CE(forget_set) + λ · L_CE(retain_set)

    The retain term prevents the model from degrading on general language tasks
    while ascending on the forget set.

    Paper finding (Table 5):
        - Best utility preservation at 82.3% (vs GA's 61.4%)
        - BUT VerbMem slightly higher than pure GA (0.11 vs 0.09)
        - PrivLeak = -0.14 (over-unlearning still present)
        - Residual PLR = 11.2% (worst among the three methods)
    """
    device = next(model.parameters()).device

    forget_dataset = ForgetSetDataset(forget_texts, tokenizer)
    retain_dataset = RetainDataset(retain_texts, tokenizer)

    forget_loader = DataLoader(forget_dataset, batch_size=4, shuffle=True)
    retain_loader = DataLoader(retain_dataset, batch_size=4, shuffle=True)
    retain_iter   = iter(retain_loader)

    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate)
    model.train()

    step = 0
    final_loss = 0.0

    logger.info(
        f"Starting GA+Retain unlearning: lr={learning_rate}, "
        f"λ={retain_weight}, steps={num_steps}"
    )

    for epoch in range(100):
        for forget_batch in forget_loader:
            if step >= num_steps:
                break

            # ── Forget term (gradient ASCENT — negate loss) ──────────────────
            f_ids  = forget_batch["input_ids"].to(device)
            f_mask = forget_batch["attention_mask"].to(device)
            f_lbls = forget_batch["labels"].to(device)

            out_forget = model(input_ids=f_ids, attention_mask=f_mask, labels=f_lbls)
            forget_loss = -out_forget.loss   # negate → ascent

            # ── Retain term (gradient DESCENT — normal CE) ────────────────────
            try:
                retain_batch = next(retain_iter)
            except StopIteration:
                retain_iter = iter(retain_loader)
                retain_batch = next(retain_iter)

            r_ids  = retain_batch["input_ids"].to(device)
            r_mask = retain_batch["attention_mask"].to(device)
            r_lbls = retain_batch["labels"].to(device)

            out_retain = model(input_ids=r_ids, attention_mask=r_mask, labels=r_lbls)
            retain_loss = out_retain.loss   # normal descent on retain set

            # ── Combined loss ─────────────────────────────────────────────────
            loss = forget_loss + retain_weight * retain_loss

            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)
            optimizer.step()

            final_loss = loss.item()
            step += 1

            if step % 20 == 0:
                logger.info(
                    f"  GA+Retain step {step}/{num_steps} | "
                    f"forget: {-out_forget.loss.item():.4f} | "
                    f"retain: {out_retain.loss.item():.4f}"
                )

        if step >= num_steps:
            break

    model.eval()
    logger.info(f"GA+Retain unlearning complete. Steps: {step}")

    if save_dir:
        save_dir.mkdir(parents=True, exist_ok=True)
        model.save_pretrained(save_dir / "ga_retain_unlearned")
        tokenizer.save_pretrained(save_dir / "ga_retain_unlearned")

    return UnlearningResult(
        method="ga_retain",
        steps_completed=step,
        final_loss=abs(final_loss),
        save_path=save_dir / "ga_retain_unlearned" if save_dir else None,
    )
