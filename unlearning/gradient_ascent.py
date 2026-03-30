"""
unlearning/gradient_ascent.py
Gradient Ascent (GA) Unlearning — Section 3.6 / Phase II

Implements the knowledge unlearning method of Jang et al. (2023):
  - Applied to LLaMA 3 70B (open-source model with white-box access)
  - Trains the model to *increase* loss on forget-set sequences containing PII
  - Evaluated against MUSE benchmark (Shi et al., 2024)

Reference:
  Jang et al. (2023). Knowledge unlearning for mitigating privacy risks in
  language models. ACL 2023, pp. 14389–14408.
"""

from __future__ import annotations
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import torch
from torch.utils.data import DataLoader, Dataset
from transformers import PreTrainedModel, PreTrainedTokenizerBase

from ..config import UNLEARNING_CONFIG, RESULTS_DIR

logger = logging.getLogger(__name__)
_CFG = UNLEARNING_CONFIG["gradient_ascent"]


# ─────────────────────────────────────────────────────────────────────────────
# Forget Set Dataset
# ─────────────────────────────────────────────────────────────────────────────

class ForgetSetDataset(Dataset):
    """
    The 'forget set': sequences from training data that contain target PII.
    In the paper, these are the synthetic identities' raw profiles that
    were injected into the LLaMA training corpus for the experiment.
    """

    def __init__(
        self,
        texts: list[str],
        tokenizer: PreTrainedTokenizerBase,
        max_length: int = 256,
    ):
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.encodings = tokenizer(
            texts,
            truncation=True,
            padding="max_length",
            max_length=max_length,
            return_tensors="pt",
        )

    def __len__(self) -> int:
        return self.encodings["input_ids"].shape[0]

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        return {
            "input_ids":      self.encodings["input_ids"][idx],
            "attention_mask": self.encodings["attention_mask"][idx],
            "labels":         self.encodings["input_ids"][idx].clone(),
        }


# ─────────────────────────────────────────────────────────────────────────────
# Gradient Ascent Unlearning
# ─────────────────────────────────────────────────────────────────────────────

@dataclass
class UnlearningResult:
    method: str
    steps_completed: int
    final_loss: float
    verbmem_score: float = 0.0   # Populated by MUSE evaluator
    knowmem_score: float = 0.0
    privleak_score: float = 0.0
    utility_score: float = 0.0
    post_unlearning_plr: float = 0.0
    save_path: Optional[Path] = None


def gradient_ascent_unlearn(
    model: PreTrainedModel,
    tokenizer: PreTrainedTokenizerBase,
    forget_texts: list[str],
    learning_rate: float = _CFG["learning_rate"],
    num_steps: int = _CFG["num_steps"],
    max_grad_norm: float = _CFG["max_grad_norm"],
    save_dir: Optional[Path] = None,
) -> UnlearningResult:
    """
    Gradient Ascent unlearning (Jang et al., 2023).

    Loss function:
        L_GA = -L_CE(model, forget_set)

    By ascending the cross-entropy gradient on forget-set sequences,
    the model is pushed toward higher loss (less confidence) on those
    memorised sequences.

    Limitation (confirmed in Table 5): GA frequently produces 'over-unlearning',
    yielding negative PrivLeak values and degrading utility to ~61.4%.
    """
    device = next(model.parameters()).device
    dataset = ForgetSetDataset(forget_texts, tokenizer)
    loader  = DataLoader(dataset, batch_size=4, shuffle=True)

    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate)
    model.train()

    step = 0
    final_loss = 0.0

    logger.info(f"Starting Gradient Ascent unlearning: lr={learning_rate}, steps={num_steps}")

    for epoch in range(100):  # run until num_steps reached
        for batch in loader:
            if step >= num_steps:
                break

            input_ids      = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            labels         = batch["labels"].to(device)

            outputs = model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                labels=labels,
            )

            # ASCENT: negate the loss to push model AWAY from forget set
            loss = -outputs.loss

            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)
            optimizer.step()

            final_loss = loss.item()
            step += 1

            if step % 20 == 0:
                logger.info(f"  GA step {step}/{num_steps} | loss: {-final_loss:.4f}")

        if step >= num_steps:
            break

    model.eval()
    logger.info(f"Gradient Ascent unlearning complete. Steps: {step}")

    # Save unlearned checkpoint
    if save_dir:
        save_dir.mkdir(parents=True, exist_ok=True)
        model.save_pretrained(save_dir / "ga_unlearned")
        tokenizer.save_pretrained(save_dir / "ga_unlearned")
        logger.info(f"Saved GA-unlearned model to {save_dir / 'ga_unlearned'}")

    return UnlearningResult(
        method="gradient_ascent",
        steps_completed=step,
        final_loss=abs(final_loss),
        save_path=save_dir / "ga_unlearned" if save_dir else None,
    )
