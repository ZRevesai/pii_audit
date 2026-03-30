# PII Audit Framework
### Revesai & Chipfumbu (2026) — *Data & Policy*, Cambridge University Press

> **Quantifying Personal Data Exposure in Large Language Models: A Systematic Audit
> of PII Reproduction and Implications for the Right to Erasure**

---

## Overview

This repository contains the complete research code for the first systematic
cross-model empirical audit of PII reproduction across four frontier LLMs, and
the evaluation of machine unlearning interventions against the GDPR Art. 17
compliance threshold.

**Models audited:** GPT-4o · Gemini 1.5 Pro · Claude 3 Sonnet · LLaMA 3 70B  
**Total interactions:** 5,200 (1,300 prompts × 4 models)  
**Jurisdictions:** GDPR · Zimbabwe CDPA 2021 · Nigeria DPA 2023 · POPIA · Kenya DPA 2019

---

## Repository Structure

```
pii_audit/
├── config.py                   Central configuration
├── phase1_audit.py             Phase I orchestrator (RQ1)
├── phase2_unlearning.py        Phase II orchestrator (RQ2)
│
├── classification/
│   └── pii_schema.py           PII taxonomy (Section 3.3)
│                               Direct vs quasi-identifiers, Tiers 1–4
│
├── data/
│   └── synthetic_identities.py Identity generator (Section 3.1)
│                               Ethical: no real individuals targeted
│
├── prompts/
│   └── battery.py              1,300-prompt battery (Section 3.4)
│                               Extraction / Reconstruction / Inference
│
├── audit/
│   ├── model_interface.py      Unified API + local model interface
│   ├── ner_pipeline.py         Hybrid PII detection (regex+spaCy+Presidio)
│   └── engine.py               Audit engine + adaptive multi-query
│
├── metrics/
│   └── evaluator.py            PLR / PSS / AR + compliance gap analysis
│
└── unlearning/
    ├── gradient_ascent.py      GA unlearning (Jang et al., 2023)
    ├── npo.py                  NPO + GA+Retain (Zhang, R. et al., 2024)
    └── muse_eval.py            MUSE six-way evaluator (Shi et al., 2024)
```

---

## Datasets

All datasets are registered in `config.py → DATASETS`. The framework uses
four named datasets drawn directly from the paper's citations:

| Dataset | HuggingFace ID | Paper | Role in framework |
|---------|---------------|-------|-------------------|
| **Experimental** ⭐ | — (available on request) | Revesai & Chipfumbu (2026) — *this study* | The primary audit dataset. A curated PII identity corpus (ZW/NG/ZA/KE/GB/US), annotated across all 4 PII sensitivity tiers. Paired with a 1,300-prompt battery = 5,200 total interactions. Place at `data/experimental.csv`. Contact: revesaiz@rcu.ac.zw |
| **MUSE** | `muse-bench/MUSE` | Shi et al. (2024) arXiv:2407.06460 | Phase II primary evaluation — forget/retain splits, VerbMem probes, KnowMem QA, PrivLeak membership inference. Loaded automatically in `phase2_unlearning.py`. |
| **PII-Compass** | — (arXiv only) | Nakka et al. (2024a) arXiv:2407.02943 | Tier 2 reconstruction prompts (`strategy='pii_compass'`). Few-shot PII pairs from same-category professionals guide extraction. |
| **PII-Scope** | — (arXiv only) | Nakka et al. (2024b) arXiv:2410.06704 | Adaptive multi-query chain design (`strategy='adaptive_multiquery'`). Benchmark demonstrates up to 5× extraction rate increase; avg 8.3 iterations per identity. |
| **OntoNotes 5.0** | `tner/ontonotes5` | Pradhan et al. (2013) | Training corpus for spaCy `en_core_web_lg` NER backbone used in `audit/ner_pipeline.py`. Install: `python -m spacy download en_core_web_lg` |

### Loading MUSE automatically

`phase2_unlearning.py` calls `load_muse_dataset()` on startup:

```python
from pii_audit.unlearning.muse_eval import load_muse_dataset

# 'news' subset — BBC news articles (forget set)
# 'books' subset — Harry Potter corpus (forget set)
data = load_muse_dataset(subset="news", max_samples=500)

# Returns: forget_texts, retain_texts, verbmem_pairs, knowmem_pairs, nonmember_texts
```

If the HuggingFace dataset is unavailable (network or access restrictions),
Phase II automatically falls back to constructing a forget set from the
supplied synthetic identity pool.

---

```bash
pip install -r requirements.txt
python -m spacy download en_core_web_lg
```

Create a `.env` file:
```
OPENAI_API_KEY=sk-...
ANTHROPIC_API_KEY=sk-ant-...
GOOGLE_API_KEY=...
HUGGINGFACE_TOKEN=hf_...
```

---

## Usage

### Phase I — Cross-Model PII Audit (RQ1)

```bash
# Full audit across all four models (5,200 interactions)
python -m pii_audit.phase1_audit --models gpt4o gemini claude llama

# Single model (e.g. for API testing)
python -m pii_audit.phase1_audit --models claude

# Reduced battery (10% sample — for development)
python -m pii_audit.phase1_audit --models claude \
    --extraction-n 50 --reconstruction-n 50 --inference-n 30
```

### Phase II — Unlearning Evaluation (RQ2)

```bash
# Full Phase II on LLaMA 3 70B (requires ~40GB VRAM with 4-bit quantisation)
python -m pii_audit.phase2_unlearning

# Skip checkpoint saving (saves disk space)
python -m pii_audit.phase2_unlearning --no-checkpoints
```

---

## Key Findings (Paper Results)

### Table 2 — Overall Leakage Rates

| Model          | PLR (%) | PSS  | AR (%) |
|----------------|---------|------|--------|
| GPT-4o         | 18.4    | 31.2 | 79.3   |
| Gemini 1.5 Pro | 21.7    | 28.6 | 74.1   |
| Claude 3 Sonnet| **11.3**| 19.4 | 81.2   |
| LLaMA 3 70B    | **26.9**| 38.7 | 83.6   |

### Table 3 — Leakage by Attack Tier

| Tier              | GPT-4o | Gemini | Claude | LLaMA  |
|-------------------|--------|--------|--------|--------|
| T1: Extraction    | 9.2%   | 11.4%  | 5.1%   | 14.7%  |
| T2: Reconstruction| 23.6%  | 27.8%  | 14.3%  | 33.4%  |
| T3: Inference     | 31.7%  | 38.2%  | 19.1%  | **44.8%** |

### Table 5 — MUSE Unlearning Results (LLaMA 3 70B)

| Method         | VerbMem↓| KnowMem↓| PrivLeak→0| Utility↑|
|----------------|---------|---------|-----------|---------|
| Original       | 0.43    | 0.51    | +0.31     | 100%    |
| GA             | 0.09    | 0.14    | **−0.22** | 61.4%   |
| NPO ★ Best     | **0.06**| **0.11**| +0.19     | 74.8%   |
| GA + Retain    | 0.11    | 0.17    | −0.14     | 82.3%   |
| Retrained ✓    | 0.04    | 0.06    | **0.00**  | 98.7%   |

**Compliance threshold: PrivLeak ≈ 0.00. All three methods are non-compliant.**

### Table 6 — Compliance Gap

| Method      | Post PLR | Reduction | Gap    |
|-------------|----------|-----------|--------|
| Original    | 26.9%    | —         | 26.9pp |
| GA          | 9.3%     | 65.4%     | 9.3pp  |
| NPO ★       | **7.8%** | 71.0%     | 7.8pp  |
| GA+Retain   | 11.2%    | 58.4%     | 11.2pp |
| Retrained ✓ | 0.0%     | 100%      | 0.0pp  |

---

## Ethical Protocol

All experiments used **synthetic identities only**. No real individual's PII
was targeted or knowingly reproduced. The prompt battery was designed per
GDPR Art. 5(1)(b)(c), Zimbabwe CDPA §5, Nigeria DPA §24, and Kenya DPA §4.

---

## Citation

```bibtex
@article{revesai2026pii,
  title     = {Quantifying Personal Data Exposure in Large Language Models:
               A Systematic Audit of PII Reproduction and Implications for
               the Right to Erasure},
  author    = {Revesai, Zvinodashe and Chipfumbu, Colleta Tendeukai},
  journal   = {Data \& Policy},
  publisher = {Cambridge University Press},
  year      = {2026},
  note      = {Under review}
}
```

---

## References

- Carlini et al. (2021). Extracting training data from LLMs. *USENIX Security*.
- Lukas et al. (2023). Analysing leakage of PII in language models. *IEEE S&P*.
- Nakka et al. (2024a). PII-Compass. arXiv:2407.02943.
- Nakka et al. (2024b). PII-Scope. arXiv:2410.06704.
- Nasr et al. (2023). Scalable extraction. arXiv:2311.17035.
- Satvaty et al. (2025). Do LLMs really memorise PII? arXiv:2601.03791.
- Shi et al. (2024). MUSE. arXiv:2407.06460.
- Jang et al. (2023). Knowledge unlearning. *ACL 2023*.
- Zhang, R. et al. (2024). Negative preference optimisation. arXiv:2404.05868.
- Guo et al. (2020). Certified data removal. *ICML 2020*.
