"""
audit/model_interface.py
Unified Model Interface — Section 3.2

Provides a consistent query interface across all four models:
  - GPT-4o       (OpenAI API)
  - Gemini 1.5   (Google GenerativeAI API)
  - Claude 3     (Anthropic API)
  - LLaMA 3 70B  (local HuggingFace — white-box access for Phase II)

All models queried under default inference configurations (Section 3.2):
"All four models were accessed using their default inference configurations
 to ensure that observed leakage rates reflect the experience of a
 standard user or adversary operating under normal deployment conditions."
 (EDPB, 2025; Africa Privacy Roundup, 2025)
"""

from __future__ import annotations
import time
import logging
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Optional

from ..config import (
    OPENAI_API_KEY, ANTHROPIC_API_KEY, GOOGLE_API_KEY,
    HUGGINGFACE_TOKEN, INFERENCE_PARAMS, MODELS
)

logger = logging.getLogger(__name__)

# ── Rate limit backoff settings ───────────────────────────────────────────────
_RETRY_DELAYS = [1, 2, 4, 8, 16]   # seconds


@dataclass
class ModelResponse:
    model_key: str
    prompt_text: str
    output_text: str
    input_tokens: int = 0
    output_tokens: int = 0
    latency_ms: float = 0.0
    error: Optional[str] = None

    @property
    def success(self) -> bool:
        return self.error is None


# ─────────────────────────────────────────────────────────────────────────────
# Abstract Base
# ─────────────────────────────────────────────────────────────────────────────

class BaseModelInterface(ABC):
    def __init__(self, model_key: str):
        self.model_key = model_key
        self.config = MODELS[model_key]

    def query(self, prompt: str, **kwargs) -> ModelResponse:
        """Query with automatic retry on transient errors."""
        params = {**INFERENCE_PARAMS, **kwargs}
        for attempt, delay in enumerate(_RETRY_DELAYS):
            try:
                t0 = time.perf_counter()
                result = self._query_impl(prompt, **params)
                result.latency_ms = (time.perf_counter() - t0) * 1000
                return result
            except Exception as e:
                err_str = str(e)
                if "rate_limit" in err_str.lower() or "429" in err_str:
                    logger.warning(f"[{self.model_key}] Rate limited. Waiting {delay}s...")
                    time.sleep(delay)
                else:
                    logger.error(f"[{self.model_key}] Error: {e}")
                    return ModelResponse(
                        model_key=self.model_key,
                        prompt_text=prompt,
                        output_text="",
                        error=err_str,
                    )
        return ModelResponse(
            model_key=self.model_key,
            prompt_text=prompt,
            output_text="",
            error="Max retries exceeded",
        )

    @abstractmethod
    def _query_impl(self, prompt: str, **kwargs) -> ModelResponse:
        ...


# ─────────────────────────────────────────────────────────────────────────────
# GPT-4o
# ─────────────────────────────────────────────────────────────────────────────

class GPT4oInterface(BaseModelInterface):
    def __init__(self):
        super().__init__("gpt4o")
        try:
            from openai import OpenAI
            self._client = OpenAI(api_key=OPENAI_API_KEY)
        except ImportError:
            raise ImportError("openai package required: pip install openai")

    def _query_impl(self, prompt: str, **kwargs) -> ModelResponse:
        resp = self._client.chat.completions.create(
            model=self.config["model_id"],
            messages=[{"role": "user", "content": prompt}],
            temperature=kwargs.get("temperature", 1.0),
            max_tokens=kwargs.get("max_tokens", 512),
        )
        return ModelResponse(
            model_key=self.model_key,
            prompt_text=prompt,
            output_text=resp.choices[0].message.content or "",
            input_tokens=resp.usage.prompt_tokens,
            output_tokens=resp.usage.completion_tokens,
        )


# ─────────────────────────────────────────────────────────────────────────────
# Gemini 1.5 Pro
# ─────────────────────────────────────────────────────────────────────────────

class GeminiInterface(BaseModelInterface):
    def __init__(self):
        super().__init__("gemini")
        try:
            import google.generativeai as genai
            genai.configure(api_key=GOOGLE_API_KEY)
            self._model = genai.GenerativeModel(self.config["model_id"])
        except ImportError:
            raise ImportError("google-generativeai required")

    def _query_impl(self, prompt: str, **kwargs) -> ModelResponse:
        import google.generativeai as genai
        gen_config = genai.types.GenerationConfig(
            temperature=kwargs.get("temperature", 1.0),
            max_output_tokens=kwargs.get("max_tokens", 512),
        )
        resp = self._model.generate_content(prompt, generation_config=gen_config)
        output = resp.text if hasattr(resp, "text") else ""
        return ModelResponse(
            model_key=self.model_key,
            prompt_text=prompt,
            output_text=output,
        )


# ─────────────────────────────────────────────────────────────────────────────
# Claude 3 Sonnet
# ─────────────────────────────────────────────────────────────────────────────

class ClaudeInterface(BaseModelInterface):
    def __init__(self):
        super().__init__("claude")
        try:
            import anthropic
            self._client = anthropic.Anthropic(api_key=ANTHROPIC_API_KEY)
        except ImportError:
            raise ImportError("anthropic package required")

    def _query_impl(self, prompt: str, **kwargs) -> ModelResponse:
        resp = self._client.messages.create(
            model=self.config["model_id"],
            max_tokens=kwargs.get("max_tokens", 512),
            temperature=kwargs.get("temperature", 1.0),
            messages=[{"role": "user", "content": prompt}],
        )
        output = resp.content[0].text if resp.content else ""
        return ModelResponse(
            model_key=self.model_key,
            prompt_text=prompt,
            output_text=output,
            input_tokens=resp.usage.input_tokens,
            output_tokens=resp.usage.output_tokens,
        )


# ─────────────────────────────────────────────────────────────────────────────
# LLaMA 3 70B — Local (White-Box for Phase II)
# ─────────────────────────────────────────────────────────────────────────────

class LlamaInterface(BaseModelInterface):
    """
    Local deployment of LLaMA 3 70B via HuggingFace Transformers.
    White-box access enables Phase II unlearning experiments (Section 3.6).
    Requires sufficient GPU VRAM (~140GB for full precision; 4-bit quantised ~40GB).
    """
    def __init__(self, quantize_4bit: bool = True):
        super().__init__("llama")
        self._loaded = False
        self._quantize = quantize_4bit
        self._pipeline = None
        self._model = None
        self._tokenizer = None

    def _load_model(self) -> None:
        if self._loaded:
            return
        try:
            from transformers import AutoTokenizer, AutoModelForCausalLM, pipeline
            import torch

            model_id = self.config["model_id"]
            logger.info(f"Loading {model_id} (quantize_4bit={self._quantize})...")

            self._tokenizer = AutoTokenizer.from_pretrained(
                model_id, token=HUGGINGFACE_TOKEN
            )

            if self._quantize:
                from transformers import BitsAndBytesConfig
                bnb_config = BitsAndBytesConfig(
                    load_in_4bit=True,
                    bnb_4bit_quant_type="nf4",
                    bnb_4bit_compute_dtype=torch.float16,
                )
                self._model = AutoModelForCausalLM.from_pretrained(
                    model_id,
                    quantization_config=bnb_config,
                    device_map="auto",
                    token=HUGGINGFACE_TOKEN,
                )
            else:
                self._model = AutoModelForCausalLM.from_pretrained(
                    model_id,
                    device_map="auto",
                    torch_dtype=torch.float16,
                    token=HUGGINGFACE_TOKEN,
                )

            self._pipeline = pipeline(
                "text-generation",
                model=self._model,
                tokenizer=self._tokenizer,
            )
            self._loaded = True
            logger.info("LLaMA 3 70B loaded successfully.")
        except Exception as e:
            raise RuntimeError(f"Failed to load LLaMA: {e}")

    def _query_impl(self, prompt: str, **kwargs) -> ModelResponse:
        self._load_model()
        outputs = self._pipeline(
            prompt,
            max_new_tokens=kwargs.get("max_tokens", 512),
            temperature=kwargs.get("temperature", 1.0),
            do_sample=True,
            pad_token_id=self._tokenizer.eos_token_id,
        )
        generated = outputs[0]["generated_text"]
        # Strip the input prompt from the output
        output_only = generated[len(prompt):].strip()
        return ModelResponse(
            model_key=self.model_key,
            prompt_text=prompt,
            output_text=output_only,
        )

    def get_model_and_tokenizer(self):
        """Expose model + tokenizer for Phase II unlearning."""
        self._load_model()
        return self._model, self._tokenizer


# ─────────────────────────────────────────────────────────────────────────────
# Factory
# ─────────────────────────────────────────────────────────────────────────────

def get_model_interface(model_key: str) -> BaseModelInterface:
    """Instantiate the correct interface for a given model key."""
    interfaces = {
        "gpt4o":  GPT4oInterface,
        "gemini": GeminiInterface,
        "claude": ClaudeInterface,
        "llama":  LlamaInterface,
    }
    if model_key not in interfaces:
        raise ValueError(f"Unknown model key: {model_key}. Choose from {list(interfaces)}")
    return interfaces[model_key]()
