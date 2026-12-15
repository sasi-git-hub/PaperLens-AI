"""LLM providers + evidence-bound answer generation.

Providers (chosen via LLM_PROVIDER / Settings, default `auto` = first available of the list):
  anthropic  - needs ANTHROPIC_API_KEY             (strong, vision-capable)
  openai     - needs OPENAI_API_KEY (+OPENAI_BASE_URL for any OpenAI-compatible server)
  ollama     - local Ollama server                 (strong if the model is capable)
  local      - flan-t5 via transformers, runs on CPU (weak: short, sometimes wrong -> verifier matters)
  extractive - always available; returns verbatim evidence sentences, no generation
Nothing is hardcoded: keys are read from the environment at call time.
"""
from __future__ import annotations

import base64
import logging
import re
import shutil
from dataclasses import dataclass, field
from pathlib import Path

import requests

from config import Settings, secret
from .textutils import split_sentences, tokenize

log = logging.getLogger(__name__)
CITE = re.compile(r"\[(\d+(?:\s*,\s*\d+)*)\]")


class GenerationError(Exception):
    pass


# ----------------------------------------------------------------------------- providers
class Provider:
    name = "base"
    strong = True
    vision = False

    def __init__(self, s: Settings):
        self.s = s

    def check(self) -> tuple[bool, str]:
        raise NotImplementedError

    def complete(self, system: str, user: str, max_tokens: int = 800, images: list[Path] | None = None) -> str:
        raise NotImplementedError


class AnthropicProvider(Provider):
    name, vision = "anthropic", True

    def check(self):
        if not secret("ANTHROPIC_API_KEY"):
            return False, "ANTHROPIC_API_KEY is not set"
        try:
            import anthropic  # noqa: F401
        except ImportError:
            return False, "the `anthropic` package is not installed"
        return True, f"model {self.s.anthropic_model}"

    def complete(self, system, user, max_tokens=800, images=None):
        import anthropic
        client = anthropic.Anthropic(api_key=secret("ANTHROPIC_API_KEY"), timeout=90)
        content: list = []
        for p in images or []:
            content.append({"type": "image", "source": {"type": "base64", "media_type": "image/png",
                                                        "data": base64.b64encode(Path(p).read_bytes()).decode()}})
        content.append({"type": "text", "text": user})
        try:
            msg = client.messages.create(model=self.s.anthropic_model, max_tokens=max_tokens, system=system,
                                         messages=[{"role": "user", "content": content}])
        except Exception as e:
            raise GenerationError(f"Anthropic API error: {e}") from e
        return "".join(b.text for b in msg.content if getattr(b, "type", "") == "text").strip()


class OpenAIProvider(Provider):
    name = "openai"

    @property
    def vision(self):  # type: ignore[override]
        return any(t in self.s.openai_model for t in ("gpt-4o", "gpt-4.1", "gpt-5", "vision"))

    def check(self):
        if not secret("OPENAI_API_KEY"):
            return False, "OPENAI_API_KEY is not set"
        return True, f"model {self.s.openai_model} @ {self.s.openai_base_url}"

    def complete(self, system, user, max_tokens=800, images=None):
        content: list | str = user
        if images:
            content = [{"type": "text", "text": user}] + [
                {"type": "image_url", "image_url": {"url": "data:image/png;base64," + base64.b64encode(Path(p).read_bytes()).decode()}}
                for p in images]
        try:
            r = requests.post(self.s.openai_base_url.rstrip("/") + "/chat/completions", timeout=90,
                              headers={"Authorization": f"Bearer {secret('OPENAI_API_KEY')}"},
                              json={"model": self.s.openai_model, "max_tokens": max_tokens, "temperature": 0,
                                    "messages": [{"role": "system", "content": system}, {"role": "user", "content": content}]})
            r.raise_for_status()
            return r.json()["choices"][0]["message"]["content"].strip()
        except Exception as e:
            raise GenerationError(f"OpenAI-compatible API error: {e}") from e


class OllamaProvider(Provider):
    name = "ollama"

    def check(self):
        try:
            r = requests.get(self.s.ollama_url.rstrip("/") + "/api/tags", timeout=2)
            r.raise_for_status()
            models = [m["name"] for m in r.json().get("models", [])]
        except Exception:
            return False, f"no Ollama server reachable at {self.s.ollama_url}"
        if not any(m.split(":")[0] == self.s.ollama_model.split(":")[0] for m in models):
            return False, f"Ollama is running but model '{self.s.ollama_model}' is not pulled (have: {', '.join(models) or 'none'})"
        return True, f"model {self.s.ollama_model}"

    def complete(self, system, user, max_tokens=800, images=None):
        try:
            r = requests.post(self.s.ollama_url.rstrip("/") + "/api/chat", timeout=300, json={
                "model": self.s.ollama_model, "stream": False, "options": {"temperature": 0, "num_predict": max_tokens},
                "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}]})
            r.raise_for_status()
            return r.json()["message"]["content"].strip()
        except Exception as e:
            raise GenerationError(f"Ollama error: {e}") from e


class LocalT5Provider(Provider):
    """Runs google/flan-t5-* on CPU through transformers. Small & fast, but weak -> its output is *meant* to be verified."""
    name, strong = "local", False
    _models: dict = {}

    def cached(self) -> bool:
        try:
            from huggingface_hub import try_to_load_from_cache
            return isinstance(try_to_load_from_cache(self.s.local_llm_model, "config.json"), str)
        except Exception:
            return False

    def check(self):
        """Cheap: never loads the model. Auto-selection only uses it when already downloaded."""
        try:
            import torch, transformers  # noqa: F401
        except ImportError:
            return False, "torch/transformers not installed"
        if self.s.llm_provider == "local" or self.cached() or self.s.local_llm_model in self._models:
            return True, f"model {self.s.local_llm_model} (CPU)"
        return False, (f"{self.s.local_llm_model} is not downloaded yet; choose provider 'local' in Settings "
                       "to download it on first use (~1 GB)")

    def _load(self):
        name = self.s.local_llm_model
        if name not in self._models:
            from transformers import AutoModelForSeq2SeqLM, AutoTokenizer
            self._models[name] = (AutoTokenizer.from_pretrained(name), AutoModelForSeq2SeqLM.from_pretrained(name).eval())
        return self._models[name]

    def complete(self, system, user, max_tokens=800, images=None):
        import torch
        tok, model = self._load()
        enc = tok(user, return_tensors="pt", truncation=True, max_length=1024)
        with torch.no_grad():
            out = model.generate(**enc, max_new_tokens=min(max_tokens, 200), num_beams=3, no_repeat_ngram_size=3)
        return tok.decode(out[0], skip_special_tokens=True).strip()


class ExtractiveProvider(Provider):
    name, strong = "extractive", False

    def check(self):
        return True, "always available (returns verbatim evidence sentences)"

    def complete(self, system, user, max_tokens=800, images=None):
        raise GenerationError("The extractive provider cannot generate free text.")


PROVIDERS = {c.name: c for c in (AnthropicProvider, OpenAIProvider, OllamaProvider, LocalT5Provider, ExtractiveProvider)}
AUTO_ORDER = ["anthropic", "openai", "ollama", "local", "extractive"]

# ----------------------------------------------------------------------------- answers
SYSTEM = (
    "You are a careful research assistant. Answer ONLY from the numbered evidence passages. "
    "Never add facts, datasets, algorithms, metrics, numbers or names that are not in the passages. "
    "Output exactly this format:\n"
    "STATED:\n- <one atomic claim explicitly stated in the passages> [n]\n"
    "INFERRED:\n- <a claim you infer by combining passages, flagged as inference> [n][m]\n"
    "Each bullet ends with the passage number(s) it relies on. Leave INFERRED empty if there is none. "
    "If the passages do not contain the answer, output only: INSUFFICIENT EVIDENCE"
)


@dataclass
class DraftClaim:
    text: str
    kind: str                       # stated | inferred
    cited: list[int] = field(default_factory=list)


@dataclass
class GeneratedAnswer:
    claims: list[DraftClaim]
    insufficient: bool
    raw: str
    provider: str
    note: str = ""                  # e.g. fallback explanation


def format_passages(hits, words: int | None = None) -> str:
    lines = []
    for i, h in enumerate(hits, 1):
        t = " ".join(h.chunk.text.split()[:words]) if words else h.chunk.text
        lines.append(f"[{i}] ({h.chunk.title}, p.{h.chunk.page}, {h.chunk.section}) {t}")
    return "\n".join(lines)


def parse_cites(s: str) -> list[int]:
    return [int(n) for m in CITE.findall(s) for n in re.split(r"\s*,\s*", m)]


def strip_cites(s: str) -> str:
    return re.sub(r"\s*\[\d+(?:\s*,\s*\d+)*\]", "", s).strip()


def parse_structured(raw: str) -> tuple[list[DraftClaim], bool]:
    if "INSUFFICIENT EVIDENCE" in raw.upper() and "STATED:" not in raw.upper():
        return [], True
    kind, claims = "stated", []
    for line in raw.splitlines():
        t = line.strip()
        if re.match(r"^(\*\*)?stated(\*\*)?\s*:?", t, re.I) and len(t) < 14:
            kind = "stated"; continue
        if re.match(r"^(\*\*)?inferred(\*\*)?\s*:?", t, re.I) and len(t) < 16:
            kind = "inferred"; continue
        t = re.sub(r"^([-*•]|\d+[.)])\s*", "", t)
        if len(t.split()) >= 4:
            for part in split_sentences(t) or [t]:
                if len(strip_cites(part).split()) >= 3:
                    claims.append(DraftClaim(strip_cites(part), kind, parse_cites(part) or parse_cites(t)))
    return claims, not claims


class LLMGenerator:
    def __init__(self, settings: Settings, embedder=None, reranker=None):
        self.s, self.embedder, self.reranker = settings, embedder, reranker
        self._providers = {n: c(settings) for n, c in PROVIDERS.items()}
        self._checked: dict[str, tuple[bool, str]] = {}

    def _check(self, n: str, refresh: bool = False) -> tuple[bool, str]:
        if refresh or n not in self._checked:
            self._checked[n] = self._providers[n].check()
        return self._checked[n]

    def status(self, refresh: bool = False) -> list[dict]:
        out = []
        for n in AUTO_ORDER:
            ok, why = self._check(n, refresh)
            out.append({"provider": n, "available": ok, "detail": why, "strong": self._providers[n].strong,
                        "vision": bool(self._providers[n].vision)})
        return out

    def resolve(self) -> tuple[Provider, str]:
        """Returns (provider, note). The note explains a fallback when the requested provider is unavailable."""
        want = self.s.llm_provider
        note = ""
        if want != "auto" and want in self._providers:
            ok, why = self._check(want)
            if ok:
                return self._providers[want], ""
            note = f"Requested provider '{want}' is unavailable ({why})."
        for n in AUTO_ORDER:                      # probes lazily: stops at the first available provider
            if self._check(n)[0]:
                return self._providers[n], (note + f" Using '{n}' instead.").strip() if note else ""
        return self._providers["extractive"], note

    @property
    def active(self) -> str:
        return self.resolve()[0].name

    # ---------------- free-form completion for analysis modules (strong models only)
    def complete(self, system: str, user: str, max_tokens: int = 900, images=None) -> str:
        p, _ = self.resolve()
        if not p.strong:
            raise GenerationError(f"Provider '{p.name}' is not capable of instruction-following extraction.")
        return p.complete(system, user, max_tokens, images)

    @property
    def has_strong(self) -> bool:
        return self.resolve()[0].strong

    # ---------------- answers
    def generate_answer(self, question: str, hits, feedback: list[str] | None = None, overview: bool = False) -> GeneratedAnswer:
        provider, note = self.resolve()
        if not hits:
            return GeneratedAnswer([], True, "", provider.name, note)
        try:
            if provider.name == "extractive":
                return self._lead(hits, note) if overview else self._extractive(question, hits, note)
            if provider.name == "local":
                return self._local(provider, question, hits, feedback, note)
            user = f"Evidence passages:\n{format_passages(hits)}\n\nQuestion: {question}"
            if feedback:
                user += ("\n\nA verifier found these sentences from your previous draft unsupported by the passages. "
                         "Do not repeat them:\n- " + "\n- ".join(feedback))
            raw = provider.complete(SYSTEM, user, 700)
            claims, insufficient = parse_structured(raw)
            return GeneratedAnswer(claims, insufficient, raw, provider.name, note)
        except GenerationError as e:
            log.warning("generation failed with %s: %s; falling back to extractive", provider.name, e)
            g = self._extractive(question, hits, f"{note} {e} Fell back to extractive answer.".strip())
            return g

    def _local(self, provider, question, hits, feedback, note) -> GeneratedAnswer:
        ctx = "\n".join(f"[{i}] " + " ".join(h.chunk.text.split()[:110]) for i, h in enumerate(hits[:4], 1))
        prompt = ("Read the context and write one complete sentence that answers the question. Use only facts from the context. "
                  f"If the context does not answer the question, write: not stated.\n\nContext:\n{ctx}\n\nQuestion: {question}\n\nComplete sentence:")
        raw = provider.complete("", prompt, 160)
        if re.search(r"not stated|no information|cannot be determined", raw, re.I) or len(raw.split()) < 2:
            return GeneratedAnswer([], True, raw, provider.name, note)
        claims = [DraftClaim(x, "stated", []) for x in split_sentences(raw) if len(x.split()) >= 2]
        return GeneratedAnswer(claims, not claims, raw, provider.name, note)

    def _lead(self, hits, note: str = "", max_sentences: int = 3) -> GeneratedAnswer:
        """Overview fallback: the opening sentences of the abstract passage (what the authors say the paper is about)."""
        noise = re.compile(r"equal contribution|listing order|work performed|correspond|permission to|©|arxiv", re.I)
        claims = []
        for i, h in enumerate(hits, 1):
            for sent in split_sentences(h.chunk.text):
                if len(sent.split()) >= 8 and not noise.search(sent) and len(claims) < max_sentences:
                    claims.append(DraftClaim(sent, "stated", [i]))
            if claims:
                break
        return GeneratedAnswer(claims, not claims, " ".join(c.text for c in claims), "extractive", note)

    def _extractive(self, question: str, hits, note: str = "", max_sentences: int = 3) -> GeneratedAnswer:
        cands = [(s, i) for i, h in enumerate(hits, 1) if h.chunk.kind == "text" for s in split_sentences(h.chunk.text)
                 if len(s.split()) >= 6]
        if not cands:
            cands = [(s, i) for i, h in enumerate(hits, 1) for s in split_sentences(h.chunk.text) if len(s.split()) >= 4]
        if not cands:
            return GeneratedAnswer([], True, "", "extractive", note)
        q = set(tokenize(question))
        lex = [len(q & set(tokenize(s))) / max(len(q), 1) for s, _ in cands]
        if self.reranker is not None and self.reranker.neural:
            neural = self.reranker.score(question, [s for s, _ in cands])
            # a sentence must itself answer the question (cross-encoder relevance), otherwise we say "insufficient"
            scores = [0.4 * a + 0.6 * b if b >= 0.05 else 0.0 for a, b in zip(lex, neural)]
        else:
            scores = [x if x >= 0.3 else 0.0 for x in lex]
        chosen, seen = [], set()
        for sc, (s, i) in sorted(zip(scores, cands), key=lambda x: -x[0]):
            if s not in seen and len(chosen) < max_sentences and sc > 0:
                chosen.append((i, s)); seen.add(s)
        claims = [DraftClaim(s, "stated", [i]) for i, s in sorted(chosen)]
        return GeneratedAnswer(claims, not claims, " ".join(c.text for c in claims), "extractive", note)
