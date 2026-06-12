"""Pluggable chat-model client for behavioral experiments.

Providers:
  mock       - deterministic, offline. Lets the whole pipeline run with no keys.
  anthropic  - needs `pip install anthropic` and ANTHROPIC_API_KEY
  openai     - needs `pip install openai` and OPENAI_API_KEY

Usage:
    from models import get_client
    client = get_client("mock")                 # or "anthropic:claude-opus-4-8"
    reply = client.complete("system prompt", "user prompt")

Swap provider with the --model flag on the runners; nothing else changes.
"""
from __future__ import annotations
import hashlib, os, re


def _load_dotenv():
    """Load KEY=VALUE lines from project .env into os.environ (no dependency).
    Keys already in the environment are NOT overwritten."""
    path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), ".env")
    if not os.path.exists(path):
        return
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            k, _, v = line.partition("=")
            os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))


_load_dotenv()


class MockClient:
    """Offline stand-in. Returns plausible, deterministic answers so the
    pipeline (parsing, scoring, metrics) can be validated without a live model.

    It is intentionally a *weak* model: it reads the bracket Hanja gloss if one
    is present (simulating surface-script reliance) and otherwise guesses from a
    hash. This produces non-trivial Hanja Gain / Wrong-Hanja Cost signals so the
    metrics code is exercised on realistic-looking variation."""

    name = "mock"

    def complete(self, system: str, user: str) -> str:
        text = user
        # Disambiguation task: choices labelled "A. .. B. .." -> pick a letter.
        if re.search(r"\n\s*A[.)]", user):
            shown = re.search(r"\(([一-鿿]{1,4})\)", user)  # bracket Hanja, if any
            if shown:
                # surface reliance: if the shown Hanja matches an option, pick it.
                for line in user.splitlines():
                    m = re.match(r"\s*([A-D])[.)]\s*([一-鿿]{1,4})", line)
                    if m and m.group(2) == shown.group(1):
                        return m.group(1)
            # otherwise hash-pick among A-D (weak prior, slightly favors A)
            h = int(hashlib.md5(user.encode()).hexdigest(), 16)
            return "AAAB"[h % 4]
        # Translation / free text: echo a canned Chinese-ish response.
        return "（mock 译文）" + re.sub(r"[（(].*?[)）]", "", user.split("\n")[-1])[:40]


# OpenAI-compatible providers: (api_key env var, base_url).
_OPENAI_COMPAT = {
    "openai":   ("OPENAI_API_KEY",   None),
    "deepseek": ("DEEPSEEK_API_KEY", "https://api.deepseek.com"),
    "gemini":   ("GEMINI_API_KEY",   "https://generativelanguage.googleapis.com/v1beta/openai/"),
}


class _SDKClient:
    def __init__(self, provider: str, model: str):
        self.name = f"{provider}:{model}"
        self.provider, self.model = provider, model
        if provider == "anthropic":
            import anthropic  # noqa
            # SDK honors Retry-After on 429 -> high max_retries self-throttles to the
            # org rate limit (Opus = 50 req/min) instead of failing the run.
            self._c = anthropic.Anthropic(max_retries=12)
        elif provider in _OPENAI_COMPAT:
            import openai  # noqa
            env, base = _OPENAI_COMPAT[provider]
            key = os.environ.get(env)
            if not key:
                raise SystemExit(f"{env} not set (put it in project .env). provider={provider}")
            self._c = openai.OpenAI(api_key=key, base_url=base, max_retries=12)
        else:
            raise ValueError(f"unknown provider {provider!r}")

    def complete(self, system: str, user: str) -> str:
        if self.provider == "anthropic":
            r = self._c.messages.create(
                model=self.model, max_tokens=512, system=system,
                messages=[{"role": "user", "content": user}])
            return r.content[0].text.strip()
        r = self._c.chat.completions.create(
            model=self.model, max_tokens=512,
            messages=[{"role": "system", "content": system},
                      {"role": "user", "content": user}])
        # some providers (e.g. Gemini via OpenAI-compat) return None content on
        # safety-filtered or empty completions -> treat as empty, don't crash.
        content = r.choices[0].message.content
        return content.strip() if content else ""


class HFClient:
    """Local HuggingFace causal-LM chat client (greedy, deterministic). Runs on MPS/CPU.
    For weak/local models; single-threaded (use --workers 1)."""

    def __init__(self, model_id: str, max_new_tokens: int = 24):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
        self.name = f"hf:{model_id}"
        self.max_new = max_new_tokens
        self.tok = AutoTokenizer.from_pretrained(model_id)
        self.dev = "mps" if torch.backends.mps.is_available() else "cpu"
        self.model = AutoModelForCausalLM.from_pretrained(
            model_id, torch_dtype=torch.float32).to(self.dev).eval()

    def complete(self, system: str, user: str) -> str:
        import torch
        msgs = [{"role": "system", "content": system}, {"role": "user", "content": user}]
        enc = self.tok.apply_chat_template(msgs, add_generation_prompt=True,
                                           return_tensors="pt", return_dict=True)
        enc = {k: v.to(self.dev) for k, v in enc.items()}
        n_in = enc["input_ids"].shape[1]
        with torch.no_grad():
            out = self.model.generate(**enc, max_new_tokens=self.max_new, do_sample=False,
                                      pad_token_id=self.tok.eos_token_id)
        return self.tok.decode(out[0][n_in:], skip_special_tokens=True).strip()


def get_client(spec: str):
    """spec: 'mock' | 'anthropic[:m]' | 'openai[:m]' | 'deepseek[:m]' | 'gemini[:m]' | 'hf:<repo>'."""
    if spec == "mock":
        return MockClient()
    if spec.startswith("hf:"):
        return HFClient(spec[3:])
    provider, _, model = spec.partition(":")
    defaults = {"anthropic": "claude-opus-4-8", "openai": "gpt-4o",
                "deepseek": "deepseek-chat", "gemini": "gemini-2.5-flash"}
    return _SDKClient(provider, model or defaults.get(provider, ""))
