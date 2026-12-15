"""LLM provider code paths, exercised against fake servers / a stub SDK (no real API keys needed)."""
import json
import sys
import threading
import types
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import pytest

from backend.llm_generator import GenerationError, LLMGenerator, parse_structured
from backend.multimodal_processor import MultimodalProcessor
from config import Settings

ANSWER = "STATED:\n- The Graph Sorter is trained with the Adam optimizer using a learning rate of 0.003. [1]\nINFERRED:\n"


class Fake(BaseHTTPRequestHandler):
    seen = []
    mode = "ok"

    def log_message(self, *a):
        pass

    def _send(self, code, obj):
        body = json.dumps(obj).encode()
        self.send_response(code); self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body))); self.end_headers(); self.wfile.write(body)

    def do_GET(self):
        self._send(200, {"models": [{"name": "llama3.1:latest"}]})                  # Ollama /api/tags

    def do_POST(self):
        payload = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        Fake.seen.append((self.path, dict(self.headers), payload))
        if Fake.mode == "error":
            return self._send(500, {"error": "boom"})
        if self.path.endswith("/chat/completions"):
            self._send(200, {"choices": [{"message": {"content": ANSWER}}]})
        else:
            self._send(200, {"message": {"content": ANSWER}})                        # Ollama /api/chat


@pytest.fixture()
def server():
    srv = HTTPServer(("127.0.0.1", 0), Fake)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    Fake.seen, Fake.mode = [], "ok"
    yield f"http://127.0.0.1:{srv.server_port}"
    srv.shutdown()


def gen(**kw):
    s = Settings()
    for k, v in kw.items():
        setattr(s, k, v)
    return LLMGenerator(s)


def hits(ctx, papers):
    return ctx.retriever.retrieve("default", "Which optimizer is used?", [papers["paper_a"].id], final_k=3).hits


def test_openai_compatible_provider(server, monkeypatch, ctx, papers):
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    g = gen(llm_provider="openai", openai_base_url=server + "/v1", openai_model="my-model")
    a = g.generate_answer("Which optimizer is used?", hits(ctx, papers))
    path, headers, body = Fake.seen[0]
    assert a.provider == "openai" and path == "/v1/chat/completions" and headers["Authorization"] == "Bearer sk-test"
    assert body["model"] == "my-model" and "Evidence passages" in body["messages"][1]["content"]
    assert a.claims and a.claims[0].cited == [1] and not a.insufficient


def test_ollama_provider(server, ctx, papers):
    g = gen(llm_provider="ollama", ollama_url=server, ollama_model="llama3.1")
    assert g.resolve()[0].name == "ollama"
    a = g.generate_answer("Which optimizer is used?", hits(ctx, papers), feedback=["bad claim"])
    assert a.provider == "ollama" and "bad claim" in Fake.seen[0][2]["messages"][1]["content"]     # correction feedback reaches the model


def test_ollama_model_not_pulled_is_reported(server):
    g = gen(llm_provider="ollama", ollama_url=server, ollama_model="mistral", )
    prov, note = g.resolve()
    assert prov.name != "ollama" and "not pulled" in note


def test_api_error_falls_back_to_extractive_with_message(server, monkeypatch, ctx, papers):
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    Fake.mode = "error"
    g = gen(llm_provider="openai", openai_base_url=server + "/v1")
    a = g.generate_answer("Which optimizer is used?", hits(ctx, papers))
    assert a.provider == "extractive" and "Fell back" in a.note and "OpenAI-compatible API error" in a.note


def test_unreachable_ollama_is_reported():
    prov, note = gen(llm_provider="ollama", ollama_url="http://127.0.0.1:9").resolve()
    assert prov.name != "ollama" and "no Ollama server" in note


class StubAnthropic:
    calls = []

    def __init__(self, api_key=None, timeout=None):
        self.key = api_key
        self.messages = self

    def create(self, **kw):
        StubAnthropic.calls.append((self.key, kw))
        return types.SimpleNamespace(content=[types.SimpleNamespace(type="text", text=ANSWER)])


def test_anthropic_provider_and_vision(monkeypatch, ctx, papers, tmp_path):
    stub = types.ModuleType("anthropic"); stub.Anthropic = StubAnthropic
    monkeypatch.setitem(sys.modules, "anthropic", stub)
    monkeypatch.setenv("ANTHROPIC_API_KEY", "ak-test")
    g = gen(llm_provider="anthropic")
    prov, note = g.resolve()
    assert prov.name == "anthropic" and prov.vision and not note
    a = g.generate_answer("Which optimizer is used?", hits(ctx, papers))
    key, kw = StubAnthropic.calls[-1]
    assert key == "ak-test" and kw["model"] == "claude-sonnet-5-5" and "numbered evidence passages" in kw["system"] and a.claims

    # figure Q&A sends the image to the vision model
    img = tmp_path / "fig.png"; img.write_bytes(b"\x89PNG\r\n\x1a\nfake")
    fig = ctx.db.get_chunks("default", kinds=["text"])[0]
    fig.kind, fig.meta = "figure", {"label": "Figure 1", "caption": "Figure 1: test", "image_path": str(img)}
    out = MultimodalProcessor(ctx.db, ctx.retriever, g)._answer_figure("What does it show?", fig, [])
    content = StubAnthropic.calls[-1][1]["messages"][0]["content"]
    assert any(b.get("type") == "image" for b in content) and "vision-language model" in out.method


def test_missing_key_message_and_no_secret_in_source():
    g = gen(llm_provider="anthropic")
    import os
    os.environ.pop("ANTHROPIC_API_KEY", None)
    assert "ANTHROPIC_API_KEY is not set" in g.resolve()[1]
    src = "".join(p.read_text() for p in Path(__file__).resolve().parents[1].glob("backend/*.py"))
    assert "sk-" not in src and "ak-" not in src            # nothing hardcoded


def test_parse_structured_handles_markdown_and_insufficient():
    claims, insuff = parse_structured("**STATED:**\n1. A uses B [1]\n**INFERRED:**\n* C probably follows [2]")
    assert [c.kind for c in claims] == ["stated", "inferred"] and not insuff
    assert parse_structured("INSUFFICIENT EVIDENCE") == ([], True)
