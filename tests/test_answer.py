"""Tests for gw_rag.answer with a fake client (no network, no API key)."""

from types import SimpleNamespace

from gw_rag.answer import DECLINE, answer_question, build_prompt, cost_usd, is_decline, load_api_key, parse_citations

CHUNKS = [{"arxiv_id": "1602.03837", "page": 1, "text": "The ratio was 24."},
          {"arxiv_id": "gr-qc/0405045", "page": 3, "text": "Another passage."}]


class FakeClient:
    """Mimics client.messages.create and remembers how it was called."""

    def __init__(self, text):
        self.text, self.calls = text, []
        self.messages = SimpleNamespace(create=self.create)

    def create(self, **kwargs):
        self.calls.append(kwargs)
        return SimpleNamespace(content=[SimpleNamespace(type="text", text=self.text)],
                               usage=SimpleNamespace(input_tokens=120, output_tokens=15))


def test_prompt_numbers_passages_and_gives_citation_form():
    prompt = build_prompt("What ratio?", CHUNKS)
    assert "[1] (paper 1602.03837, page 1; cite as [1602.03837 p.1])" in prompt
    assert "[2] (paper gr-qc/0405045, page 3" in prompt and prompt.endswith("Question: What ratio?")


def test_parse_citations_handles_old_style_ids_and_duplicates():
    text = "It was 24 [1602.03837 p.1]. Also [gr-qc/0405045 p.3] and again [1602.03837 p.1]."
    assert parse_citations(text) == [("1602.03837", 1), ("gr-qc/0405045", 3)]


def test_answer_question_sets_no_sampling_parameters_and_reports_usage():
    client = FakeClient("24 [1602.03837 p.1]")
    result = answer_question(client, "What ratio?", CHUNKS)
    assert client.calls[0]["model"] == "claude-haiku-5-5"
    # claude-haiku-5-5 rejects temperature / top_p / top_k, so none may be sent
    assert not {"temperature", "top_p", "top_k"} & set(client.calls[0])
    assert result["answer"] == "24 [1602.03837 p.1]" and result["cited"] == [("1602.03837", 1)]
    assert (result["input_tokens"], result["output_tokens"], result["declined"]) == (120, 15, False)


def test_decline_is_detected():
    assert answer_question(FakeClient(DECLINE), "q", CHUNKS)["declined"] is True
    assert is_decline(f"  {DECLINE}\n") and not is_decline("24")


def test_load_api_key_from_env_file_without_printing(tmp_path, monkeypatch, capsys):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    env = tmp_path / ".env"
    assert load_api_key(env) is None  # no file
    env.write_text("OTHER=1\nANTHROPIC_API_KEY='fake-key-123'\n", encoding="utf-8")
    assert load_api_key(env) == "fake-key-123"
    monkeypatch.setenv("ANTHROPIC_API_KEY", "from-env")
    assert load_api_key(env) == "from-env"
    assert capsys.readouterr().out == ""


def test_cost_uses_per_million_prices_and_is_reported_per_answer():
    assert cost_usd(1_000_000, 0) == 0.10 and cost_usd(0, 1_000_000) == 0.50
    assert answer_question(FakeClient("24 [1602.03837 p.1]"), "q", CHUNKS)["cost_usd"] == cost_usd(120, 15)
