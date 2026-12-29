"""Tests for the chatbot module. A FAKE transport replaces the internet."""
import pytest

from src.chatbot.chatbot import ANTHROPIC_URL, Chatbot, ChatbotError, default_transport


class FakeTransport:
    def __init__(self, answer):
        self.answer, self.calls = answer, []

    def __call__(self, url, headers, body, timeout):
        self.calls.append((url, headers, body, timeout))
        return self.answer


def test_demo_mode_is_default_and_says_no_llm_is_connected():
    bot = Chatbot()
    assert bot.mode == "demo" and bot.is_demo
    reply = bot.reply("hello")
    assert "No LLM is connected" in reply and "passed the injection check" in reply


@pytest.mark.parametrize("provider,key,model", [("anthropic", None, "m"), ("anthropic", "k", None), ("openai", "", "m")])
def test_missing_credentials_fall_back_to_demo_with_a_note(provider, key, model):
    bot = Chatbot(provider=provider, api_key=key, model=model)
    assert bot.is_demo and "missing" in bot.note


def test_unknown_provider_falls_back_to_demo():
    bot = Chatbot(provider="banana", api_key="k", model="m")
    assert bot.is_demo and "Unknown" in bot.note


def test_anthropic_request_and_response():
    transport = FakeTransport({"content": [{"type": "text", "text": "Hi "}, {"type": "text", "text": "there"}]})
    bot = Chatbot("anthropic", api_key="SECRET", model="some-model", transport=transport)
    assert bot.reply("Hello?") == "Hi there"
    url, headers, body, _ = transport.calls[0]
    assert url == ANTHROPIC_URL and headers["x-api-key"] == "SECRET" and "anthropic-version" in headers
    assert body["model"] == "some-model" and body["messages"] == [{"role": "user", "content": "Hello?"}]
    assert "system" in body


def test_openai_style_request_and_response():
    transport = FakeTransport({"choices": [{"message": {"content": "Paris"}}]})
    bot = Chatbot("openai", api_key="SECRET", model="m", base_url="http://localhost:1234/v1/", transport=transport)
    assert bot.reply("Capital of France?") == "Paris"
    url, headers, body, _ = transport.calls[0]
    assert url == "http://localhost:1234/v1/chat/completions"
    assert headers["authorization"] == "Bearer SECRET"
    assert [m["role"] for m in body["messages"]] == ["system", "user"]


@pytest.mark.parametrize("provider,bad_answer", [("anthropic", {"oops": 1}), ("anthropic", {"content": []}),
                                                 ("openai", {"choices": []}), ("openai", {"choices": [{"message": {"content": ""}}]})])
def test_bad_api_answers_raise_chatbot_error(provider, bad_answer):
    bot = Chatbot(provider, api_key="k", model="m", transport=FakeTransport(bad_answer))
    with pytest.raises(ChatbotError):
        bot.reply("hi")


def test_network_errors_become_chatbot_errors_without_leaking_the_key(monkeypatch):
    import urllib.error
    import urllib.request

    def fake_urlopen(request, timeout):
        raise urllib.error.HTTPError(request.full_url, 401, "Unauthorized", {}, None)
    monkeypatch.setattr(urllib.request, "urlopen", fake_urlopen)
    with pytest.raises(ChatbotError) as info:
        default_transport("http://x", {"x-api-key": "TOPSECRET"}, {}, 1)
    assert "401" in str(info.value) and "TOPSECRET" not in str(info.value)


def test_from_env(monkeypatch):
    monkeypatch.setenv("LLM_PROVIDER", "openai")
    monkeypatch.setenv("LLM_API_KEY", "k")
    monkeypatch.setenv("LLM_MODEL", "m")
    assert Chatbot.from_env().mode == "openai"
    monkeypatch.delenv("LLM_PROVIDER")
    assert Chatbot.from_env().is_demo
