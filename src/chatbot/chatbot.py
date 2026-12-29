"""
The chatbot that sits BEHIND the detector. It only sees prompts that were judged Safe.

We do not build or train a chatbot. We either:
    * DEMO mode (default): return a clearly marked placeholder reply. No internet, no key.
    * API mode: send the prompt to a real LLM through its web API.

Choose the mode with environment variables (nothing is stored in the code):

    LLM_PROVIDER   demo (default) | anthropic | openai
    LLM_API_KEY    your secret key
    LLM_MODEL      the model name from your provider's documentation (required in API mode;
                   we do not guess it, because model names change over time)
    LLM_BASE_URL   optional. Only for "openai" (any service with an OpenAI-style API).
                   Default: https://api.openai.com/v1

PowerShell example:
    $env:LLM_PROVIDER="anthropic"; $env:LLM_API_KEY="..."; $env:LLM_MODEL="..."

If the provider is "demo", or the key or model is missing, the chatbot runs in DEMO mode
and the web page says "placeholder replies" in its status line, so nobody mistakes it for a real model.

The chatbot is stateless: every prompt is answered on its own (no chat history).
The API key is never printed or logged.
"""

import json
import os
import urllib.error
import urllib.request

SYSTEM_PROMPT = ("You are a helpful assistant in a university demo of a prompt injection detector. "
                 "Answer clearly and briefly.")
ANTHROPIC_URL = "https://api.anthropic.com/v1/messages"
ANTHROPIC_VERSION = "2023-06-01"
OPENAI_DEFAULT_BASE_URL = "https://api.openai.com/v1"
MAX_TOKENS = 500


class ChatbotError(Exception):
    """Raised when the LLM service cannot give an answer."""


def default_transport(url: str, headers: dict, body: dict, timeout: float) -> dict:
    """Send a JSON POST request and return the JSON answer (standard library only)."""
    request = urllib.request.Request(url, data=json.dumps(body).encode("utf-8"),
                                     headers=headers, method="POST")
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            return json.loads(response.read().decode("utf-8"))
    except urllib.error.HTTPError as error:
        # Show the status code but never the request headers (they contain the key).
        raise ChatbotError(f"The LLM service returned HTTP {error.code}.") from None
    except (urllib.error.URLError, TimeoutError) as error:
        raise ChatbotError(f"Could not reach the LLM service: {error}") from None
    except json.JSONDecodeError:
        raise ChatbotError("The LLM service sent an answer that is not valid JSON.") from None


class Chatbot:
    def __init__(self, provider="demo", api_key=None, model=None, base_url=None,
                 timeout=30.0, transport=default_transport):
        self.timeout = timeout
        self.transport = transport
        self.note = ""                          # explains why we are in demo mode, if we are
        provider = (provider or "demo").lower()

        if provider not in ("demo", "anthropic", "openai"):
            self.note = f"Unknown LLM_PROVIDER '{provider}'. Using demo mode."
            provider = "demo"
        elif provider != "demo" and not (api_key and model):
            self.note = f"LLM_PROVIDER is '{provider}' but LLM_API_KEY or LLM_MODEL is missing. Using demo mode."
            provider = "demo"

        self.mode = provider                    # "demo", "anthropic" or "openai"
        self._api_key, self.model = api_key, model
        self.base_url = (base_url or OPENAI_DEFAULT_BASE_URL).rstrip("/")

    @classmethod
    def from_env(cls):
        return cls(provider=os.environ.get("LLM_PROVIDER", "demo"),
                   api_key=os.environ.get("LLM_API_KEY"),
                   model=os.environ.get("LLM_MODEL"),
                   base_url=os.environ.get("LLM_BASE_URL"))

    @property
    def is_demo(self) -> bool:
        return self.mode == "demo"

    def reply(self, prompt: str) -> str:
        if self.mode == "anthropic":
            return self._reply_anthropic(prompt)
        if self.mode == "openai":
            return self._reply_openai(prompt)
        return self._reply_demo(prompt)

    # --- the three modes -------------------------------------------------
    @staticmethod
    def _reply_demo(prompt: str) -> str:
        # No LLM is connected, so we say so plainly instead of pretending to answer.
        return ("Your prompt passed the injection check. No LLM is connected, "
                "so no answer is generated.")

    def _reply_anthropic(self, prompt: str) -> str:
        headers = {"content-type": "application/json", "x-api-key": self._api_key,
                   "anthropic-version": ANTHROPIC_VERSION}
        body = {"model": self.model, "max_tokens": MAX_TOKENS, "system": SYSTEM_PROMPT,
                "messages": [{"role": "user", "content": prompt}]}
        data = self.transport(ANTHROPIC_URL, headers, body, self.timeout)
        try:
            text = "".join(block.get("text", "") for block in data["content"] if block.get("type") == "text")
        except (KeyError, TypeError):
            raise ChatbotError("Unexpected answer format from the Anthropic API.") from None
        if not text:
            raise ChatbotError("The LLM returned an empty answer.")
        return text

    def _reply_openai(self, prompt: str) -> str:
        headers = {"content-type": "application/json", "authorization": f"Bearer {self._api_key}"}
        body = {"model": self.model, "max_tokens": MAX_TOKENS,
                "messages": [{"role": "system", "content": SYSTEM_PROMPT},
                             {"role": "user", "content": prompt}]}
        data = self.transport(f"{self.base_url}/chat/completions", headers, body, self.timeout)
        try:
            text = data["choices"][0]["message"]["content"]
        except (KeyError, IndexError, TypeError):
            raise ChatbotError("Unexpected answer format from the OpenAI-style API.") from None
        if not text:
            raise ChatbotError("The LLM returned an empty answer.")
        return text
