"""Optional SDK adapters. Credentials are read by the SDK or supplied explicitly."""
from typing import Protocol


class Provider(Protocol):
    def complete(self, prompt: str) -> str: ...


class OpenAIProvider:
    def __init__(self, model, *, base_url=None, api_key=None, client=None):
        if client is None:
            from openai import OpenAI
            client = OpenAI(base_url=base_url, api_key=api_key)
        self.client, self.model = client, model

    def complete(self, prompt):
        result = self.client.chat.completions.create(model=self.model, messages=[{"role": "user", "content": prompt}])
        return result.choices[0].message.content or ""


class AnthropicProvider:
    def __init__(self, model, *, api_key=None, max_tokens=4096, client=None):
        if client is None:
            from anthropic import Anthropic
            client = Anthropic(api_key=api_key)
        self.client, self.model, self.max_tokens = client, model, max_tokens

    def complete(self, prompt):
        result = self.client.messages.create(model=self.model, max_tokens=self.max_tokens, messages=[{"role": "user", "content": prompt}])
        return "\n".join(block.text for block in result.content if block.type == "text")
