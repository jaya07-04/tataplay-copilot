import os
from typing import Optional

try:
    from mock_llm import generate_response as _mock_generate
except Exception:
    _mock_generate = None


class LLMClient:
    def __init__(self, model: str = "gpt-4o-mini", api_key: Optional[str] = None):
        self.model = model
        self.api_key = api_key or os.getenv("OPENAI_API_KEY")

    def complete(self, prompt: str, system_prompt: str = "You are a helpful Tata Play analytics and copilot assistant.") -> str:
        if _mock_generate is not None:
            return _mock_generate(prompt=prompt, system_prompt=system_prompt, model=self.model)
        if self.api_key:
            try:
                from openai import OpenAI
                client = OpenAI(api_key=self.api_key)
                resp = client.chat.completions.create(
                    model=self.model,
                    messages=[
                        {"role": "system", "content": system_prompt},
                        {"role": "user", "content": prompt},
                    ],
                    temperature=0.2,
                )
                return resp.choices[0].message.content or ""
            except Exception as exc:
                return f"[LLM fallback after error: {exc}] Prompt received: {prompt[:200]}"
        return f"[Mock LLM response | model={self.model}] Summary for query: {prompt[:240]}"
