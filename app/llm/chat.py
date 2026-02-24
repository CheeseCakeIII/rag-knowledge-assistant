from __future__ import annotations
from typing import List, Dict
from app.llm.providers import resolve_llm_provider
from app.core.config import settings

class ChatLLM:
    def answer(self, question: str, context: str) -> str:
        raise NotImplementedError

class MockChat(ChatLLM):
    def answer(self, question: str, context: str) -> str:
        # A deterministic, retrieval-grounded stub:
        # - Extracts a few "most relevant" lines by keyword overlap
        # - Produces a short synthesized answer
        import re
        q_tokens = set(re.findall(r"[a-zA-Zа-яА-Я0-9]{3,}", question.lower()))
        lines = [ln.strip() for ln in context.split("\n") if ln.strip()]
        scored = []
        for ln in lines:
            t = set(re.findall(r"[a-zA-Zа-яА-Я0-9]{3,}", ln.lower()))
            score = len(q_tokens & t)
            if score:
                scored.append((score, ln))
        scored.sort(reverse=True, key=lambda x: x[0])
        picks = [ln for _, ln in scored[:6]]
        if not picks:
            picks = lines[:6]
        bullet = "\n".join(f"- {p}" for p in picks[:6])
        return (
            "Я запущен в **локальном режиме-заглушке** (без OpenAI ключа).\n\n"
            "Ниже — извлечённые фрагменты, на которые я опираюсь:\n"
            f"{bullet}\n\n"
            "Если хочешь более “умные” ответы (перефразирование/обобщение), добавь `OPENAI_API_KEY` в `.env`."
        )

class OpenAIChat(ChatLLM):
    def __init__(self) -> None:
        from openai import OpenAI
        self.client = OpenAI(api_key=settings.openai_api_key)
        self.model = settings.openai_model

    def answer(self, question: str, context: str) -> str:
        system = (
            "You are a helpful assistant. Answer ONLY using the provided context. "
            "If the context is insufficient, say you don't know. Keep it concise."
        )
        user = f"CONTEXT:\n{context}\n\nQUESTION:\n{question}"
        resp = self.client.chat.completions.create(
            model=self.model,
            messages=[
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            temperature=0.2,
        )
        return resp.choices[0].message.content.strip()

def get_chat_llm() -> ChatLLM:
    p = resolve_llm_provider()
    if p == "openai":
        return OpenAIChat()
    return MockChat()
