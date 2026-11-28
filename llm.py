"""LLM factory. Swap providers with the LLM_PROVIDER env var, no code change."""
import os

_llm_cache = {}


def get_llm(temperature: float = 0.0):
    provider = os.getenv("LLM_PROVIDER", "ollama").lower()
    key = (provider, temperature)
    if key in _llm_cache:
        return _llm_cache[key]

    if provider == "groq":
        from langchain_groq import ChatGroq

        llm = ChatGroq(
            model=os.getenv("GROQ_MODEL", "llama-3.1-8b-instant"),
            temperature=temperature,
        )
    else:  # default: fully local, zero cost
        from langchain_ollama import ChatOllama

        llm = ChatOllama(
            model=os.getenv("OLLAMA_MODEL", "llama3.1:8b"),
            temperature=temperature,
        )

    _llm_cache[key] = llm
    return llm
