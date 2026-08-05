from prompt_sigma.config.settings import settings
from prompt_sigma.core.interfaces import JudgeLLMProtocol, StorageProtocol, TelemetryProtocol

def get_judge_provider() -> JudgeLLMProtocol:
    """Lazily load and return the configured Judge LLM Provider."""
    if settings.judge.provider_name == "ollama":
        # Lazy import
        from prompt_sigma.providers.llm_judge import OllamaJudgeProvider
        return OllamaJudgeProvider(model_name=settings.judge.model_name, temperature=settings.judge.temperature)
    elif settings.judge.provider_name == "openai":
        from prompt_sigma.providers.llm_judge import OpenAIJudgeProvider
        return OpenAIJudgeProvider(model_name=settings.judge.model_name, temperature=settings.judge.temperature)
    elif settings.judge.provider_name == "groq":
        from prompt_sigma.providers.llm_judge import GroqJudgeProvider
        return GroqJudgeProvider(model_name=settings.judge.model_name, temperature=settings.judge.temperature)
    else:
        raise ValueError(f"Unknown judge provider: {settings.judge.provider_name}")

def get_storage_provider() -> StorageProtocol:
    """Lazily load and return the configured Storage Provider."""
    # Assuming SQLite by default for simplicity in this factory
    from prompt_sigma.providers.sqlite_storage import SQLiteStorageProvider
    return SQLiteStorageProvider(db_url=settings.db.url)

def get_telemetry_provider() -> TelemetryProtocol:
    """Lazily load and return the configured Telemetry Provider."""
    from prompt_sigma.providers.langfuse_telemetry import LangfuseTelemetryProvider
    return LangfuseTelemetryProvider(
        public_key=settings.telemetry.langfuse_public_key,
        secret_key=settings.telemetry.langfuse_secret_key,
        host=settings.telemetry.langfuse_host
    )
