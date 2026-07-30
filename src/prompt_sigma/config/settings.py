from pydantic_settings import BaseSettings, SettingsConfigDict
from typing import Optional

class DatabaseConfig(BaseSettings):
    url: str = "sqlite:///./prompt_sigma.db"
    
    model_config = SettingsConfigDict(env_prefix="DB_", env_file=".env", extra="ignore")

class TelemetryConfig(BaseSettings):
    langfuse_public_key: Optional[str] = None
    langfuse_secret_key: Optional[str] = None
    langfuse_host: str = "https://cloud.langfuse.com"
    
    model_config = SettingsConfigDict(env_prefix="TELEMETRY_", env_file=".env", extra="ignore")

class EvaluationThresholds(BaseSettings):
    min_faithfulness: float = 0.85
    min_format_validity: float = 0.99
    
    model_config = SettingsConfigDict(env_prefix="EVAL_", env_file=".env", extra="ignore")

class JudgeConfig(BaseSettings):
    provider_name: str = "groq"  # or 'openai', 'anthropic', 'ollama'
    model_name: str = "llama3-70b-8192"
    temperature: float = 0.0
    
    model_config = SettingsConfigDict(env_prefix="JUDGE_", env_file=".env", extra="ignore")

class Settings(BaseSettings):
    db: DatabaseConfig = DatabaseConfig()
    telemetry: TelemetryConfig = TelemetryConfig()
    eval_thresholds: EvaluationThresholds = EvaluationThresholds()
    judge: JudgeConfig = JudgeConfig()

settings = Settings()
