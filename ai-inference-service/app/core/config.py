from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    app_name: str
    app_version: str

    model_name: str

    max_text_length: int
    max_batch_size: int

    host: str
    port: int

    log_level: str

    model_config = SettingsConfigDict(env_file=".env", extra="forbid")


settings = Settings()
