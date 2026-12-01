from pydantic_settings import BaseSettings, SettingsConfigDict

class Settings(BaseSettings):
    # Database
    database_url: str = (
        "postgresql://cs_user:cs_pass@localhost:5432/credit_scoring"
    )
    # Model configuration
    model_path: str = "./models/lightgbm_model.pkl"
    # Classification thresholds
    default_threshold: float = 0.15
    low_risk_threshold: float = 0.10
    medium_risk_threshold: float = 0.25
    # API configuration
    api_host: str = "0.0.0.0"
    api_port: int = 8000
    debug: bool = False
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore"
    )

settings = Settings()
