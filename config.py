"""Application configuration and clinic YAML loader for VoxDesk.

Reuses the configuration pattern and clinic.yaml structure from VoiceDesk,
stripped of unused WebRTC/TTS/ChromaDB settings to stay lightweight.
"""
from pathlib import Path
from typing import Any, Dict, List

import yaml
from pydantic_settings import BaseSettings, SettingsConfigDict

PROJECT_ROOT = Path(__file__).resolve().parent


def _is_real_key(value: str) -> bool:
    """Return True if an API key value looks configured (not empty/placeholder)."""
    if not value:
        return False
    lower = value.strip().lower()
    return bool(lower) and not lower.startswith(("your_", "xxx", "placeholder", "replace_"))


class Settings(BaseSettings):
    """Typed environment settings for VoxDesk."""

    HOST: str = "127.0.0.1"
    PORT: int = 8000
    ENVIRONMENT: str = "development"
    LOG_LEVEL: str = "INFO"

    # Provider selection
    STT_PROVIDER: str = "auto"   # auto | deepgram | faster_whisper | none
    LLM_PROVIDER: str = "auto"   # auto | groq | openai | rule_based

    # API Keys (environment variables / .env only)
    GROQ_API_KEY: str = ""
    DEEPGRAM_API_KEY: str = ""
    OPENAI_API_KEY: str = ""

    # Models
    GROQ_MODEL: str = "qwen/qwen3.8-27b"
    OPENAI_MODEL: str = "gpt-4o-mini"
    DEEPGRAM_STT_MODEL: str = "nova-3"
    DEEPGRAM_STT_LANGUAGE: str = "multi"

    # Optional local faster-whisper config
    WHISPER_MODEL_SIZE: str = "base"
    WHISPER_DEVICE: str = "cpu"
    WHISPER_COMPUTE_TYPE: str = "int8"

    # Audio constraints
    MAX_AUDIO_SIZE_MB: int = 25

    # Storage paths
    DATABASE_PATH: str = "data/voxdesk.db"
    CLINIC_CONFIG_PATH: str = "config/clinic.yaml"
    OUTPUT_DIR: str = "outputs"

    model_config = SettingsConfigDict(
        env_file=str(PROJECT_ROOT / ".env"),
        env_file_encoding="utf-8",
        extra="ignore",
    )

    @property
    def database_path(self) -> Path:
        p = Path(self.DATABASE_PATH)
        if not p.is_absolute():
            p = PROJECT_ROOT / p
        p.parent.mkdir(parents=True, exist_ok=True)
        return p.resolve()

    @property
    def clinic_config_path(self) -> Path:
        p = Path(self.CLINIC_CONFIG_PATH)
        if not p.is_absolute():
            p = PROJECT_ROOT / p
        return p.resolve()

    @property
    def output_dir_path(self) -> Path:
        p = Path(self.OUTPUT_DIR)
        if not p.is_absolute():
            p = PROJECT_ROOT / p
        p.mkdir(parents=True, exist_ok=True)
        return p.resolve()

    @property
    def max_audio_bytes(self) -> int:
        return self.MAX_AUDIO_SIZE_MB * 1024 * 1024

    @property
    def has_deepgram_key(self) -> bool:
        return _is_real_key(self.DEEPGRAM_API_KEY)

    @property
    def has_groq_key(self) -> bool:
        return _is_real_key(self.GROQ_API_KEY)

    @property
    def has_openai_key(self) -> bool:
        return _is_real_key(self.OPENAI_API_KEY)

    def resolve_stt_provider(self) -> str:
        choice = self.STT_PROVIDER.strip().lower()
        if choice == "deepgram":
            return "deepgram" if self.has_deepgram_key else "none"
        if choice == "faster_whisper":
            return "faster_whisper"
        if choice == "none":
            return "none"
        # auto
        if self.has_deepgram_key:
            return "deepgram"
        try:
            import importlib.util
            if importlib.util.find_spec("faster_whisper") is not None:
                return "faster_whisper"
        except Exception:
            pass
        return "none"

    def resolve_llm_provider(self) -> str:
        choice = self.LLM_PROVIDER.strip().lower()
        if choice == "groq":
            return "groq" if self.has_groq_key else "rule_based"
        if choice == "openai":
            return "openai" if self.has_openai_key else "rule_based"
        if choice == "rule_based":
            return "rule_based"
        # auto
        if self.has_groq_key:
            return "groq"
        if self.has_openai_key:
            return "openai"
        return "rule_based"


def load_clinic_config(path: Path | None = None) -> Dict[str, Any]:
    """Load clinic metadata, doctors, services, FAQs, and emergency keywords."""
    cfg_path = path or settings.clinic_config_path
    if not cfg_path.exists():
        return {
            "clinic": {
                "name": "SmileCare Dental Clinic",
                "phone": "+91-9876543210",
                "emergency_phone": "+91-9876599999",
                "address": "102, Indiranagar 100ft Road, Bengaluru, Karnataka 560038",
            },
            "doctors": [],
            "services": [],
            "faqs": [],
            "emergency_keywords": [
                "severe bleeding",
                "unbearable pain",
                "breathing difficulty",
                "chest pain",
                "trauma",
                "knocked out tooth",
                "emergency",
            ],
        }
    with open(cfg_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def get_clinic_phone_digits(config: Dict[str, Any] | None = None) -> List[str]:
    """Return normalized 10-digit clinic phone numbers to prevent caller-phone confusion."""
    cfg = config if config is not None else clinic_config
    clinic = cfg.get("clinic", {})
    digits_list: List[str] = []
    for field in ("phone", "emergency_phone"):
        raw = str(clinic.get(field, ""))
        digits = "".join(ch for ch in raw if ch.isdigit())
        if len(digits) >= 10:
            digits_list.append(digits[-10:])
    return digits_list


settings = Settings()
clinic_config = load_clinic_config()
