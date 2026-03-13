"""
OpenKAAS Eval Configuration Module

Provides eval-specific configuration with fallback to openkaas SDK's config.
Only [eval] section is needed in openkaas_eval.toml - all other settings
fall back to openkaas SDK's configuration.
"""
from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from threading import RLock
from typing import Any, Dict, Optional

import toml


class EvalConfigError(Exception):
    """Configuration error for eval module."""
    pass


@dataclass(frozen=True)
class JudgeConfig:
    """Configuration for answer judging."""
    model: str
    api_key: str
    base_url: str
    timeout: int


@dataclass(frozen=True)
class AnalyzerConfig:
    """Configuration for error analysis."""
    model: str
    api_key: str
    base_url: str
    timeout: int


@dataclass(frozen=True)
class EvalSettings:
    """Eval-specific settings from [eval] section."""
    judge_model: str
    analyzer_model: str
    default_kb_id: str
    max_concurrent: int
    explore_depth: int


class EvalConfig:
    """
    Eval configuration with fallback to openkaas SDK's config.
    
    Singleton pattern matching openkaas SDK's Config class.
    Loads openkaas_eval.toml with ONLY [eval] section, then falls back
    to openkaas SDK's config for LLM/embedding/reranker settings.
    """
    _instance: Optional["EvalConfig"] = None
    _instance_lock = RLock()

    def __new__(cls, *args, **kwargs):
        with cls._instance_lock:
            if cls._instance is None:
                cls._instance = super().__new__(cls)
        return cls._instance

    def __init__(self):
        if getattr(self, "_initialized", False):
            return
        self._lock = RLock()
        self._loaded = False
        self._loaded_path: Optional[Path] = None
        self._config_data: Dict[str, Any] = {}
        self._openkaas_config = None  # Lazy-loaded openkaas SDK config
        self._initialized = True

    @property
    def loaded_path(self) -> Optional[Path]:
        return self._loaded_path

    def reload(
        self,
        config_path: str | os.PathLike[str] | None = None,
        *,
        force: bool = False,
    ) -> None:
        """Reload configuration from file."""
        with self._lock:
            if self._loaded and not force and config_path is None:
                return

            self._config_data, self._loaded_path = self._load_eval_config(config_path)
            self._loaded = True

    def _load_eval_config(
        self,
        explicit_path: str | os.PathLike[str] | None = None,
    ) -> tuple[Dict[str, Any], Optional[Path]]:
        """
        Load eval config with priority: explicit > cwd > package default.
        
        Returns:
            Tuple of (config_dict, resolved_path or None)
        """
        if explicit_path is not None:
            candidate = Path(explicit_path).expanduser().resolve()
            if not candidate.is_file():
                raise EvalConfigError(f"Configuration file not found: {candidate}")
            return self._read_toml(candidate), candidate

        # Try CWD openkaas_eval.toml
        cwd_config = Path("openkaas_eval.toml").resolve()
        if cwd_config.is_file():
            return self._read_toml(cwd_config), cwd_config

        # Try configs/openkaas_eval.toml relative to package
        try:
            from importlib.resources import files
            config_file = files("openkaas_eval").joinpath("../configs/openkaas_eval.toml")
            if config_file.is_file():
                content = config_file.read_text(encoding="utf-8")
                return toml.loads(content), Path(str(config_file))
        except Exception:
            pass

        return {}, None

    def _read_toml(self, path: Path) -> Dict[str, Any]:
        """Read and parse a TOML file."""
        try:
            with open(path, "rt", encoding="utf-8") as f:
                parsed = toml.load(f)
            if not isinstance(parsed, dict):
                raise EvalConfigError(f"Config root must be a TOML table: {path}")
            return parsed
        except EvalConfigError:
            raise
        except Exception as e:
            raise EvalConfigError(f"Failed to load config file: {path}: {e}") from e

    def _ensure_loaded(self) -> None:
        if not self._loaded:
            self.reload()

    def _get_openkaas_config(self):
        """Get openkaas SDK config singleton (lazy import to avoid circular deps)."""
        if self._openkaas_config is None:
            try:
                from openkaas.utils.config import config as openkaas_config
                self._openkaas_config = openkaas_config
            except ImportError:
                raise EvalConfigError(
                    "openkaas SDK not installed. Run: pip install openkaas"
                )
        return self._openkaas_config

    def get(self, key: str, default: Any = None) -> Any:
        """Get a config value with dot notation."""
        self._ensure_loaded()
        value: Any = self._config_data
        for segment in key.split("."):
            if not isinstance(value, dict) or segment not in value:
                return default
            value = value[segment]
        return value

    @staticmethod
    def _as_int(value: Any, default: int) -> int:
        try:
            return int(value)
        except (TypeError, ValueError):
            return default

    def _resolve_placeholder(self, value: str) -> str:
        """
        Resolve placeholder values like 'OPENKAAS_API_KEY' from environment.
        Matches openkaas SDK's placeholder pattern.
        """
        if not isinstance(value, str):
            return value
        # If value looks like an env var name (uppercase with underscores), try to resolve
        if value.isupper() and "_" in value:
            return os.environ.get(value, value)
        return value

    def _get_llm_base_url(self) -> str:
        """Get LLM base URL with fallback to openkaas SDK config."""
        # Check eval config first
        url = self.get("eval.llm_base_url")
        if url:
            return url
        # Fall back to openkaas SDK
        openkaas_config = self._get_openkaas_config()
        return openkaas_config.get_llm_config().base_url

    def _get_llm_api_key(self) -> str:
        """Get LLM API key with fallback to openkaas SDK config."""
        # Check eval config first
        key = self.get("eval.llm_api_key")
        if key:
            return self._resolve_placeholder(key)
        # Fall back to openkaas SDK (embedding.api_key is used as default)
        openkaas_config = self._get_openkaas_config()
        raw_key = openkaas_config.get_embedding_config().api_key
        return self._resolve_placeholder(raw_key)

    # --- Public config getters ---

    def get_eval_settings(self) -> EvalSettings:
        """Get eval-specific settings."""
        return EvalSettings(
            judge_model=self.get("eval.judge_model", "gpt-4o-2024-11-20"),
            analyzer_model=self.get("eval.analyzer_model", "gpt-4o-2024-11-20"),
            default_kb_id=self.get("eval.default_kb_id", "default"),
            max_concurrent=self._as_int(self.get("eval.max_concurrent", 5), 5),
            explore_depth=self._as_int(self.get("eval.explore_depth", 2), 2),
        )

    def get_judge_config(self) -> JudgeConfig:
        """Get judge configuration with fallback to openkaas SDK."""
        settings = self.get_eval_settings()
        return JudgeConfig(
            model=settings.judge_model,
            api_key=self._get_llm_api_key(),
            base_url=self._get_llm_base_url(),
            timeout=self._as_int(self.get("eval.judge_timeout", 60), 60),
        )

    def get_analyzer_config(self) -> AnalyzerConfig:
        """Get analyzer configuration with fallback to openkaas SDK."""
        settings = self.get_eval_settings()
        return AnalyzerConfig(
            model=settings.analyzer_model,
            api_key=self._get_llm_api_key(),
            base_url=self._get_llm_base_url(),
            timeout=self._as_int(self.get("eval.analyzer_timeout", 60), 60),
        )

    def get_openkaas_sdk_config(self):
        """Get the underlying openkaas SDK config singleton."""
        return self._get_openkaas_config()


# Singleton instance - matches openkaas SDK pattern
eval_config = EvalConfig()
