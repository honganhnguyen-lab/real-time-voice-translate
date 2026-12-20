"""Runtime settings, overridable with VT_* environment variables."""
import os
from dataclasses import dataclass


def _env(name: str, default: str) -> str:
    return os.environ.get(name, default)


# Languages supported end to end. Whisper code -> NLLB-200 code.
LANGUAGES = {
    "en": "eng_Latn",
    "vi": "vie_Latn",
    "ko": "kor_Hang",
    "ja": "jpn_Jpan",
}

SAMPLE_RATE = 16000


@dataclass(frozen=True)
class Settings:
    host: str = _env("VT_HOST", "127.0.0.1")
    port: int = int(_env("VT_PORT", "8765"))

    # ASR
    asr_backend: str = _env("VT_ASR_BACKEND", "auto")  # auto | whisperkit | mlx | faster
    faster_model: str = _env("VT_FASTER_MODEL", "large-v3-turbo")
    mlx_model: str = _env("VT_MLX_MODEL", "mlx-community/whisper-large-v3-turbo")
    # WhisperKit runs Whisper on the Apple Neural Engine (~1.35x faster than mlx on an M4).
    whisperkit_model: str = _env("VT_WHISPERKIT_MODEL", "large-v3-v20240930_turbo")
    whisperkit_port: int = int(_env("VT_WHISPERKIT_PORT", "50060"))
    beam_size: int = int(_env("VT_BEAM_SIZE", "5"))
    use_prompt: bool = _env("VT_USE_PROMPT", "1") == "1"

    # Translation
    mt_model: str = _env("VT_MT_MODEL", "facebook/nllb-200-distilled-1.3B")
    mt_backend: str = _env("VT_MT_BACKEND", "auto")  # auto | llm | ct2 | torch
    # Context-aware translator (keeps mom/son/grandma/oppa/senpai...). Used by the llm backend.
    llm_model: str = _env("VT_LLM_MODEL", "mlx-community/Qwen3-4B-Instruct-2507-4bit")
    mt_ct2_dir: str = _env("VT_MT_CT2_DIR", "")  # default: server/models/<model>-ct2-int8
    mt_threads: int = int(_env("VT_MT_THREADS", "4"))
    mt_device: str = _env("VT_MT_DEVICE", "auto")  # torch backend only: auto | cuda | mps | cpu
    # Beam size for finished sentences. 1 = same as the live line, so the final translation comes straight
    # from the cache: no extra wait and no second word swap on screen. 4 is slightly better but slower.
    mt_beams: int = int(_env("VT_MT_BEAMS", "1"))
    # Translate ko/ja -> vi via English instead of directly (sometimes better for NLLB).
    pivot_via_english: bool = _env("VT_PIVOT", "0") == "1"
    # Also translate the in-progress (grey) line, with greedy decoding for speed.
    translate_partials: bool = _env("VT_TRANSLATE_PARTIALS", "1") == "1"
    partial_beams: int = int(_env("VT_PARTIAL_BEAMS", "1"))

    # Streaming / segmentation (seconds)
    step: float = float(_env("VT_STEP", "0.5"))
    endpoint_silence: float = float(_env("VT_ENDPOINT_SILENCE", "0.6"))
    commit_guard: float = float(_env("VT_COMMIT_GUARD", "0.8"))
    max_buffer: float = float(_env("VT_MAX_BUFFER", "10.0"))
    silence_rms: float = float(_env("VT_SILENCE_RMS", "0.004"))
    # Auto-detect mode: re-check the spoken language this often instead of every pass.
    lang_recheck: float = float(_env("VT_LANG_RECHECK", "30"))


settings = Settings()
