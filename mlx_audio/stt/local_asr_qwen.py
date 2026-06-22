"""Hermes-friendly local Qwen ASR command.

The public contract is intentionally narrow: stdout is transcript-only. Any
diagnostics must go to stderr so command-based agents do not ingest logs as
user speech.
"""

from __future__ import annotations

import argparse
import contextlib
import json
import os
import shutil
import socket
import subprocess
import sys
import time
import uuid
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Mapping, Protocol, Sequence

import numpy as np

from mlx_audio.stt.local_asr_qwen_postprocess import (
    LLMPostprocessor,
    PostprocessConfig,
    postprocess_input_format,
)

DEFAULT_MODEL_REPO = "mlx-community/Qwen3-ASR-0.6B-8bit"
DEFAULT_LOCAL_MODEL = Path("models/Qwen3-ASR-0.6B-8bit")
DEFAULT_ARCHIVE_DIR = Path("~/.local/share/local-asr-qwen/runs").expanduser()
DEFAULT_RUNTIME_DIR = Path("~/Library/Application Support/local-asr-qwen").expanduser()
DEFAULT_SOCKET_PATH = DEFAULT_RUNTIME_DIR / "local-asr-qwen.sock"
DEFAULT_PID_FILE = DEFAULT_RUNTIME_DIR / "local-asr-qwen.pid"
DEFAULT_LOG_FILE = Path("~/Library/Logs/local-asr-qwen/daemon.log").expanduser()
DEFAULT_CONFIG_PATH = Path("~/.config/local-asr-qwen/config.json").expanduser()
DEFAULT_HOTWORDS_PATH = Path("~/.config/local-asr-qwen/hotwords.txt").expanduser()
MODEL_ENV = "LOCAL_ASR_QWEN_MODEL"


LANGUAGE_ALIASES: Mapping[str, str] = {
    "zh": "Chinese",
    "zh-cn": "Chinese",
    "zh_cn": "Chinese",
    "cn": "Chinese",
    "chinese": "Chinese",
    "中文": "Chinese",
    "en": "English",
    "en-us": "English",
    "en_us": "English",
    "english": "English",
    "ja": "Japanese",
    "jp": "Japanese",
    "japanese": "Japanese",
    "ko": "Korean",
    "kr": "Korean",
    "korean": "Korean",
    "yue": "Cantonese",
    "cantonese": "Cantonese",
    "de": "German",
    "german": "German",
    "es": "Spanish",
    "spanish": "Spanish",
    "fr": "French",
    "french": "French",
    "it": "Italian",
    "italian": "Italian",
    "pt": "Portuguese",
    "portuguese": "Portuguese",
    "ru": "Russian",
    "russian": "Russian",
}


@dataclass(frozen=True)
class DaemonRuntimeConfig:
    socket_path: Path = DEFAULT_SOCKET_PATH
    pid_file: Path = DEFAULT_PID_FILE
    log_file: Path = DEFAULT_LOG_FILE
    archive_dir: Path = DEFAULT_ARCHIVE_DIR


@dataclass(frozen=True)
class ASRRuntimeConfig:
    model: str = ""
    language: str | None = None
    chunk_seconds: float = 30.0
    chunk_overlap_seconds: float = 2.0
    prefill_step_size: int = 2048


@dataclass(frozen=True)
class LocalASRConfig:
    daemon: DaemonRuntimeConfig
    asr: ASRRuntimeConfig
    postprocess: PostprocessConfig


@dataclass(frozen=True)
class AudioData:
    samples: np.ndarray
    sample_rate: int
    channels: int

    @property
    def duration_sec(self) -> float:
        if self.sample_rate <= 0:
            return 0.0
        return float(len(self.samples) / self.sample_rate)


@dataclass(frozen=True)
class AudioMetadata:
    duration_sec: float
    sample_rate: int
    channels: int


@dataclass(frozen=True)
class AudioChunk:
    index: int
    start_sec: float
    end_sec: float
    samples: np.ndarray
    sample_rate: int


@dataclass(frozen=True)
class ASRRequest:
    chunk: AudioChunk
    model: str
    language: str | None
    max_tokens: int
    prefill_step_size: int


@dataclass(frozen=True)
class ASRResult:
    text: str
    prompt_tokens: int | None = None
    generation_tokens: int | None = None
    total_time: float | None = None


@dataclass(frozen=True)
class ChunkTranscript:
    index: int
    start_sec: float
    end_sec: float
    text: str
    status: str = "success"
    timing: Mapping[str, float] = field(default_factory=dict)
    prompt_tokens: int | None = None
    generation_tokens: int | None = None


@dataclass(frozen=True)
class MergedTranscript:
    text: str
    strategy: str
    chunks: Sequence[ChunkTranscript]


@dataclass(frozen=True)
class PostprocessContext:
    """Context available to future transcript postprocessors."""

    language: str | None
    input_path: Path
    model: str
    chunks: Sequence[ChunkTranscript] = field(default_factory=tuple)
    metadata: Mapping[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class PostprocessResult:
    text: str
    enabled: bool
    status: str
    fallback: str | None = None
    requested: bool = False
    metadata: Mapping[str, Any] = field(default_factory=dict)
    elapsed_sec: float = 0.0


class ASRRunner(Protocol):
    def transcribe(self, request: ASRRequest) -> ASRResult:
        """Transcribe a single audio chunk."""


class Postprocessor(Protocol):
    def process(self, text: str, context: PostprocessContext) -> str:
        """Return postprocessed transcript text."""


class AudioLoader(Protocol):
    def load(self, path: Path) -> AudioData:
        """Load complete-file audio into memory."""


class AudioSegmenter(Protocol):
    def segment(
        self,
        audio: AudioData,
        *,
        chunk_seconds: float,
        chunk_overlap_seconds: float,
        no_chunk: bool,
    ) -> list[AudioChunk]:
        """Split complete-file audio into ordered chunks."""


class TranscriptMerger(Protocol):
    strategy: str

    def merge(self, chunks: Sequence[ChunkTranscript]) -> MergedTranscript:
        """Merge chunk transcripts into ASR text."""


class NoOpPostprocessor:
    def process(self, text: str, context: PostprocessContext) -> str:
        del context
        return text


class MLXAudioLoader:
    def load(self, path: Path) -> AudioData:
        from mlx_audio.stt.utils import SAMPLE_RATE, load_audio

        # Qwen ASR path expects 16 kHz mono; use the same loader as STT models.
        audio = np.array(load_audio(str(path), sr=SAMPLE_RATE), dtype=np.float32)
        return AudioData(samples=audio, sample_rate=SAMPLE_RATE, channels=1)


class FixedWindowAudioSegmenter:
    def segment(
        self,
        audio: AudioData,
        *,
        chunk_seconds: float,
        chunk_overlap_seconds: float,
        no_chunk: bool,
    ) -> list[AudioChunk]:
        validate_chunk_settings(chunk_seconds, chunk_overlap_seconds)
        if len(audio.samples) == 0:
            return [
                AudioChunk(
                    index=0,
                    start_sec=0.0,
                    end_sec=0.0,
                    samples=audio.samples,
                    sample_rate=audio.sample_rate,
                )
            ]

        if no_chunk or audio.duration_sec <= chunk_seconds:
            return [
                AudioChunk(
                    index=0,
                    start_sec=0.0,
                    end_sec=audio.duration_sec,
                    samples=audio.samples,
                    sample_rate=audio.sample_rate,
                )
            ]

        chunk_samples = int(round(chunk_seconds * audio.sample_rate))
        overlap_samples = int(round(chunk_overlap_seconds * audio.sample_rate))
        step_samples = chunk_samples - overlap_samples

        chunks = []
        start = 0
        index = 0
        total = len(audio.samples)
        while start < total:
            end = min(start + chunk_samples, total)
            chunks.append(
                AudioChunk(
                    index=index,
                    start_sec=start / audio.sample_rate,
                    end_sec=end / audio.sample_rate,
                    samples=audio.samples[start:end],
                    sample_rate=audio.sample_rate,
                )
            )
            if end >= total:
                break
            start += step_samples
            index += 1
        return chunks


class QwenASRRunner:
    def __init__(self):
        self._models: dict[str, Any] = {}

    def transcribe(self, request: ASRRequest) -> ASRResult:
        model = self._load_model(request.model)
        start = time.perf_counter()
        result = model.generate(
            request.chunk.samples,
            language=request.language,
            max_tokens=request.max_tokens,
            chunk_duration=1200.0,
            prefill_step_size=request.prefill_step_size,
            verbose=False,
        )
        elapsed = time.perf_counter() - start
        return ASRResult(
            text=getattr(result, "text", str(result)).strip(),
            prompt_tokens=getattr(result, "prompt_tokens", None),
            generation_tokens=getattr(result, "generation_tokens", None),
            total_time=getattr(result, "total_time", elapsed),
        )

    def _load_model(self, model_path: str):
        if model_path not in self._models:
            from mlx_audio.stt.utils import load_model

            self._models[model_path] = load_model(model_path)
        return self._models[model_path]


class SequentialSegmentTranscriber:
    def __init__(self, asr_runner: ASRRunner):
        self.asr_runner = asr_runner

    def transcribe(
        self,
        chunks: Sequence[AudioChunk],
        *,
        model: str,
        language: str | None,
        max_tokens: int,
        prefill_step_size: int,
    ) -> list[ChunkTranscript]:
        transcripts = []
        for chunk in chunks:
            start = time.perf_counter()
            try:
                result = self.asr_runner.transcribe(
                    ASRRequest(
                        chunk=chunk,
                        model=model,
                        language=language,
                        max_tokens=max_tokens,
                        prefill_step_size=prefill_step_size,
                    )
                )
            except Exception as exc:
                raise RuntimeError(f"chunk {chunk.index} failed: {exc}") from exc
            elapsed = time.perf_counter() - start
            asr_sec = result.total_time if result.total_time is not None else elapsed
            transcripts.append(
                ChunkTranscript(
                    index=chunk.index,
                    start_sec=chunk.start_sec,
                    end_sec=chunk.end_sec,
                    text=result.text.strip(),
                    timing={"asr_sec": asr_sec},
                    prompt_tokens=result.prompt_tokens,
                    generation_tokens=result.generation_tokens,
                )
            )
        return transcripts


class NewlineTranscriptMerger:
    strategy = "newline"

    def merge(self, chunks: Sequence[ChunkTranscript]) -> MergedTranscript:
        ordered = sorted(chunks, key=lambda chunk: chunk.index)
        text = "\n\n".join(
            chunk.text.strip() for chunk in ordered if chunk.text.strip()
        )
        return MergedTranscript(
            text=text.strip(), strategy=self.strategy, chunks=ordered
        )


@dataclass(frozen=True)
class TranscribeOptions:
    input_path: Path
    output_path: Path | None
    model: str
    language_requested: str | None
    language: str | None
    postprocess_enabled: bool
    max_tokens: int
    chunk_seconds: float
    chunk_overlap_seconds: float
    no_chunk: bool
    archive_dir: Path
    archive_audio: str
    prefill_step_size: int
    verbose: bool = False


@dataclass(frozen=True)
class RoundResult:
    asr_text: str
    final_text: str
    chunks: Sequence[ChunkTranscript]
    merge_strategy: str
    postprocess: PostprocessResult
    audio_metadata: AudioMetadata
    timing: Mapping[str, float]


@dataclass(frozen=True)
class Dependencies:
    asr_runner: ASRRunner = field(default_factory=QwenASRRunner)
    audio_loader: AudioLoader = field(default_factory=MLXAudioLoader)
    audio_segmenter: AudioSegmenter = field(default_factory=FixedWindowAudioSegmenter)
    transcript_merger: TranscriptMerger = field(default_factory=NewlineTranscriptMerger)
    postprocessor: Postprocessor = field(default_factory=NoOpPostprocessor)
    now: Callable[[], datetime] = field(default_factory=lambda: datetime.now)
    new_id: Callable[[], str] = field(
        default_factory=lambda: lambda: uuid.uuid4().hex[:6]
    )
    audio_metadata_reader: Callable[[Path], AudioMetadata] | None = None

    def __post_init__(self):
        if self.audio_metadata_reader is None:
            object.__setattr__(self, "audio_metadata_reader", read_audio_metadata)


def default_model() -> str:
    """Choose a local model when launched from this repo, otherwise HF repo."""

    if MODEL_ENV in os.environ:
        return os.environ[MODEL_ENV]
    if DEFAULT_LOCAL_MODEL.exists():
        return str(DEFAULT_LOCAL_MODEL)
    return DEFAULT_MODEL_REPO


def load_local_asr_config(path: Path | None) -> LocalASRConfig:
    """Load daemon-side JSON config, using built-in defaults when missing."""

    payload: Mapping[str, Any] = {}
    if path and path.expanduser().exists():
        payload = json.loads(path.expanduser().read_text(encoding="utf-8"))

    daemon_payload = payload.get("daemon", {}) if isinstance(payload, dict) else {}
    asr_payload = payload.get("asr", {}) if isinstance(payload, dict) else {}
    postprocess_payload = (
        payload.get("postprocess", {}) if isinstance(payload, dict) else {}
    )

    daemon = DaemonRuntimeConfig(
        socket_path=_config_path(
            daemon_payload.get("socket_path"), DEFAULT_SOCKET_PATH
        ),
        pid_file=_config_path(daemon_payload.get("pid_file"), DEFAULT_PID_FILE),
        log_file=_config_path(daemon_payload.get("log_file"), DEFAULT_LOG_FILE),
        archive_dir=_config_path(
            daemon_payload.get("archive_dir"), DEFAULT_ARCHIVE_DIR
        ),
    )
    asr = ASRRuntimeConfig(
        model=str(asr_payload.get("model") or default_model()),
        language=(
            str(asr_payload.get("language"))
            if asr_payload.get("language") is not None
            else None
        ),
        chunk_seconds=float(asr_payload.get("chunk_seconds", 30.0)),
        chunk_overlap_seconds=float(asr_payload.get("chunk_overlap_seconds", 2.0)),
        prefill_step_size=int(asr_payload.get("prefill_step_size", 2048)),
    )
    return LocalASRConfig(
        daemon=daemon,
        asr=asr,
        postprocess=PostprocessConfig.from_mapping(postprocess_payload),
    )


def _config_path(value: Any, default: Path) -> Path:
    if value is None or str(value).strip() == "":
        return default
    return Path(str(value)).expanduser()


def sample_config_payload(hotwords_path: Path) -> dict[str, Any]:
    return {
        "daemon": {
            "socket_path": str(DEFAULT_SOCKET_PATH),
            "archive_dir": str(DEFAULT_ARCHIVE_DIR),
        },
        "asr": {
            "model": default_model(),
            "language": None,
            "chunk_seconds": 30,
            "chunk_overlap_seconds": 2,
            "prefill_step_size": 2048,
        },
        "postprocess": {
            "enabled": False,
            "provider": "ollama",
            "base_url": "http://127.0.0.1:11434/api/chat",
            "model": "qwen3.5:4b",
            "api_key": "",
            "temperature": 0.3,
            "thinking_enabled": False,
            "num_ctx": 8192,
            "timeout_seconds": 30,
            "hotwords_path": str(hotwords_path),
        },
    }


def init_config_files(config_path: Path, hotwords_path: Path) -> None:
    config_path = config_path.expanduser()
    hotwords_path = hotwords_path.expanduser()
    config_path.parent.mkdir(parents=True, exist_ok=True)
    hotwords_path.parent.mkdir(parents=True, exist_ok=True)
    if not config_path.exists():
        write_json(config_path, sample_config_payload(hotwords_path))
        print(f"[local-asr-qwen] created config {config_path}", file=sys.stderr)
    else:
        print(f"[local-asr-qwen] config exists {config_path}", file=sys.stderr)
    if not hotwords_path.exists():
        hotwords_path.write_text(
            "# One hotword per line.\n"
            "Hermes Agent\n"
            "local-asr-qwen\n"
            "Qwen3-ASR\n"
            "MLX Audio\n",
            encoding="utf-8",
        )
        print(f"[local-asr-qwen] created hotwords {hotwords_path}", file=sys.stderr)
    else:
        print(f"[local-asr-qwen] hotwords exists {hotwords_path}", file=sys.stderr)


def normalize_language(language: str | None) -> str | None:
    """Map Hermes-style short language tags to Qwen language names."""

    if language is None:
        return None
    normalized = language.strip()
    if not normalized or normalized.lower() in {"auto", "none", "null"}:
        return None
    return LANGUAGE_ALIASES.get(normalized.lower(), normalized)


def validate_chunk_settings(chunk_seconds: float, chunk_overlap_seconds: float) -> None:
    if chunk_seconds <= 0:
        raise ValueError("--chunk-seconds must be greater than 0")
    if chunk_overlap_seconds < 0:
        raise ValueError("--chunk-overlap-seconds must be greater than or equal to 0")
    if chunk_overlap_seconds >= chunk_seconds:
        raise ValueError("--chunk-overlap-seconds must be smaller than --chunk-seconds")


def read_audio_metadata(path: Path) -> AudioMetadata:
    from mlx_audio.audio_io import read as audio_read

    audio, sample_rate = audio_read(path, always_2d=True)
    channels = int(audio.shape[1]) if getattr(audio, "ndim", 1) > 1 else 1
    duration_sec = float(audio.shape[0] / sample_rate) if sample_rate else 0.0
    return AudioMetadata(
        duration_sec=duration_sec,
        sample_rate=int(sample_rate),
        channels=channels,
    )


def run_pipeline(options: TranscribeOptions, deps: Dependencies) -> RoundResult:
    validate_chunk_settings(options.chunk_seconds, options.chunk_overlap_seconds)
    total_start = time.perf_counter()

    load_start = time.perf_counter()
    audio = deps.audio_loader.load(options.input_path)
    load_sec = time.perf_counter() - load_start

    chunks = deps.audio_segmenter.segment(
        audio,
        chunk_seconds=options.chunk_seconds,
        chunk_overlap_seconds=options.chunk_overlap_seconds,
        no_chunk=options.no_chunk,
    )

    transcribe_start = time.perf_counter()
    segment_transcriber = SequentialSegmentTranscriber(deps.asr_runner)
    chunk_transcripts = segment_transcriber.transcribe(
        chunks,
        model=options.model,
        language=options.language,
        max_tokens=options.max_tokens,
        prefill_step_size=options.prefill_step_size,
    )
    asr_sec = time.perf_counter() - transcribe_start

    merged = deps.transcript_merger.merge(chunk_transcripts)
    postprocess = apply_postprocess(
        merged.text,
        options=options,
        deps=deps,
        chunks=merged.chunks,
    )

    audio_metadata_reader = deps.audio_metadata_reader
    assert audio_metadata_reader is not None
    audio_metadata = audio_metadata_reader(options.input_path)

    total_sec = time.perf_counter() - total_start
    return RoundResult(
        asr_text=merged.text,
        final_text=postprocess.text,
        chunks=merged.chunks,
        merge_strategy=merged.strategy,
        postprocess=postprocess,
        audio_metadata=audio_metadata,
        timing={
            "total_sec": total_sec,
            "load_sec": load_sec,
            "asr_sec": asr_sec,
            "postprocess_sec": postprocess.elapsed_sec,
        },
    )


def apply_postprocess(
    text: str,
    *,
    options: TranscribeOptions,
    deps: Dependencies,
    chunks: Sequence[ChunkTranscript],
) -> PostprocessResult:
    if not options.postprocess_enabled:
        return PostprocessResult(
            text=text.strip(),
            enabled=False,
            status="skipped",
            fallback=None,
            requested=False,
        )

    start = time.perf_counter()
    metadata = {
        **postprocessor_metadata(deps.postprocessor),
        "input_format": postprocess_input_format(chunks),
    }
    context = PostprocessContext(
        language=options.language,
        input_path=options.input_path,
        model=options.model,
        chunks=chunks,
        metadata={"language_requested": options.language_requested},
    )
    try:
        with contextlib.redirect_stdout(sys.stderr):
            final_text = deps.postprocessor.process(text, context).strip()
        return PostprocessResult(
            text=final_text,
            enabled=True,
            status="success",
            fallback=None,
            requested=True,
            metadata=metadata,
            elapsed_sec=time.perf_counter() - start,
        )
    except Exception as exc:
        print(
            f"[local-asr-qwen] postprocess failed; falling back to raw ASR text: {exc}",
            file=sys.stderr,
        )
        return PostprocessResult(
            text=text.strip(),
            enabled=True,
            status="failed",
            fallback="asr_text",
            requested=True,
            metadata=metadata,
            elapsed_sec=time.perf_counter() - start,
        )


def postprocessor_metadata(postprocessor: Postprocessor) -> Mapping[str, Any]:
    metadata_fn = getattr(postprocessor, "metadata", None)
    if not callable(metadata_fn):
        return {}
    metadata = metadata_fn()
    if not isinstance(metadata, Mapping):
        return {}
    return {
        str(key): value
        for key, value in metadata.items()
        if "key" not in str(key).lower()
    }


def write_transcript(text: str, output_path: Path | None) -> None:
    """Write transcript to a file or stdout according to the CLI contract."""

    if output_path is None:
        print(text)
        return

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(text, encoding="utf-8")


def write_round_archive(
    *,
    options: TranscribeOptions,
    result: RoundResult,
    now: datetime,
    round_id_suffix: str,
) -> Path:
    round_id = f"{now:%Y%m%d-%H%M%S}-{round_id_suffix}"
    run_dir = options.archive_dir / f"{now:%Y}" / f"{now:%m}" / f"{now:%d}" / round_id
    run_dir.mkdir(parents=True, exist_ok=False)

    archived_audio = copy_archive_audio(options.input_path, run_dir)
    (run_dir / "asr.txt").write_text(result.asr_text, encoding="utf-8")
    (run_dir / "final.txt").write_text(result.final_text, encoding="utf-8")
    write_json(run_dir / "chunks.json", chunks_payload(result.chunks))
    write_json(
        run_dir / "metadata.json",
        metadata_payload(
            options=options,
            result=result,
            now=now,
            round_id=round_id,
            archived_audio=archived_audio,
        ),
    )
    return run_dir


def copy_archive_audio(input_path: Path, run_dir: Path) -> str:
    destination = run_dir / input_path.name
    if destination.exists():
        destination = run_dir / f"input{input_path.suffix or '.audio'}"
    shutil.copy2(input_path, destination)
    return destination.name


def chunks_payload(chunks: Sequence[ChunkTranscript]) -> list[dict[str, Any]]:
    return [
        {
            "index": chunk.index,
            "start_sec": chunk.start_sec,
            "end_sec": chunk.end_sec,
            "text": chunk.text,
            "status": chunk.status,
            "timing": dict(chunk.timing),
            "prompt_tokens": chunk.prompt_tokens,
            "generation_tokens": chunk.generation_tokens,
        }
        for chunk in sorted(chunks, key=lambda item: item.index)
    ]


def metadata_payload(
    *,
    options: TranscribeOptions,
    result: RoundResult,
    now: datetime,
    round_id: str,
    archived_audio: str,
) -> dict[str, Any]:
    return {
        "id": round_id,
        "created_at": now.isoformat(),
        "input_path": str(options.input_path.resolve()),
        "archived_audio": archived_audio,
        "audio_duration_sec": result.audio_metadata.duration_sec,
        "sample_rate": result.audio_metadata.sample_rate,
        "channels": result.audio_metadata.channels,
        "language_requested": options.language_requested,
        "language_normalized": options.language,
        "model": options.model,
        "chunk_count": len(result.chunks),
        "merge_strategy": result.merge_strategy,
        "asr_text": result.asr_text,
        "final_text": result.final_text,
        "postprocess_enabled": result.postprocess.enabled,
        "postprocess": {
            "enabled": result.postprocess.enabled,
            "requested": result.postprocess.requested,
            "status": result.postprocess.status,
            "fallback": result.postprocess.fallback,
            **dict(result.postprocess.metadata),
        },
        "timing": dict(result.timing),
    }


def write_json(path: Path, payload: Any) -> None:
    path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )


def send_daemon_request(
    socket_path: Path, payload: Mapping[str, Any]
) -> dict[str, Any]:
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as client:
        client.connect(str(socket_path))
        data = json.dumps(payload, ensure_ascii=False).encode("utf-8") + b"\n"
        client.sendall(data)
        chunks = []
        while True:
            chunk = client.recv(65536)
            if not chunk:
                break
            chunks.append(chunk)
            if b"\n" in chunk:
                break
    raw = b"".join(chunks).splitlines()[0]
    response = json.loads(raw.decode("utf-8"))
    if not response.get("ok"):
        raise RuntimeError(response.get("error") or "daemon request failed")
    return response


def transcribe_via_daemon(options: TranscribeOptions, socket_path: Path) -> str:
    response = send_daemon_request(
        socket_path,
        {
            "action": "transcribe",
            "input": str(options.input_path),
            "language": options.language_requested,
            "model": options.model,
            "postprocess": options.postprocess_enabled,
            "max_tokens": options.max_tokens,
            "chunk_seconds": options.chunk_seconds,
            "chunk_overlap_seconds": options.chunk_overlap_seconds,
            "no_chunk": options.no_chunk,
            "archive_dir": str(options.archive_dir),
            "archive_audio": options.archive_audio,
            "prefill_step_size": options.prefill_step_size,
        },
    )
    return str(response.get("text", ""))


class LocalASRDaemon:
    def __init__(
        self,
        *,
        socket_path: Path,
        pid_file: Path,
        model: str,
        archive_dir: Path,
        deps: Dependencies | None = None,
        postprocess_capability_enabled: bool = False,
        asr_config: ASRRuntimeConfig | None = None,
    ):
        self.socket_path = socket_path
        self.pid_file = pid_file
        self.model = model
        self.archive_dir = archive_dir
        self.deps = deps or Dependencies()
        self.postprocess_capability_enabled = postprocess_capability_enabled
        self.asr_config = asr_config or ASRRuntimeConfig(model=model)
        self._running = True

    def serve_forever(self) -> int:
        self.socket_path.parent.mkdir(parents=True, exist_ok=True)
        self.pid_file.parent.mkdir(parents=True, exist_ok=True)
        if self.socket_path.exists():
            self.socket_path.unlink()

        with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as server:
            server.bind(str(self.socket_path))
            server.listen(8)
            server.settimeout(0.5)
            self.pid_file.write_text(str(os.getpid()), encoding="utf-8")
            try:
                while self._running:
                    try:
                        conn, _ = server.accept()
                    except TimeoutError:
                        continue
                    with conn:
                        self._handle_connection(conn)
            finally:
                with contextlib.suppress(FileNotFoundError):
                    self.socket_path.unlink()
                with contextlib.suppress(FileNotFoundError):
                    self.pid_file.unlink()
        return 0

    def _handle_connection(self, conn: socket.socket) -> None:
        request = self._read_request(conn)
        try:
            response = self._dispatch(request)
        except Exception as exc:
            response = {"ok": False, "error": str(exc)}
        payload = json.dumps(response, ensure_ascii=False).encode("utf-8") + b"\n"
        with contextlib.suppress(BrokenPipeError, ConnectionResetError):
            conn.sendall(payload)

    def _read_request(self, conn: socket.socket) -> dict[str, Any]:
        chunks = []
        while True:
            chunk = conn.recv(65536)
            if not chunk:
                break
            chunks.append(chunk)
            if b"\n" in chunk:
                break
        if not chunks:
            return {}
        raw = b"".join(chunks).splitlines()[0]
        return json.loads(raw.decode("utf-8"))

    def _dispatch(self, request: Mapping[str, Any]) -> dict[str, Any]:
        action = request.get("action")
        if action == "status":
            return {
                "ok": True,
                "status": "running",
                "pid": os.getpid(),
                "model": self.model,
            }
        if action == "shutdown":
            self._running = False
            return {"ok": True, "status": "stopping", "pid": os.getpid()}
        if action == "transcribe":
            return self._transcribe(request)
        return {"ok": False, "error": f"unknown action: {action!r}"}

    def _transcribe(self, request: Mapping[str, Any]) -> dict[str, Any]:
        if (
            bool(request.get("postprocess", False))
            and not self.postprocess_capability_enabled
        ):
            return {
                "ok": False,
                "error": "postprocess requested but daemon config has postprocess.enabled=false",
            }
        options = options_from_daemon_request(
            request,
            default_model=self.model,
            default_archive_dir=self.archive_dir,
            default_asr_config=self.asr_config,
        )
        with contextlib.redirect_stdout(sys.stderr):
            result = run_pipeline(options, self.deps)
        archive_path = write_round_archive(
            options=options,
            result=result,
            now=self.deps.now(),
            round_id_suffix=self.deps.new_id(),
        )
        return {
            "ok": True,
            "text": result.final_text,
            "archive_path": str(archive_path),
            "chunk_count": len(result.chunks),
            "merge_strategy": result.merge_strategy,
        }


def options_from_daemon_request(
    request: Mapping[str, Any],
    *,
    default_model: str,
    default_archive_dir: Path,
    default_asr_config: ASRRuntimeConfig | None = None,
) -> TranscribeOptions:
    defaults = default_asr_config or ASRRuntimeConfig(model=default_model)
    language_requested = request.get("language")
    if language_requested is None:
        language_requested = defaults.language
    return TranscribeOptions(
        input_path=Path(str(request["input"])),
        output_path=None,
        model=str(request.get("model") or defaults.model or default_model),
        language_requested=str(language_requested) if language_requested else None,
        language=(
            normalize_language(str(language_requested)) if language_requested else None
        ),
        postprocess_enabled=bool(request.get("postprocess", False)),
        max_tokens=int(request.get("max_tokens", 1024)),
        chunk_seconds=float(request.get("chunk_seconds", defaults.chunk_seconds)),
        chunk_overlap_seconds=float(
            request.get("chunk_overlap_seconds", defaults.chunk_overlap_seconds)
        ),
        no_chunk=bool(request.get("no_chunk", False)),
        archive_dir=Path(
            str(request.get("archive_dir") or default_archive_dir)
        ).expanduser(),
        archive_audio=str(request.get("archive_audio") or "copy"),
        prefill_step_size=int(
            request.get("prefill_step_size", defaults.prefill_step_size)
        ),
        verbose=False,
    )


def daemon_status(socket_path: Path) -> dict[str, Any] | None:
    try:
        return send_daemon_request(socket_path, {"action": "status"})
    except Exception:
        return None


def start_daemon_background(
    *,
    socket_path: Path,
    pid_file: Path,
    log_file: Path,
    model: str,
    archive_dir: Path,
    config_path: Path | None,
) -> int:
    if daemon_status(socket_path):
        print("[local-asr-qwen] daemon already running", file=sys.stderr)
        return 0

    log_file.parent.mkdir(parents=True, exist_ok=True)
    command = [
        sys.executable,
        "-m",
        "mlx_audio.stt.local_asr_qwen",
        "daemon",
        "serve",
        "--socket-path",
        str(socket_path),
        "--pid-file",
        str(pid_file),
        "--model",
        model,
        "--archive-dir",
        str(archive_dir),
    ]
    if config_path is not None:
        command.extend(["--config", str(config_path)])
    with log_file.open("ab") as log:
        subprocess.Popen(
            command,
            stdin=subprocess.DEVNULL,
            stdout=log,
            stderr=log,
            start_new_session=True,
        )

    deadline = time.time() + 30
    while time.time() < deadline:
        status = daemon_status(socket_path)
        if status:
            print(
                f"[local-asr-qwen] daemon started pid={status.get('pid')}",
                file=sys.stderr,
            )
            return 0
        time.sleep(0.2)
    print("[local-asr-qwen] daemon did not become ready", file=sys.stderr)
    return 1


def deps_for_config(
    config: LocalASRConfig, deps: Dependencies | None = None
) -> Dependencies:
    if deps is not None:
        return deps
    postprocessor: Postprocessor = NoOpPostprocessor()
    if config.postprocess.enabled:
        postprocessor = LLMPostprocessor(config.postprocess)
    return Dependencies(postprocessor=postprocessor)


def stop_daemon(socket_path: Path) -> int:
    try:
        response = send_daemon_request(socket_path, {"action": "shutdown"})
    except Exception as exc:
        print(f"[local-asr-qwen] daemon is not running: {exc}", file=sys.stderr)
        return 1
    print(f"[local-asr-qwen] daemon {response.get('status')}", file=sys.stderr)
    return 0


def install_shim(path: Path, socket_path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(shim_script(socket_path), encoding="utf-8")
    path.chmod(0o755)


def shim_script(socket_path: Path) -> str:
    return f"""#!/usr/bin/env python3
import argparse
import json
import socket
import sys

SOCKET_PATH = {str(socket_path)!r}


def request(payload):
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as client:
        client.connect(SOCKET_PATH)
        client.sendall(json.dumps(payload, ensure_ascii=False).encode("utf-8") + b"\\n")
        chunks = []
        while True:
            chunk = client.recv(65536)
            if not chunk:
                break
            chunks.append(chunk)
            if b"\\n" in chunk:
                break
    response = json.loads(b"".join(chunks).splitlines()[0].decode("utf-8"))
    if not response.get("ok"):
        raise RuntimeError(response.get("error") or "daemon request failed")
    return response


def main(argv=None):
    parser = argparse.ArgumentParser(prog="local-asr-qwen")
    sub = parser.add_subparsers(dest="command", required=True)
    transcribe = sub.add_parser("transcribe")
    transcribe.add_argument("--input", "-i", required=True)
    transcribe.add_argument("--output", "-o")
    transcribe.add_argument("--language", "-l")
    transcribe.add_argument("--model")
    transcribe.add_argument("--postprocess", action="store_true")
    transcribe.add_argument("--max-tokens", type=int)
    transcribe.add_argument("--chunk-seconds", type=float)
    transcribe.add_argument("--chunk-overlap-seconds", type=float)
    transcribe.add_argument("--no-chunk", action="store_true")
    transcribe.add_argument("--archive-dir")
    transcribe.add_argument("--prefill-step-size", type=int)
    status = sub.add_parser("status")
    args = parser.parse_args(argv)
    try:
        if args.command == "status":
            response = request({{"action": "status"}})
            print(response.get("status", "running"))
            return 0
        payload = {{
            "action": "transcribe",
            "input": args.input,
            "postprocess": args.postprocess,
        }}
        if args.language is not None:
            payload["language"] = args.language
        if args.model is not None:
            payload["model"] = args.model
        if args.max_tokens is not None:
            payload["max_tokens"] = args.max_tokens
        if args.chunk_seconds is not None:
            payload["chunk_seconds"] = args.chunk_seconds
        if args.chunk_overlap_seconds is not None:
            payload["chunk_overlap_seconds"] = args.chunk_overlap_seconds
        if args.no_chunk:
            payload["no_chunk"] = True
        if args.archive_dir is not None:
            payload["archive_dir"] = args.archive_dir
        if args.prefill_step_size is not None:
            payload["prefill_step_size"] = args.prefill_step_size
        response = request(payload)
        text = response.get("text", "")
        if args.output:
            with open(args.output, "w", encoding="utf-8") as f:
                f.write(text)
        else:
            print(text)
        return 0
    except Exception as exc:
        print(f"[local-asr-qwen] {{exc}}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
"""


def _log(message: str, *, verbose: bool) -> None:
    if verbose:
        print(f"[local-asr-qwen] {message}", file=sys.stderr)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="local-asr-qwen",
        description="Local Qwen ASR CLI with transcript-only stdout.",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    transcribe_parser = subparsers.add_parser(
        "transcribe",
        help="Transcribe an audio file.",
    )
    transcribe_parser.add_argument("--input", "-i", required=True, type=Path)
    transcribe_parser.add_argument("--output", "-o", type=Path)
    transcribe_parser.add_argument("--model", default=default_model())
    transcribe_parser.add_argument(
        "--language",
        "-l",
        default=None,
        help="Language tag or Qwen language name, e.g. zh, en, Chinese, English.",
    )
    transcribe_parser.add_argument(
        "--postprocess",
        action="store_true",
        help="Run the configured postprocessor after ASR.",
    )
    transcribe_parser.add_argument("--max-tokens", type=int, default=1024)
    transcribe_parser.add_argument("--chunk-seconds", type=float, default=30.0)
    transcribe_parser.add_argument("--chunk-overlap-seconds", type=float, default=2.0)
    transcribe_parser.add_argument("--no-chunk", action="store_true")
    transcribe_parser.add_argument(
        "--socket-path", type=Path, default=DEFAULT_SOCKET_PATH
    )
    transcribe_parser.add_argument(
        "--direct",
        action="store_true",
        help="Run in this process instead of using the daemon.",
    )
    transcribe_parser.add_argument(
        "--require-daemon",
        action="store_true",
        help="Fail if the daemon is unavailable.",
    )
    transcribe_parser.add_argument(
        "--archive-dir", type=Path, default=DEFAULT_ARCHIVE_DIR
    )
    transcribe_parser.add_argument(
        "--archive-audio",
        choices=["copy"],
        default="copy",
        help="Phase 1 supports copied audio archives only.",
    )
    transcribe_parser.add_argument("--prefill-step-size", type=int, default=2048)
    transcribe_parser.add_argument(
        "--verbose",
        action="store_true",
        help="Write timing diagnostics to stderr.",
    )

    daemon_parser = subparsers.add_parser("daemon", help="Manage the ASR daemon.")
    daemon_subparsers = daemon_parser.add_subparsers(
        dest="daemon_command", required=True
    )

    start_parser = daemon_subparsers.add_parser("start")
    add_daemon_common_args(start_parser)
    start_parser.add_argument(
        "--foreground",
        action="store_true",
        help="Run the daemon in the foreground.",
    )

    serve_parser = daemon_subparsers.add_parser("serve")
    add_daemon_common_args(serve_parser)

    status_parser = daemon_subparsers.add_parser("status")
    status_parser.add_argument("--socket-path", type=Path, default=DEFAULT_SOCKET_PATH)

    stop_parser = daemon_subparsers.add_parser("stop")
    stop_parser.add_argument("--socket-path", type=Path, default=DEFAULT_SOCKET_PATH)

    shim_parser = daemon_subparsers.add_parser("install-shim")
    shim_parser.add_argument(
        "--path",
        type=Path,
        default=Path("~/.local/bin/local-asr-qwen").expanduser(),
    )
    shim_parser.add_argument("--socket-path", type=Path, default=DEFAULT_SOCKET_PATH)

    config_parser = subparsers.add_parser("config", help="Manage config files.")
    config_subparsers = config_parser.add_subparsers(
        dest="config_command", required=True
    )
    init_parser = config_subparsers.add_parser("init")
    init_parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG_PATH)
    init_parser.add_argument(
        "--hotwords-path", type=Path, default=DEFAULT_HOTWORDS_PATH
    )
    return parser


def add_daemon_common_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG_PATH)
    parser.add_argument("--socket-path", type=Path)
    parser.add_argument("--pid-file", type=Path)
    parser.add_argument("--log-file", type=Path)
    parser.add_argument("--model")
    parser.add_argument("--archive-dir", type=Path)


def build_options(args: argparse.Namespace) -> TranscribeOptions:
    language_requested = args.language
    language = normalize_language(args.language)
    return TranscribeOptions(
        input_path=args.input,
        output_path=args.output,
        model=args.model,
        language_requested=language_requested,
        language=language,
        postprocess_enabled=args.postprocess,
        max_tokens=args.max_tokens,
        chunk_seconds=args.chunk_seconds,
        chunk_overlap_seconds=args.chunk_overlap_seconds,
        no_chunk=args.no_chunk,
        archive_dir=args.archive_dir.expanduser(),
        archive_audio=args.archive_audio,
        prefill_step_size=args.prefill_step_size,
        verbose=args.verbose,
    )


def resolve_daemon_args(
    args: argparse.Namespace,
) -> tuple[LocalASRConfig, Dependencies | None]:
    config = load_local_asr_config(args.config)
    return config, None


def choose_path(value: Path | None, default: Path) -> Path:
    return (value or default).expanduser()


def choose_str(value: str | None, default: str) -> str:
    return value if value is not None else default


def main(argv: list[str] | None = None, deps: Dependencies | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    injected_deps = deps is not None
    deps = deps or Dependencies()

    if args.command == "transcribe":
        options = build_options(args)
        if not injected_deps and not args.direct:
            try:
                text = transcribe_via_daemon(options, args.socket_path.expanduser())
                write_transcript(text, options.output_path)
                return 0
            except Exception as exc:
                if args.require_daemon:
                    print(
                        f"[local-asr-qwen] daemon unavailable: {exc}", file=sys.stderr
                    )
                    return 1
                if options.postprocess_enabled:
                    print(
                        "[local-asr-qwen] postprocess requires daemon; "
                        f"daemon unavailable: {exc}",
                        file=sys.stderr,
                    )
                    return 1
                _log(
                    f"daemon unavailable; falling back to direct mode: {exc}",
                    verbose=options.verbose,
                )
        try:
            _log(f"transcribing {options.input_path}", verbose=options.verbose)
            with contextlib.redirect_stdout(sys.stderr):
                result = run_pipeline(options, deps)
            write_transcript(result.final_text, options.output_path)
            write_round_archive(
                options=options,
                result=result,
                now=deps.now(),
                round_id_suffix=deps.new_id(),
            )
            return 0
        except Exception as exc:
            print(f"[local-asr-qwen] {exc}", file=sys.stderr)
            return 1

    if args.command == "daemon":
        if args.daemon_command == "start":
            config, _ = resolve_daemon_args(args)
            socket_path = choose_path(args.socket_path, config.daemon.socket_path)
            pid_file = choose_path(args.pid_file, config.daemon.pid_file)
            log_file = choose_path(args.log_file, config.daemon.log_file)
            archive_dir = choose_path(args.archive_dir, config.daemon.archive_dir)
            model = choose_str(args.model, config.asr.model)
            daemon_deps = deps_for_config(config, deps if injected_deps else None)
            if args.foreground:
                return LocalASRDaemon(
                    socket_path=socket_path,
                    pid_file=pid_file,
                    model=model,
                    archive_dir=archive_dir,
                    deps=daemon_deps,
                    postprocess_capability_enabled=config.postprocess.enabled,
                    asr_config=config.asr,
                ).serve_forever()
            return start_daemon_background(
                socket_path=socket_path,
                pid_file=pid_file,
                log_file=log_file,
                model=model,
                archive_dir=archive_dir,
                config_path=args.config.expanduser() if args.config else None,
            )
        if args.daemon_command == "serve":
            config, _ = resolve_daemon_args(args)
            daemon_deps = deps_for_config(config, deps if injected_deps else None)
            return LocalASRDaemon(
                socket_path=choose_path(args.socket_path, config.daemon.socket_path),
                pid_file=choose_path(args.pid_file, config.daemon.pid_file),
                model=choose_str(args.model, config.asr.model),
                archive_dir=choose_path(args.archive_dir, config.daemon.archive_dir),
                deps=daemon_deps,
                postprocess_capability_enabled=config.postprocess.enabled,
                asr_config=config.asr,
            ).serve_forever()
        if args.daemon_command == "status":
            status = daemon_status(args.socket_path.expanduser())
            if not status:
                print("[local-asr-qwen] daemon not running", file=sys.stderr)
                return 1
            print(json.dumps(status, ensure_ascii=False))
            return 0
        if args.daemon_command == "stop":
            return stop_daemon(args.socket_path.expanduser())
        if args.daemon_command == "install-shim":
            install_shim(args.path.expanduser(), args.socket_path.expanduser())
            print(f"[local-asr-qwen] installed shim to {args.path.expanduser()}")
            return 0

    if args.command == "config":
        if args.config_command == "init":
            init_config_files(args.config, args.hotwords_path)
            return 0

    parser.error(f"Unknown command: {args.command}")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
