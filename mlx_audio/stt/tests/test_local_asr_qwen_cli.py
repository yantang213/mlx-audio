import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pytest

from mlx_audio.stt import local_asr_qwen as cli

FIXED_NOW = datetime(2026, 6, 19, 15, 30, 12, tzinfo=timezone.utc)


class FakeAudioLoader:
    def __init__(self, duration_sec=1.25, sample_rate=10):
        self.duration_sec = duration_sec
        self.sample_rate = sample_rate

    def load(self, path):
        del path
        samples = np.arange(
            int(round(self.duration_sec * self.sample_rate)), dtype=np.float32
        )
        return cli.AudioData(samples=samples, sample_rate=self.sample_rate, channels=1)


class FakeASRRunner:
    def __init__(self, text="今天下午三点讨论 ASR。", noisy=False):
        self.text = text
        self.noisy = noisy
        self.calls = []

    def transcribe(self, request):
        self.calls.append(request)
        if self.noisy:
            print("lower-level progress should not hit stdout")
        text = self.text
        if "{index}" in text:
            text = text.format(index=request.chunk.index)
        return cli.ASRResult(
            text=text,
            prompt_tokens=11,
            generation_tokens=7,
            total_time=0.25,
        )


class FailingASRRunner:
    def transcribe(self, request):
        raise RuntimeError(f"model exploded at {request.chunk.index}")


class TransformPostprocessor:
    def __init__(self):
        self.inputs = []

    def process(self, text, context):
        self.inputs.append((text, context))
        return text.replace("ASR", "ASR 接口")


class FailingPostprocessor:
    def process(self, text, context):
        del text, context
        raise RuntimeError("llm unavailable")


def fake_audio_metadata(path):
    del path
    return cli.AudioMetadata(duration_sec=1.25, sample_rate=16000, channels=1)


def deps(**overrides):
    values = {
        "asr_runner": FakeASRRunner(),
        "audio_loader": FakeAudioLoader(),
        "postprocessor": cli.NoOpPostprocessor(),
        "now": lambda: FIXED_NOW,
        "new_id": lambda: "a8f4c2",
        "audio_metadata_reader": fake_audio_metadata,
    }
    values.update(overrides)
    return cli.Dependencies(**values)


def write_audio(tmp_path: Path, name="input.wav", content=b"fake audio") -> Path:
    path = tmp_path / name
    path.write_bytes(content)
    return path


def run_dir(archive_dir: Path) -> Path:
    return archive_dir / "2026" / "06" / "19" / "20260619-153012-a8f4c2"


def test_transcribe_writes_stdout_without_output(tmp_path, capsys):
    audio = write_audio(tmp_path)
    archive_dir = tmp_path / "runs"

    code = cli.main(
        [
            "transcribe",
            "--input",
            str(audio),
            "--language",
            "zh",
            "--archive-dir",
            str(archive_dir),
        ],
        deps=deps(),
    )

    captured = capsys.readouterr()
    assert code == 0
    assert captured.out == "今天下午三点讨论 ASR。\n"
    assert captured.err == ""


def test_transcribe_writes_output_file_and_keeps_stdout_empty(tmp_path, capsys):
    audio = write_audio(tmp_path)
    output = tmp_path / "transcript.txt"

    code = cli.main(
        [
            "transcribe",
            "--input",
            str(audio),
            "--output",
            str(output),
            "--archive-dir",
            str(tmp_path / "runs"),
        ],
        deps=deps(),
    )

    captured = capsys.readouterr()
    assert code == 0
    assert output.read_text(encoding="utf-8") == "今天下午三点讨论 ASR。"
    assert captured.out == ""
    assert captured.err == ""


def test_lower_level_stdout_is_redirected_to_stderr(tmp_path, capsys):
    audio = write_audio(tmp_path)
    runner = FakeASRRunner(noisy=True)

    code = cli.main(
        [
            "transcribe",
            "--input",
            str(audio),
            "--archive-dir",
            str(tmp_path / "runs"),
        ],
        deps=deps(asr_runner=runner),
    )

    captured = capsys.readouterr()
    assert code == 0
    assert captured.out == "今天下午三点讨论 ASR。\n"
    assert "lower-level progress should not hit stdout" in captured.err


@pytest.mark.parametrize(
    ("raw", "normalized"),
    [
        ("zh", "Chinese"),
        ("en", "English"),
        ("ja", "Japanese"),
        ("ko", "Korean"),
        ("auto", None),
        (None, None),
        ("Chinese", "Chinese"),
    ],
)
def test_language_normalization(raw, normalized):
    assert cli.normalize_language(raw) == normalized


def test_language_passed_to_asr_runner(tmp_path):
    audio = write_audio(tmp_path)
    runner = FakeASRRunner()

    code = cli.main(
        [
            "transcribe",
            "--input",
            str(audio),
            "--language",
            "zh",
            "--archive-dir",
            str(tmp_path / "runs"),
        ],
        deps=deps(asr_runner=runner),
    )

    assert code == 0
    assert runner.calls[0].language == "Chinese"


def test_rounds_archive_is_enabled_by_default_and_copies_audio(tmp_path):
    audio = write_audio(tmp_path, content=b"archive me")
    archive_dir = tmp_path / "runs"

    code = cli.main(
        [
            "transcribe",
            "--input",
            str(audio),
            "--language",
            "zh",
            "--archive-dir",
            str(archive_dir),
        ],
        deps=deps(),
    )

    assert code == 0
    current_run_dir = run_dir(archive_dir)
    assert (current_run_dir / "input.wav").read_bytes() == b"archive me"
    assert (current_run_dir / "asr.txt").read_text(
        encoding="utf-8"
    ) == "今天下午三点讨论 ASR。"
    assert (current_run_dir / "final.txt").read_text(
        encoding="utf-8"
    ) == "今天下午三点讨论 ASR。"

    chunks = json.loads((current_run_dir / "chunks.json").read_text(encoding="utf-8"))
    assert chunks == [
        {
            "index": 0,
            "start_sec": 0.0,
            "end_sec": 1.2,
            "text": "今天下午三点讨论 ASR。",
            "status": "success",
            "timing": {"asr_sec": 0.25},
            "prompt_tokens": 11,
            "generation_tokens": 7,
        }
    ]

    metadata = json.loads(
        (current_run_dir / "metadata.json").read_text(encoding="utf-8")
    )
    assert metadata["input_path"] == str(audio.resolve())
    assert metadata["archived_audio"] == "input.wav"
    assert metadata["audio_duration_sec"] == 1.25
    assert metadata["sample_rate"] == 16000
    assert metadata["channels"] == 1
    assert metadata["language_requested"] == "zh"
    assert metadata["language_normalized"] == "Chinese"
    assert metadata["chunk_count"] == 1
    assert metadata["merge_strategy"] == "newline"
    assert metadata["asr_text"] == "今天下午三点讨论 ASR。"
    assert metadata["final_text"] == "今天下午三点讨论 ASR。"
    assert metadata["postprocess_enabled"] is False
    assert metadata["postprocess"]["status"] == "skipped"


def test_asr_failure_exits_nonzero_and_does_not_archive(tmp_path, capsys):
    audio = write_audio(tmp_path)
    archive_dir = tmp_path / "runs"

    code = cli.main(
        [
            "transcribe",
            "--input",
            str(audio),
            "--archive-dir",
            str(archive_dir),
        ],
        deps=deps(asr_runner=FailingASRRunner()),
    )

    captured = capsys.readouterr()
    assert code == 1
    assert captured.out == ""
    assert "chunk 0 failed" in captured.err
    assert not archive_dir.exists()


def test_enabled_postprocessor_updates_final_text_and_preserves_asr(tmp_path):
    audio = write_audio(tmp_path)
    output = tmp_path / "transcript.txt"
    archive_dir = tmp_path / "runs"

    code = cli.main(
        [
            "transcribe",
            "--input",
            str(audio),
            "--output",
            str(output),
            "--postprocess",
            "--archive-dir",
            str(archive_dir),
        ],
        deps=deps(postprocessor=TransformPostprocessor()),
    )

    assert code == 0
    current_run_dir = run_dir(archive_dir)
    assert output.read_text(encoding="utf-8") == "今天下午三点讨论 ASR 接口。"
    assert (current_run_dir / "asr.txt").read_text(
        encoding="utf-8"
    ) == "今天下午三点讨论 ASR。"
    assert (current_run_dir / "final.txt").read_text(
        encoding="utf-8"
    ) == "今天下午三点讨论 ASR 接口。"

    metadata = json.loads(
        (current_run_dir / "metadata.json").read_text(encoding="utf-8")
    )
    assert metadata["postprocess_enabled"] is True
    assert metadata["postprocess"]["status"] == "success"
    assert metadata["asr_text"] == "今天下午三点讨论 ASR。"
    assert metadata["final_text"] == "今天下午三点讨论 ASR 接口。"


def test_postprocessor_failure_falls_back_to_asr_text(tmp_path, capsys):
    audio = write_audio(tmp_path)
    archive_dir = tmp_path / "runs"

    code = cli.main(
        [
            "transcribe",
            "--input",
            str(audio),
            "--postprocess",
            "--archive-dir",
            str(archive_dir),
        ],
        deps=deps(postprocessor=FailingPostprocessor()),
    )

    captured = capsys.readouterr()
    metadata = json.loads((run_dir(archive_dir) / "metadata.json").read_text("utf-8"))

    assert code == 0
    assert captured.out == "今天下午三点讨论 ASR。\n"
    assert "postprocess failed" in captured.err
    assert metadata["postprocess"]["status"] == "failed"
    assert metadata["postprocess"]["fallback"] == "asr_text"


def test_fixed_window_segmenter_chunks_long_audio():
    audio = cli.AudioData(
        samples=np.zeros(95, dtype=np.float32), sample_rate=1, channels=1
    )
    chunks = cli.FixedWindowAudioSegmenter().segment(
        audio,
        chunk_seconds=30,
        chunk_overlap_seconds=2,
        no_chunk=False,
    )

    assert [(c.index, c.start_sec, c.end_sec) for c in chunks] == [
        (0, 0.0, 30.0),
        (1, 28.0, 58.0),
        (2, 56.0, 86.0),
        (3, 84.0, 95.0),
    ]


def test_no_chunk_forces_one_chunk_for_long_audio():
    audio = cli.AudioData(
        samples=np.zeros(95, dtype=np.float32), sample_rate=1, channels=1
    )
    chunks = cli.FixedWindowAudioSegmenter().segment(
        audio,
        chunk_seconds=30,
        chunk_overlap_seconds=2,
        no_chunk=True,
    )

    assert [(c.index, c.start_sec, c.end_sec) for c in chunks] == [(0, 0.0, 95.0)]


@pytest.mark.parametrize(
    ("chunk_seconds", "overlap_seconds"),
    [(0, 0), (30, -1), (30, 30), (30, 31)],
)
def test_invalid_chunk_settings_fail(chunk_seconds, overlap_seconds):
    with pytest.raises(ValueError):
        cli.validate_chunk_settings(chunk_seconds, overlap_seconds)


def test_multi_chunk_pipeline_transcribes_and_merges_in_order(tmp_path):
    audio = write_audio(tmp_path)
    archive_dir = tmp_path / "runs"
    runner = FakeASRRunner(text="chunk {index}")

    code = cli.main(
        [
            "transcribe",
            "--input",
            str(audio),
            "--chunk-seconds",
            "30",
            "--chunk-overlap-seconds",
            "2",
            "--archive-dir",
            str(archive_dir),
        ],
        deps=deps(
            asr_runner=runner,
            audio_loader=FakeAudioLoader(duration_sec=95, sample_rate=1),
        ),
    )

    assert code == 0
    assert [call.chunk.index for call in runner.calls] == [0, 1, 2, 3]
    current_run_dir = run_dir(archive_dir)
    assert (current_run_dir / "asr.txt").read_text("utf-8") == (
        "chunk 0\n\nchunk 1\n\nchunk 2\n\nchunk 3"
    )
    chunks = json.loads((current_run_dir / "chunks.json").read_text("utf-8"))
    assert [chunk["index"] for chunk in chunks] == [0, 1, 2, 3]


def test_merger_preserves_chunk_order():
    merged = cli.NewlineTranscriptMerger().merge(
        [
            cli.ChunkTranscript(index=2, start_sec=2, end_sec=3, text="third"),
            cli.ChunkTranscript(index=0, start_sec=0, end_sec=1, text="first"),
            cli.ChunkTranscript(index=1, start_sec=1, end_sec=2, text="second"),
        ]
    )

    assert merged.text == "first\n\nsecond\n\nthird"
    assert [chunk.index for chunk in merged.chunks] == [0, 1, 2]


def test_postprocessor_receives_merged_text(tmp_path):
    audio = write_audio(tmp_path)
    postprocessor = TransformPostprocessor()

    code = cli.main(
        [
            "transcribe",
            "--input",
            str(audio),
            "--postprocess",
            "--archive-dir",
            str(tmp_path / "runs"),
        ],
        deps=deps(
            asr_runner=FakeASRRunner(text="chunk {index} ASR"),
            audio_loader=FakeAudioLoader(duration_sec=61, sample_rate=1),
            postprocessor=postprocessor,
        ),
    )

    assert code == 0
    assert postprocessor.inputs[0][0] == "chunk 0 ASR\n\nchunk 1 ASR\n\nchunk 2 ASR"


def test_transcribe_uses_daemon_client_when_no_deps(tmp_path, capsys, monkeypatch):
    audio = write_audio(tmp_path)
    output = tmp_path / "transcript.txt"
    calls = []

    def fake_daemon(options, socket_path):
        calls.append((options, socket_path))
        return "daemon transcript"

    monkeypatch.setattr(cli, "transcribe_via_daemon", fake_daemon)

    code = cli.main(
        [
            "transcribe",
            "--input",
            str(audio),
            "--output",
            str(output),
            "--language",
            "zh",
            "--socket-path",
            str(tmp_path / "daemon.sock"),
        ]
    )

    captured = capsys.readouterr()
    assert code == 0
    assert output.read_text("utf-8") == "daemon transcript"
    assert captured.out == ""
    assert captured.err == ""
    assert calls[0][0].language == "Chinese"
    assert calls[0][1] == tmp_path / "daemon.sock"


def test_require_daemon_fails_without_direct_fallback(tmp_path, capsys, monkeypatch):
    audio = write_audio(tmp_path)

    def fake_daemon(options, socket_path):
        del options, socket_path
        raise RuntimeError("socket missing")

    monkeypatch.setattr(cli, "transcribe_via_daemon", fake_daemon)

    code = cli.main(
        [
            "transcribe",
            "--input",
            str(audio),
            "--require-daemon",
            "--socket-path",
            str(tmp_path / "daemon.sock"),
        ]
    )

    captured = capsys.readouterr()
    assert code == 1
    assert captured.out == ""
    assert "daemon unavailable" in captured.err


def test_install_shim_writes_executable_client(tmp_path, capsys):
    shim_path = tmp_path / "bin" / "local-asr-qwen"
    socket_path = tmp_path / "daemon.sock"

    code = cli.main(
        [
            "daemon",
            "install-shim",
            "--path",
            str(shim_path),
            "--socket-path",
            str(socket_path),
        ],
        deps=deps(),
    )

    captured = capsys.readouterr()
    assert code == 0
    assert "installed shim" in captured.out
    assert shim_path.exists()
    assert shim_path.stat().st_mode & 0o111
    content = shim_path.read_text("utf-8")
    assert str(socket_path) in content
    assert "import socket" in content
