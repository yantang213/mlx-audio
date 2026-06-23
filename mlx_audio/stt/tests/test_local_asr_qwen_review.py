import json
from pathlib import Path

from mlx_audio.stt import local_asr_qwen_review as review


def write_run(
    root: Path,
    run_id: str,
    *,
    created_at: str,
    asr_text: str = "原始 ASR",
    final_text: str = "最终结果",
    audio_name: str = "input.ogg",
) -> Path:
    run_dir = root / "2026" / "06" / "23" / run_id
    run_dir.mkdir(parents=True)
    (run_dir / audio_name).write_bytes(b"audio bytes")
    (run_dir / "asr.txt").write_text(asr_text, encoding="utf-8")
    (run_dir / "final.txt").write_text(final_text, encoding="utf-8")
    (run_dir / "chunks.json").write_text("[]\n", encoding="utf-8")
    (run_dir / "metadata.json").write_text(
        json.dumps(
            {
                "id": run_id,
                "created_at": created_at,
                "archived_audio": audio_name,
                "audio_duration_sec": 1.5,
                "language_normalized": "Chinese",
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    return run_dir


def test_discover_review_samples_reads_archive_runs(tmp_path):
    archive = tmp_path / "runs"
    run_dir = write_run(archive, "20260623-120000-abc123", created_at="2026-06-23")

    samples = review.discover_review_samples(archive)

    assert len(samples) == 1
    assert samples[0].id == "20260623-120000-abc123"
    assert samples[0].run_dir == run_dir
    assert samples[0].audio_path == run_dir / "input.ogg"
    assert samples[0].asr_text == "原始 ASR"
    assert samples[0].final_text == "最终结果"


def test_select_review_samples_uses_newest_first(tmp_path):
    archive = tmp_path / "runs"
    write_run(archive, "old", created_at="2026-06-20T10:00:00")
    write_run(archive, "new", created_at="2026-06-23T10:00:00")
    samples = review.discover_review_samples(archive)

    selected = review.select_review_samples(samples, limit=1, strategy="newest")

    assert [sample.id for sample in selected] == ["new"]


def test_build_testset_copies_kept_audio_and_writes_manifests(tmp_path):
    archive = tmp_path / "runs"
    write_run(
        archive,
        "keep",
        created_at="2026-06-23T10:00:00",
        asr_text="缓存侧率要改",
        final_text="缓存策略要改。",
    )
    write_run(archive, "drop", created_at="2026-06-23T11:00:00")
    samples = review.discover_review_samples(archive)
    output_dir = tmp_path / "dataset"

    result = review.build_testset(
        samples=samples,
        kept_ids=["keep"],
        excluded_ids=["drop"],
        output_dir=output_dir,
        archive_dir=archive,
    )

    assert result["ok"] is True
    rows = [
        json.loads(line)
        for line in (output_dir / "manifest.jsonl")
        .read_text(encoding="utf-8")
        .splitlines()
    ]
    assert rows == [
        {
            "utt_id": "keep",
            "audio_path": "audio/0001-keep.ogg",
            "reference_text": "缓存策略要改。",
            "asr_text": "缓存侧率要改",
            "final_text": "缓存策略要改。",
            "source_run_dir": str(archive / "2026" / "06" / "23" / "keep"),
            "source_audio_path": str(
                archive / "2026" / "06" / "23" / "keep" / "input.ogg"
            ),
            "created_at": "2026-06-23T10:00:00",
            "duration_sec": 1.5,
        }
    ]
    assert (output_dir / "audio" / "0001-keep.ogg").read_bytes() == b"audio bytes"
    review_payload = json.loads(
        (output_dir / "review.json").read_text(encoding="utf-8")
    )
    assert review_payload["kept_ids"] == ["keep"]
    assert review_payload["excluded_ids"] == ["drop"]
    assert (output_dir / "manifest.csv").exists()
