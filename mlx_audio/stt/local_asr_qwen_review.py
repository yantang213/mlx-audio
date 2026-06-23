"""Review archived local-asr-qwen rounds and build a local test set."""

from __future__ import annotations

import argparse
import csv
import json
import mimetypes
import shutil
import sys
from dataclasses import dataclass, field
from datetime import datetime
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Mapping, Sequence
from urllib.parse import unquote, urlparse

DEFAULT_ARCHIVE_DIR = Path("~/.local/share/local-asr-qwen/runs").expanduser()
DEFAULT_OUTPUT_ROOT = Path("artifacts/local-asr-qwen-review").resolve()
AUDIO_SUFFIXES = {".wav", ".mp3", ".m4a", ".ogg", ".flac", ".aac", ".webm"}


@dataclass(frozen=True)
class ReviewSample:
    id: str
    run_dir: Path
    audio_path: Path
    asr_text: str
    final_text: str
    metadata: Mapping[str, Any] = field(default_factory=dict)

    @property
    def created_at(self) -> str:
        value = self.metadata.get("created_at")
        return str(value) if value else ""

    @property
    def duration_sec(self) -> float | None:
        value = self.metadata.get("audio_duration_sec")
        try:
            return float(value)
        except (TypeError, ValueError):
            return None


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.command == "serve":
        samples = select_review_samples(
            discover_review_samples(args.archive_dir),
            limit=args.limit,
            strategy=args.strategy,
        )
        if not samples:
            print(
                f"[local-asr-qwen-review] no valid archive samples under {args.archive_dir}",
                file=sys.stderr,
            )
            return 1
        output_dir = args.output_dir or default_output_dir(args.output_root)
        serve_review_app(
            samples=samples,
            host=args.host,
            port=args.port,
            output_dir=output_dir,
            archive_dir=args.archive_dir,
        )
        return 0
    if args.command == "build":
        samples = select_review_samples(
            discover_review_samples(args.archive_dir),
            limit=args.limit,
            strategy=args.strategy,
        )
        if not samples:
            print(
                f"[local-asr-qwen-review] no valid archive samples under {args.archive_dir}",
                file=sys.stderr,
            )
            return 1
        output_dir = args.output_dir or default_output_dir(args.output_root)
        dataset = build_testset(
            samples=samples,
            kept_ids=[sample.id for sample in samples],
            excluded_ids=[],
            output_dir=output_dir,
            archive_dir=args.archive_dir,
        )
        print(json.dumps(dataset, ensure_ascii=False, indent=2))
        return 0
    parser.print_help()
    return 2


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="local-asr-qwen-review",
        description="Review local-asr-qwen Rounds Archive samples in a browser.",
    )
    subparsers = parser.add_subparsers(dest="command")

    serve = subparsers.add_parser("serve", help="Start the browser review UI.")
    add_common_args(serve)
    serve.add_argument("--host", default="127.0.0.1")
    serve.add_argument("--port", type=int, default=8765)

    build = subparsers.add_parser(
        "build",
        help="Build a test set directly from selected archive samples without review.",
    )
    add_common_args(build)
    return parser


def add_common_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--archive-dir", type=Path, default=DEFAULT_ARCHIVE_DIR)
    parser.add_argument("--limit", type=int, default=100)
    parser.add_argument(
        "--strategy",
        choices=("newest", "oldest"),
        default="newest",
        help="Which valid archive samples to select before manual review.",
    )
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument("--output-dir", type=Path)


def discover_review_samples(archive_dir: Path) -> list[ReviewSample]:
    samples: list[ReviewSample] = []
    for metadata_path in archive_dir.expanduser().rglob("metadata.json"):
        sample = load_review_sample(metadata_path.parent)
        if sample is not None:
            samples.append(sample)
    return samples


def load_review_sample(run_dir: Path) -> ReviewSample | None:
    metadata_path = run_dir / "metadata.json"
    asr_path = run_dir / "asr.txt"
    final_path = run_dir / "final.txt"
    if not metadata_path.exists() or not asr_path.exists() or not final_path.exists():
        return None

    metadata = read_json_object(metadata_path)
    archived_audio = str(metadata.get("archived_audio") or "")
    audio_path = (
        run_dir / archived_audio if archived_audio else find_audio_file(run_dir)
    )
    if audio_path is None or not audio_path.exists():
        return None

    asr_text = asr_path.read_text(encoding="utf-8").strip()
    final_text = final_path.read_text(encoding="utf-8").strip()
    if not asr_text and not final_text:
        return None

    sample_id = sanitize_id(str(metadata.get("id") or run_dir.name))
    return ReviewSample(
        id=sample_id,
        run_dir=run_dir,
        audio_path=audio_path,
        asr_text=asr_text,
        final_text=final_text,
        metadata=metadata,
    )


def read_json_object(path: Path) -> dict[str, Any]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"{path} must contain a JSON object")
    return payload


def find_audio_file(run_dir: Path) -> Path | None:
    for path in sorted(run_dir.iterdir()):
        if path.is_file() and path.suffix.lower() in AUDIO_SUFFIXES:
            return path
    return None


def sanitize_id(value: str) -> str:
    cleaned = []
    for char in value:
        if char.isalnum() or char in {"-", "_", "."}:
            cleaned.append(char)
        else:
            cleaned.append("-")
    return "".join(cleaned).strip("-") or "sample"


def select_review_samples(
    samples: Sequence[ReviewSample],
    *,
    limit: int,
    strategy: str,
) -> list[ReviewSample]:
    if limit < 1:
        raise ValueError("--limit must be at least 1")
    reverse = strategy == "newest"
    ordered = sorted(
        samples,
        key=lambda sample: (sample.created_at, sample.id),
        reverse=reverse,
    )
    return ordered[:limit]


def default_output_dir(output_root: Path) -> Path:
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    return output_root.expanduser() / stamp


def serve_review_app(
    *,
    samples: Sequence[ReviewSample],
    host: str,
    port: int,
    output_dir: Path,
    archive_dir: Path,
) -> None:
    app = ReviewApp(samples=samples, output_dir=output_dir, archive_dir=archive_dir)
    server = ThreadingHTTPServer((host, port), app.handler_class())
    url = f"http://{host}:{server.server_port}/"
    print(f"[local-asr-qwen-review] serving {len(samples)} samples: {url}")
    print(f"[local-asr-qwen-review] output dir: {output_dir}")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\n[local-asr-qwen-review] stopped", file=sys.stderr)


class ReviewApp:
    def __init__(
        self,
        *,
        samples: Sequence[ReviewSample],
        output_dir: Path,
        archive_dir: Path,
    ):
        self.samples = list(samples)
        self.samples_by_id = {sample.id: sample for sample in self.samples}
        self.output_dir = output_dir
        self.archive_dir = archive_dir

    def handler_class(self):
        app = self

        class ReviewHandler(BaseHTTPRequestHandler):
            def do_GET(self) -> None:
                path = urlparse(self.path).path
                if path == "/":
                    self.write_text(HTTPStatus.OK, review_html())
                    return
                if path == "/api/samples":
                    self.write_json(HTTPStatus.OK, app.samples_payload())
                    return
                if path.startswith("/audio/"):
                    sample_id = unquote(path.removeprefix("/audio/"))
                    sample = app.samples_by_id.get(sample_id)
                    if sample is None:
                        self.write_json(
                            HTTPStatus.NOT_FOUND, {"error": "unknown sample"}
                        )
                        return
                    self.write_file(sample.audio_path)
                    return
                self.write_json(HTTPStatus.NOT_FOUND, {"error": "not found"})

            def do_POST(self) -> None:
                path = urlparse(self.path).path
                if path != "/api/save":
                    self.write_json(HTTPStatus.NOT_FOUND, {"error": "not found"})
                    return
                try:
                    length = int(self.headers.get("Content-Length", "0") or "0")
                    payload = json.loads(
                        self.rfile.read(length).decode("utf-8") or "{}"
                    )
                    kept_ids = [str(item) for item in payload.get("kept_ids", [])]
                    excluded_ids = [
                        str(item) for item in payload.get("excluded_ids", [])
                    ]
                    result = build_testset(
                        samples=app.samples,
                        kept_ids=kept_ids,
                        excluded_ids=excluded_ids,
                        output_dir=app.output_dir,
                        archive_dir=app.archive_dir,
                    )
                except (json.JSONDecodeError, ValueError) as exc:
                    self.write_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})
                    return
                self.write_json(HTTPStatus.OK, result)

            def log_message(self, format: str, *args: Any) -> None:
                print(
                    f"[local-asr-qwen-review] {self.address_string()} {format % args}",
                    file=sys.stderr,
                )

            def write_text(self, status: HTTPStatus, body: str) -> None:
                encoded = body.encode("utf-8")
                self.send_response(status)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(encoded)))
                self.end_headers()
                self.wfile.write(encoded)

            def write_json(
                self, status: HTTPStatus, payload: Mapping[str, Any]
            ) -> None:
                encoded = (
                    json.dumps(payload, ensure_ascii=False, indent=2) + "\n"
                ).encode("utf-8")
                self.send_response(status)
                self.send_header("Content-Type", "application/json; charset=utf-8")
                self.send_header("Content-Length", str(len(encoded)))
                self.end_headers()
                self.wfile.write(encoded)

            def write_file(self, path: Path) -> None:
                mime_type = (
                    mimetypes.guess_type(path.name)[0] or "application/octet-stream"
                )
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", mime_type)
                self.send_header("Content-Length", str(path.stat().st_size))
                self.end_headers()
                with path.open("rb") as source:
                    shutil.copyfileobj(source, self.wfile)

        return ReviewHandler

    def samples_payload(self) -> dict[str, Any]:
        return {
            "count": len(self.samples),
            "samples": [sample_payload(sample) for sample in self.samples],
        }


def sample_payload(sample: ReviewSample) -> dict[str, Any]:
    return {
        "id": sample.id,
        "created_at": sample.created_at,
        "duration_sec": sample.duration_sec,
        "audio_url": f"/audio/{sample.id}",
        "asr_text": sample.asr_text,
        "final_text": sample.final_text,
        "source_run_dir": str(sample.run_dir),
    }


def build_testset(
    *,
    samples: Sequence[ReviewSample],
    kept_ids: Sequence[str],
    excluded_ids: Sequence[str],
    output_dir: Path,
    archive_dir: Path,
) -> dict[str, Any]:
    samples_by_id = {sample.id: sample for sample in samples}
    unknown = sorted(set(kept_ids) - set(samples_by_id))
    if unknown:
        raise ValueError(f"unknown kept sample IDs: {', '.join(unknown[:5])}")

    kept = [samples_by_id[sample_id] for sample_id in kept_ids]
    output_dir = output_dir.expanduser()
    audio_dir = output_dir / "audio"
    audio_dir.mkdir(parents=True, exist_ok=True)

    rows = []
    for index, sample in enumerate(kept, start=1):
        audio_name = f"{index:04d}-{sample.id}{sample.audio_path.suffix.lower()}"
        destination = audio_dir / audio_name
        shutil.copy2(sample.audio_path, destination)
        rows.append(
            {
                "utt_id": sample.id,
                "audio_path": str(destination.relative_to(output_dir)),
                "reference_text": sample.final_text,
                "asr_text": sample.asr_text,
                "final_text": sample.final_text,
                "source_run_dir": str(sample.run_dir),
                "source_audio_path": str(sample.audio_path),
                "created_at": sample.created_at,
                "duration_sec": sample.duration_sec,
            }
        )

    write_jsonl(output_dir / "manifest.jsonl", rows)
    write_csv(output_dir / "manifest.csv", rows)
    review_payload = {
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "archive_dir": str(archive_dir.expanduser()),
        "output_dir": str(output_dir),
        "total_candidates": len(samples),
        "kept_count": len(kept),
        "excluded_count": len(excluded_ids),
        "kept_ids": list(kept_ids),
        "excluded_ids": list(excluded_ids),
        "manifest_jsonl": "manifest.jsonl",
        "manifest_csv": "manifest.csv",
        "audio_dir": "audio",
    }
    (output_dir / "review.json").write_text(
        json.dumps(review_payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return {
        "ok": True,
        "output_dir": str(output_dir),
        "kept_count": len(kept),
        "excluded_count": len(excluded_ids),
        "manifest_jsonl": str(output_dir / "manifest.jsonl"),
        "review_json": str(output_dir / "review.json"),
    }


def write_jsonl(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    with path.open("w", encoding="utf-8") as file:
        for row in rows:
            file.write(json.dumps(row, ensure_ascii=False) + "\n")


def write_csv(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    fieldnames = [
        "utt_id",
        "audio_path",
        "reference_text",
        "asr_text",
        "final_text",
        "source_run_dir",
        "source_audio_path",
        "created_at",
        "duration_sec",
    ]
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def review_html() -> str:
    return """<!doctype html>
<html lang="zh-CN">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>local-asr-qwen Review</title>
  <style>
    :root {
      color-scheme: light;
      --bg: #f7f8fa;
      --panel: #ffffff;
      --text: #17191c;
      --muted: #606873;
      --line: #d9dee7;
      --accent: #0f766e;
      --danger: #b42318;
    }
    * { box-sizing: border-box; }
    body {
      margin: 0;
      background: var(--bg);
      color: var(--text);
      font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
      font-size: 14px;
      line-height: 1.5;
    }
    header {
      position: sticky;
      top: 0;
      z-index: 2;
      display: flex;
      align-items: center;
      justify-content: space-between;
      gap: 16px;
      padding: 14px 20px;
      background: rgba(255, 255, 255, 0.96);
      border-bottom: 1px solid var(--line);
      backdrop-filter: blur(12px);
    }
    h1 { margin: 0; font-size: 18px; font-weight: 650; letter-spacing: 0; }
    .stats { color: var(--muted); }
    .actions { display: flex; align-items: center; gap: 10px; }
    button {
      border: 1px solid var(--accent);
      background: var(--accent);
      color: white;
      border-radius: 6px;
      padding: 8px 12px;
      font: inherit;
      cursor: pointer;
    }
    button.secondary {
      border-color: var(--line);
      background: white;
      color: var(--text);
    }
    main { padding: 16px 20px 24px; }
    table {
      width: 100%;
      border-collapse: separate;
      border-spacing: 0;
      background: var(--panel);
      border: 1px solid var(--line);
      border-radius: 8px;
      overflow: hidden;
    }
    th, td {
      vertical-align: top;
      text-align: left;
      border-bottom: 1px solid var(--line);
      padding: 12px;
    }
    th {
      position: sticky;
      top: 57px;
      z-index: 1;
      background: #eef2f6;
      font-size: 12px;
      text-transform: uppercase;
      color: var(--muted);
      letter-spacing: 0;
    }
    tr:last-child td { border-bottom: 0; }
    tr.excluded { background: #fff4f2; }
    .audio-cell { width: 260px; }
    .text-cell { width: calc((100% - 360px) / 2); white-space: pre-wrap; }
    .remove-cell { width: 100px; }
    audio { width: 230px; max-width: 100%; }
    .meta { margin-top: 8px; color: var(--muted); font-size: 12px; word-break: break-all; }
    label { display: inline-flex; align-items: center; gap: 8px; color: var(--danger); }
    input[type="checkbox"] { width: 18px; height: 18px; accent-color: var(--danger); }
    #status { min-width: 220px; color: var(--muted); }
    @media (max-width: 900px) {
      header { align-items: flex-start; flex-direction: column; }
      table, thead, tbody, tr, th, td { display: block; }
      thead { display: none; }
      tr { border-bottom: 1px solid var(--line); }
      td { border-bottom: 0; }
      td::before {
        display: block;
        margin-bottom: 4px;
        color: var(--muted);
        font-size: 12px;
      }
      td:nth-child(1)::before { content: "音频播放"; }
      td:nth-child(2)::before { content: "原始转录"; }
      td:nth-child(3)::before { content: "最终结果"; }
      td:nth-child(4)::before { content: "Review"; }
      .audio-cell, .text-cell, .remove-cell { width: auto; }
    }
  </style>
</head>
<body>
  <header>
    <div>
      <h1>local-asr-qwen Review</h1>
      <div class="stats" id="stats">Loading...</div>
    </div>
    <div class="actions">
      <span id="status"></span>
      <button class="secondary" id="keepAll">全部保留</button>
      <button id="save">保存测试集</button>
    </div>
  </header>
  <main>
    <table>
      <thead>
        <tr>
          <th>音频播放</th>
          <th>原始转录</th>
          <th>最终结果</th>
          <th>Review</th>
        </tr>
      </thead>
      <tbody id="rows"></tbody>
    </table>
  </main>
  <script>
    let samples = [];

    const rows = document.getElementById("rows");
    const stats = document.getElementById("stats");
    const statusEl = document.getElementById("status");

    function escapeHtml(value) {
      return String(value ?? "")
        .replaceAll("&", "&amp;")
        .replaceAll("<", "&lt;")
        .replaceAll(">", "&gt;")
        .replaceAll('"', "&quot;");
    }

    function render() {
      rows.innerHTML = samples.map((sample, index) => `
        <tr data-id="${escapeHtml(sample.id)}">
          <td class="audio-cell">
            <audio controls preload="none" src="${escapeHtml(sample.audio_url)}"></audio>
            <div class="meta">#${index + 1} · ${escapeHtml(sample.id)}</div>
            <div class="meta">${escapeHtml(sample.created_at)}${sample.duration_sec ? ` · ${sample.duration_sec.toFixed(1)}s` : ""}</div>
          </td>
          <td class="text-cell">${escapeHtml(sample.asr_text)}</td>
          <td class="text-cell">${escapeHtml(sample.final_text)}</td>
          <td class="remove-cell">
            <label><input type="checkbox" data-exclude="${escapeHtml(sample.id)}">剔除</label>
          </td>
        </tr>
      `).join("");
      document.querySelectorAll("input[data-exclude]").forEach((checkbox) => {
        checkbox.addEventListener("change", updateStats);
      });
      updateStats();
    }

    function selectedIds() {
      const excluded = new Set(
        [...document.querySelectorAll("input[data-exclude]:checked")]
          .map((checkbox) => checkbox.dataset.exclude)
      );
      return {
        excluded_ids: [...excluded],
        kept_ids: samples.map((sample) => sample.id).filter((id) => !excluded.has(id)),
      };
    }

    function updateStats() {
      const { kept_ids, excluded_ids } = selectedIds();
      document.querySelectorAll("tr[data-id]").forEach((row) => {
        row.classList.toggle("excluded", excluded_ids.includes(row.dataset.id));
      });
      stats.textContent = `候选 ${samples.length} 条，保留 ${kept_ids.length} 条，剔除 ${excluded_ids.length} 条`;
    }

    document.getElementById("keepAll").addEventListener("click", () => {
      document.querySelectorAll("input[data-exclude]").forEach((checkbox) => {
        checkbox.checked = false;
      });
      updateStats();
    });

    document.getElementById("save").addEventListener("click", async () => {
      statusEl.textContent = "Saving...";
      const response = await fetch("/api/save", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(selectedIds()),
      });
      const payload = await response.json();
      if (!response.ok || !payload.ok) {
        statusEl.textContent = payload.error || "Save failed";
        return;
      }
      statusEl.textContent = `已保存 ${payload.kept_count} 条到 ${payload.output_dir}`;
    });

    fetch("/api/samples")
      .then((response) => response.json())
      .then((payload) => {
        samples = payload.samples;
        render();
      })
      .catch((error) => {
        stats.textContent = `Load failed: ${error}`;
      });
  </script>
</body>
</html>
"""


if __name__ == "__main__":
    raise SystemExit(main())
