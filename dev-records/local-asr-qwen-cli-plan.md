# local-asr-qwen CLI Development Plan

Date: 2026-06-19

## Goal

Build a local Qwen ASR command-line tool for Hermes Agent running on this Mac.

The first version should be simple and reliable:

```bash
local-asr-qwen transcribe --input input.wav --output transcript.txt --language zh
```

The output contract is optimized for command-based agent integration:

- The transcript file contains only the final transcript text.
- If stdout is used, stdout contains only the final transcript text.
- Logs, timing, warnings, and errors go to stderr.
- No JSON, timestamps, or debug text should enter Hermes user-message context
  unless explicitly requested.

Performance is judged by hands-on use first, not fixed numeric targets. The
first milestone is a reliable Hermes command contract; daemon-based latency
optimization comes later.

## Non-Goals For Phase 1

- No realtime microphone streaming.
- No streaming audio input. This CLI handles complete audio files only.
- No forced alignment by default.
- No default postprocessing that changes ASR text.
- No rich TUI/full-screen terminal interface.

Daemon support has been implemented in this feature so Hermes can call a thin
shim/client without knowing about `uv`, MLX, or the Qwen runtime.

## Hermes Contract

Recommended Hermes provider command:

```yaml
stt:
  provider: local-asr-qwen
  providers:
    local-asr-qwen:
      type: command
      command: "local-asr-qwen transcribe --input {input_path} --output {output_path} --language {language}"
      format: txt
      language: zh
      timeout: 300
```

Equivalent stdout form:

```bash
local-asr-qwen transcribe --input input.wav --language zh
```

stdout:

```text
今天下午三点我们讨论一下新的 ASR 接口设计。
```

Rules:

- `--output` present: write final transcript to the output file; stdout should
  remain empty unless a future explicit option changes that.
- `--output` absent: write final transcript to stdout.
- All diagnostics go to stderr.
- stdout from lower-level libraries must be redirected to stderr while ASR and
  postprocessing run.
- Non-zero exit code means transcription failed.

## Phase 1 Pipeline

Phase 1 is a complete-file batch transcription pipeline. Hermes provides a
finished audio file, and this CLI returns a finished transcript. It does not
implement realtime streaming or streaming input.

```text
complete audio file
  -> AudioLoader
  -> AudioSegmenter
  -> SegmentTranscriber
  -> TranscriptMerger
  -> asr_text
  -> PostProcessor
  -> final_text
  -> output file or stdout
  -> RoundsArchive
```

In Phase 1:

- `asr_text == final_text`
- `postprocess_enabled == false`
- chunked and non-chunked audio use the same pipeline shape
- the default model should be `models/Qwen3-ASR-0.6B-8bit` when available
- otherwise fall back to `mlx-community/Qwen3-ASR-0.6B-8bit`

Language mapping:

- `zh` -> `Chinese`
- `en` -> `English`
- `ja` -> `Japanese`
- `ko` -> `Korean`
- `auto`, empty, or omitted -> omit language and let the model detect it

### Chunk Pipeline

Long audio must be handled outside the model call by splitting the complete
input file into chunks, transcribing chunks, then merging the chunk transcripts.

Phase 1 should use a simple fixed-window segmenter:

```text
chunk_seconds = 30
chunk_overlap_seconds = 2
```

Example:

```text
0-30
28-58
56-86
...
```

Recommended CLI flags:

```bash
--chunk-seconds 30
--chunk-overlap-seconds 2
--no-chunk
```

The exact defaults can be adjusted during hands-on testing, but the pipeline
should be modular from the start.

### Segment Transcriber

Phase 1 should use a sequential segment transcriber:

```text
SequentialSegmentTranscriber
```

The interface should preserve future room for prefetch and bounded concurrency:

```text
SegmentTranscriber.transcribe(chunks) -> chunk_transcripts
```

Design requirements:

- `AudioChunk` has a stable `index`, `start_sec`, and `end_sec`.
- `ChunkTranscript` keeps the original chunk `index`.
- `TranscriptMerger` must preserve original chunk order, even if future
  transcribers run chunks concurrently.
- First implementation should not expose a user-facing concurrency flag.
- Future implementations may add prefetch, bounded concurrency, or daemon-side
  batch transcription without changing the Hermes CLI contract.

### Transcript Merger

Phase 1 should use a conservative merger:

```text
NewlineTranscriptMerger
```

It joins chunk transcripts in index order, separated by blank lines or newlines.
It should not attempt aggressive fuzzy deduplication in Phase 1. Overlap-aware
deduplication, punctuation smoothing, or LLM-assisted merging can be added
later.

Postprocessing receives the merged ASR text, not individual chunk text.

## Future Pipeline With Postprocessing

Postprocessing should be exposed as one module, not multiple public
postprocessor modes.

The CLI may later accept:

```bash
local-asr-qwen transcribe --input input.wav --output transcript.txt --postprocess
```

Internally, the single postprocessor can perform multiple steps:

```text
asr_text
  -> remove or smooth filler words
  -> improve formatting
  -> optionally call an LLM API
  -> final_text
```

The user-facing model should remain:

```text
ASR -> one postprocessor -> final text
```

This keeps the pipeline extensible without exposing implementation details such
as rule-based cleanup vs. LLM-based cleanup.

Postprocessing requirements:

- Must preserve the transcript-only stdout contract.
- Must store both raw ASR text and final text when archiving is enabled.
- Must be possible to disable.
- LLM API failures should not silently produce misleading output; the tool
  should fall back to raw ASR text by default, emit clear stderr diagnostics,
  and mark the fallback in metadata.

## Rounds Archive

The tool should archive each successful transcription round for later review,
test-set construction, or training data preparation.

Example:

```bash
local-asr-qwen transcribe \
  --input input.wav \
  --output transcript.txt \
  --language zh
```

Rounds Archive is enabled by default.

Default archive root:

```text
~/.local/share/local-asr-qwen/runs
```

Example run directory:

```text
~/.local/share/local-asr-qwen/runs/2026/06/19/20260619-153012-a8f4c2/
  input.wav
  chunks.json
  asr.txt
  final.txt
  metadata.json
```

The archive is written after a successful round, not incrementally while ASR or
postprocessing is running. Failed rounds do not need to be archived in Phase 1.

The archive is a side effect only. It must not change the Hermes output
contract.

### Archive Audio Modes

Suggested option:

```bash
--archive-audio copy|link|none
```

Phase 1 should implement `copy` only. `link` and `none` can be added later if
storage pressure or workflow changes make them useful.

Modes:

- `copy`: copy the input audio into the archive. Best for durable datasets.
- `link`: store a symlink or hard link where practical. Saves space, less
  durable.
- `none`: store only text and metadata.

Recommended default when `--archive` is enabled:

```text
copy
```

Reason: the main purpose is dataset accumulation, and durable records are more
valuable than saving disk space.

### Metadata

`metadata.json` should contain structured information such as:

```json
{
  "id": "20260619-153012-a8f4c2",
  "created_at": "2026-06-19T15:30:12+08:00",
  "input_path": "/path/to/input.wav",
  "archived_audio": "input.wav",
  "audio_duration_sec": 12.34,
  "sample_rate": 16000,
  "channels": 1,
  "language_requested": "zh",
  "language_normalized": "Chinese",
  "model": "models/Qwen3-ASR-0.6B-8bit",
  "asr_text": "原始 ASR 输出",
  "final_text": "后处理后的最终文本",
  "chunk_count": 1,
  "merge_strategy": "newline",
  "postprocess_enabled": false,
  "postprocess": {
    "enabled": false,
    "status": "skipped",
    "fallback": null
  },
  "timing": {
    "total_sec": 0.84,
    "asr_sec": 0.81,
    "postprocess_sec": 0.0
  }
}
```

The exact schema can evolve, but the first version should already distinguish:

- raw ASR transcript
- final transcript
- chunk count and merge strategy
- model
- language
- audio metadata
- timing
- archive audio path or mode

Phase behavior:

- Phase 1 writes the ASR transcript as the final transcript.
- Phase 1 stores the full ASR text in `asr.txt`, `final.txt`, and metadata.
- Phase 1 writes `chunks.json`, even when the input produces only one chunk.
- Phase 2 keeps `asr.txt` as raw ASR output and writes postprocessed text to
  `final.txt`.
- Metadata includes the full ASR and final transcript text even though this
  duplicates the text files.

`chunks.json` should contain ordered chunk-level records:

```json
[
  {
    "index": 0,
    "start_sec": 0.0,
    "end_sec": 30.0,
    "text": "第一块 ASR 输出",
    "status": "success",
    "timing": {
      "asr_sec": 0.42
    }
  }
]
```

Future parallel transcribers may complete chunks out of order, but
`chunks.json`, merged ASR text, and final text must preserve original chunk
order.

## Configuration

The first version can work entirely through CLI flags.

Later, add a config file:

```text
~/.config/local-asr-qwen/config.yaml
```

Possible config:

```yaml
model: models/Qwen3-ASR-0.6B-8bit
language: zh

postprocess:
  enabled: false
  provider: none

archive:
  enabled: true
  dir: ~/.local/share/local-asr-qwen/runs
  audio: copy

chunking:
  enabled: true
  seconds: 30
  overlap_seconds: 2

daemon:
  enabled: false
```

Precedence:

```text
CLI flags > environment variables > config file > built-in defaults
```

## Runtime Environment And Deployment

Hermes Agent does not need its own Python environment. It only needs to be able
to execute a command that satisfies the transcript contract.

### Direct Mode Without Daemon

`local-asr-qwen transcribe --direct` is a Python console script path. The
command depends on the Python environment where `mlx-audio`, MLX, and the Qwen
ASR dependencies are installed.

Development-friendly Hermes command:

```yaml
command: "cd /Users/tangyumini/Repo/mlx-audio && uv run local-asr-qwen transcribe --input {input_path} --output {output_path} --language {language}"
```

This does not require Hermes to manage Python packages itself, but it does
require:

- `uv` is installed on the machine.
- the repository path is stable.
- the project dependencies are installed or resolvable by `uv`.
- each direct-mode call still pays normal process startup and direct model
  invocation costs.

For a cleaner local install, expose the console script on `PATH`:

```yaml
command: "local-asr-qwen transcribe --input {input_path} --output {output_path} --language {language}"
```

In this form, Hermes still does not own a Python environment. The
`local-asr-qwen` executable is bound to the Python environment that installed
the console script.

### Daemon Runtime

The daemon owns the heavy Python/MLX/Qwen runtime:

```text
daemon
  -> launched from its own uv/.venv environment
  -> loads MLX and Qwen ASR
  -> keeps the model warm
  -> writes Rounds Archive server-side

Hermes
  -> invokes local-asr-qwen transcribe
  -> thin client forwards input/output parameters to daemon
```

Hermes should not need to know about MLX, model paths, Python dependencies, or
`uv`. It should only need a working `local-asr-qwen` client command.

The current shim is a Python standard-library socket client. Later, if startup
overhead matters, the client can become a smaller wrapper, shell script, or
compiled binary that only speaks the daemon protocol.

## Daemon

Daemon support is implemented in this feature.

Target external contract should not change:

```bash
local-asr-qwen transcribe --input input.wav --output transcript.txt --language zh
```

Internally, the command can later route to a daemon:

```text
Hermes
  -> local-asr-qwen transcribe
    -> daemon client
      -> local daemon with warm Qwen ASR model
      -> transcript response
```

Daemon commands:

```bash
local-asr-qwen daemon start
local-asr-qwen daemon stop
local-asr-qwen daemon status
local-asr-qwen daemon install-shim --path ~/.local/bin/local-asr-qwen
```

Recommended daemon behavior:

- load model once
- warm up once
- listen on a Unix domain socket
- process one transcription at a time initially
- keep Hermes-facing output unchanged
- own Rounds Archive persistence on the daemon/server side

Current daemon concurrency model:

- local Unix domain socket ASR server
- single worker
- one ASR pipeline runs at a time
- socket backlog may queue a small number of pending connections
- no worker pool
- no parallel model inference
- no explicit queue status API yet

This is intentional for the current version. It avoids concurrent access to the
same MLX/Qwen model instance and avoids unnecessary Metal/unified-memory
contention.

Known concurrency risks:

- a long audio file can block later short requests
- too many simultaneous clients can exceed the socket backlog
- Hermes can hit its command timeout while waiting behind earlier work

Future concurrency work should first add an explicit daemon task queue, queue
status, timeout, and cancellation. Do not jump directly to parallel model
inference unless model/thread safety and memory pressure are measured.

Possible paths on macOS:

```text
socket: ~/Library/Application Support/local-asr-qwen/local-asr-qwen.sock
pid:    ~/Library/Application Support/local-asr-qwen/local-asr-qwen.pid
log:    ~/Library/Logs/local-asr-qwen/daemon.log
```

For production use with Hermes, later add optional `launchd` integration.

The CLI client should stay thin. The daemon/server owns Rounds Archive writing,
because it has the warm model context, internal timing, postprocessing status,
and final transcript state.

Recommended Hermes command after installing the shim:

```yaml
command: "local-asr-qwen transcribe --input {input_path} --output {output_path} --language {language}"
```

The shim should only use Python standard-library socket code and talk to the
daemon over the Unix domain socket. It should not import MLX, Qwen, or
`mlx-audio`, and it should not require Hermes to run `uv`.

## Proposed Implementation Order

1. Add `local-asr-qwen transcribe`.
2. Enforce stdout/stderr contract.
3. Add language normalization.
4. Add `AudioLoader`, fixed-window `AudioSegmenter`, sequential
   `SegmentTranscriber`, and `NewlineTranscriptMerger`.
5. Add direct Qwen ASR invocation inside the segment transcriber.
6. Add `--output` file writing.
7. Add default-on Rounds Archive writing for successful rounds, including
   `chunks.json`.
8. Add tests for the command contract without loading the real model.
9. Run a real local smoke test with `models/Qwen3-ASR-0.6B-8bit`.
10. Add the single postprocessor abstraction, initially disabled.
11. Implement the daemon behind the same external command.

## TDD Test Plan

Development should proceed test-first where practical. Most tests should avoid
loading the real MLX model by using a fake ASR runner. Real model tests should
be explicit smoke tests only.

### Test Structure

Suggested test file:

```text
mlx_audio/stt/tests/test_local_asr_qwen_cli.py
```

The implementation should be structured so tests can inject fakes for:

- ASR runner
- audio loader
- audio segmenter
- transcript merger
- postprocessor
- clock/id generation for archive paths
- audio metadata reader

This keeps command-contract and archive behavior testable without expensive
model loading.

### Command Contract Tests

1. `transcribe` writes transcript to stdout when `--output` is omitted.
   - stdout equals final transcript plus one trailing newline.
   - stderr is empty unless verbose or fake diagnostics are emitted.
   - exit code is 0.

2. `transcribe` writes transcript to `--output` when provided.
   - output file contains final transcript text only.
   - stdout is empty.
   - exit code is 0.

3. lower-level stdout is redirected to stderr.
   - fake ASR runner prints noisy text to stdout.
   - command stdout still contains only final transcript or remains empty when
     `--output` is used.
   - noisy text appears in stderr.

4. failed ASR exits non-zero.
   - fake ASR runner raises an exception.
   - stdout is empty.
   - stderr contains an actionable error message.
   - no Rounds Archive is written.

5. verbose diagnostics go to stderr only.
   - `--verbose` may write timing/model details to stderr.
   - stdout contract remains unchanged.

### Language Normalization Tests

1. `--language zh` maps to `Chinese`.
2. `--language en` maps to `English`.
3. `--language ja` maps to `Japanese`.
4. `--language ko` maps to `Korean`.
5. omitted language passes `None` to ASR.
6. `--language auto` passes `None` to ASR.
7. full Qwen language names such as `Chinese` pass through unchanged.

### Rounds Archive Tests

1. archive is enabled by default.
   - successful command creates one run directory under the archive root.
   - run directory contains copied input audio, `chunks.json`, `asr.txt`,
     `final.txt`, and `metadata.json`.

2. Phase 1 writes identical ASR and final text.
   - `asr.txt` equals fake ASR output.
   - `final.txt` equals fake ASR output.
   - metadata `asr_text` equals metadata `final_text`.
   - metadata `postprocess_enabled` is false.

3. archive copies audio in Phase 1.
   - archived audio file exists.
   - archived audio content matches input audio content.
   - metadata records the archived audio filename and original absolute input
     path.

4. archive is written only after success.
   - failed ASR creates no run directory.

5. archive does not alter main output.
   - stdout/output file behavior is identical with archive enabled.

6. archive metadata includes required fields.
   - id
   - created_at
   - input_path
   - archived_audio
   - audio_duration_sec
   - sample_rate
   - channels
   - language_requested
   - language_normalized
   - model
   - chunk_count
   - merge_strategy
   - asr_text
   - final_text
   - postprocess status
   - timing

7. archive path generation is deterministic under injected clock/id.
   - tests should not depend on wall-clock time.

8. `chunks.json` is written for single-chunk and multi-chunk inputs.
   - chunk entries are ordered by chunk index.
   - each entry includes index, start/end seconds, text, status, and timing.

### Chunk Pipeline Tests

1. short audio produces one chunk.
   - audio shorter than `--chunk-seconds` yields one `AudioChunk`.
   - chunk starts at 0.0 and ends at the audio duration.

2. long audio uses fixed-window chunking.
   - with `chunk_seconds=30` and `chunk_overlap_seconds=2`, chunks are
     `0-30`, `28-58`, `56-86`, etc.
   - final chunk ends at the audio duration.

3. `--no-chunk` forces one chunk.
   - even long audio is passed as one chunk.

4. invalid chunk settings fail clearly.
   - `chunk_seconds <= 0` fails.
   - `chunk_overlap_seconds < 0` fails.
   - `chunk_overlap_seconds >= chunk_seconds` fails.

5. sequential segment transcriber calls ASR once per chunk.
   - calls preserve chunk order.
   - each call receives chunk index and timing metadata.

6. merger preserves chunk order.
   - if fake transcripts are provided out of order, merged text is ordered by
     chunk index.

7. Phase 1 merger uses conservative newline joining.
   - no fuzzy deduplication is attempted.

8. chunk ASR failure fails the whole command.
   - stdout is empty.
   - stderr contains the chunk index and error.
   - no Rounds Archive is written.

### Postprocessor Interface Tests

Phase 1 can add the abstraction while keeping it disabled.

1. default postprocessing is disabled.
   - final text equals ASR text.
   - metadata marks postprocess as skipped.

2. enabled postprocessor can transform text.
   - fake postprocessor returns modified final text.
   - output file/stdout uses final text.
   - `asr.txt` preserves raw ASR text.
   - `final.txt` contains transformed text.
   - metadata contains both full text fields.

3. postprocessor failure falls back to raw ASR by default.
   - fake postprocessor raises.
   - command exit code is 0.
   - output file/stdout uses raw ASR text.
   - stderr includes fallback diagnostics.
   - metadata marks postprocess status as failed and fallback as `asr_text`.

4. postprocessor receives merged ASR text.
   - fake multi-chunk ASR produces multiple chunk transcripts.
   - merger combines them first.
   - postprocessor input is the merged text, not per-chunk text.

### CLI Parsing Tests

1. missing `transcribe --input` exits non-zero with argparse usage on stderr.
2. unknown subcommand exits non-zero.
3. `--archive-dir` overrides the default archive root.
4. Phase 1 rejects archive audio modes other than `copy` if the option exists.
5. model can be overridden with `--model`.
6. `--chunk-seconds`, `--chunk-overlap-seconds`, and `--no-chunk` parse
   correctly.

### Real Model Smoke Tests

Real model tests should not run in the default unit-test suite.

Use an environment variable gate:

```text
LOCAL_ASR_QWEN_RUN_SMOKE=1
```

Smoke test:

```bash
uv run local-asr-qwen transcribe \
  --input examples/voice_prompts/en_woman.wav \
  --output /tmp/local-asr-qwen-smoke.txt \
  --language en
```

Expected:

- command exits 0
- output file is non-empty
- stdout is empty
- transcript is plausible for the sample
- Rounds Archive creates a successful round

### Regression Tests For Daemon Work

Daemon support must preserve these external contracts:

- `local-asr-qwen transcribe` output behavior
- Rounds Archive metadata schema
- postprocessor fallback behavior
- language normalization

Daemon implementation must preserve these tests. The backend can change from
direct ASR to daemon client/server, but Hermes-facing behavior should remain
stable.

## Acceptance Criteria For Phase 1

- Hermes-style command writes a plain transcript file.
- stdout remains clean when `--output` is used.
- stdout contains only transcript text when `--output` is omitted.
- stderr may contain logs only when verbose or on error.
- lower-level stdout is redirected to stderr during ASR and postprocessing.
- `zh` maps to Qwen language `Chinese`.
- local model path works.
- complete-file input is processed through the modular chunk pipeline.
- short audio and long audio both produce ordered chunk records.
- `TranscriptMerger` preserves original chunk order.
- Rounds Archive is enabled by default for successful rounds.
- Rounds Archive stores:
  - input audio according to selected archive mode
  - `chunks.json`
  - `asr.txt`
  - `final.txt`
  - `metadata.json`
- Rounds Archive does not alter the main output.

## Open Decisions

None for Phase 1.

## Decisions

- Rounds Archive defaults to enabled.
- Rounds Archive is written after successful rounds, not incrementally.
- Failed rounds do not need to be archived in Phase 1.
- Metadata includes full ASR and final transcript text.
- Output file writes do not need atomic temp-file rename in Phase 1.
- Lower-level stdout must be redirected to stderr during ASR and postprocessing.
- Postprocessing failure defaults to raw-ASR fallback with clear stderr
  diagnostics and metadata marking the fallback.
- The archive is called Rounds Archive.
- No CLI-managed human revision workflow in this phase.
- Future daemon/server should own archive persistence.
- Phase 1 supports archive audio copy only.
- Daemon-backed transcription is the recommended runtime for Hermes.
- This CLI handles complete audio files only; no streaming input in this tool.
- Chunking is a first-class module in the pipeline.
- Phase 1 uses fixed-window chunking and conservative newline merging.
- Phase 1 uses sequential segment transcription, while interfaces preserve
  future prefetch and bounded-concurrency options.
