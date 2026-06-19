# local-asr-qwen CLI README

Date: 2026-06-19

## Purpose

`local-asr-qwen` is a local ASR command for Hermes Agent.

Hermes should treat it as a command-line speech-to-text provider:

```bash
local-asr-qwen transcribe --input input.wav --output transcript.txt --language zh
```

The transcript contract is strict:

- stdout is transcript-only when `--output` is omitted.
- stdout is empty when `--output` is provided.
- logs and errors go to stderr.
- daemon mode keeps Qwen ASR loaded so Hermes does not need to know about
  Python, MLX, model paths, or `uv`.

## Current Status

Implemented and smoke-tested:

- daemon start/status/stop
- lightweight shim installation
- daemon-backed `transcribe`
- direct fallback mode
- default-on Rounds Archive
- fixed-window chunk pipeline with `--chunk-seconds 30`
- daemon-side JSON config
- optional LLM postprocess module
- hotwords text file for postprocess
- Ollama `/api/chat` smoke test with `qwen3.5:4b`
- real local smoke test with `examples/voice_prompts/en_woman.wav`

## Recommended Runtime Model

Use daemon mode for Hermes.

```text
Hermes Agent
  -> local-asr-qwen shim/client
    -> Unix domain socket
      -> local-asr-qwen daemon
        -> Qwen ASR model
        -> optional LLM postprocess
        -> Rounds Archive
```

The daemon runs from the project Python/uv environment. The shim/client is a
small Python standard-library script that only talks to the daemon socket.

## Concurrency Model

The current daemon is a local single-worker ASR server.

It listens on a Unix domain socket and handles requests serially:

```text
client connects
  -> socket backlog may queue briefly
  -> daemon accepts one request
  -> daemon runs ASR pipeline to completion
  -> daemon writes Rounds Archive
  -> daemon returns transcript
  -> daemon accepts next request
```

Current behavior:

- one ASR request runs at a time
- additional requests wait at the socket/backlog level
- no worker pool
- no parallel model inference
- no explicit queue status API yet

This is intentional for the first daemon version. It avoids concurrent access
to the same MLX/Qwen model instance and avoids Metal/unified-memory contention.

Risks under concurrent load:

- a long audio file can block later short requests
- too many simultaneous clients can exceed the socket backlog
- Hermes can hit its command timeout while waiting behind earlier work

Recommended usage today:

```text
single local Hermes Agent / occasional ASR requests
```

If real concurrency becomes necessary, prefer adding an explicit daemon task
queue, queue status, timeout, and cancellation before attempting parallel model
inference.

## Start The Daemon

From the repository root:

```bash
uv run local-asr-qwen daemon start
```

Default paths:

```text
socket: ~/Library/Application Support/local-asr-qwen/local-asr-qwen.sock
pid:    ~/Library/Application Support/local-asr-qwen/local-asr-qwen.pid
log:    ~/Library/Logs/local-asr-qwen/daemon.log
archive: ~/.local/share/local-asr-qwen/runs
model: models/Qwen3-ASR-0.6B-8bit when available
```

Check status:

```bash
uv run local-asr-qwen daemon status
```

Stop daemon:

```bash
uv run local-asr-qwen daemon stop
```

Foreground debug mode:

```bash
uv run local-asr-qwen daemon start --foreground
```

For background daemon logs, use the log file shown below.

## Config File

Create starter config files:

```bash
uv run local-asr-qwen config init
```

Default config:

```text
~/.config/local-asr-qwen/config.json
```

Default hotwords file:

```text
~/.config/local-asr-qwen/hotwords.txt
```

The config is daemon-side only. The thin client/shim does not read it.

If you change `daemon.socket_path`, reinstall the shim because the socket path
is baked into the shim at install time.

Start with an explicit config:

```bash
uv run local-asr-qwen daemon start --config ~/.config/local-asr-qwen/config.json
```

## LLM Postprocess With Ollama

Recommended local Ollama config:

```json
{
  "postprocess": {
    "enabled": true,
    "provider": "ollama",
    "base_url": "http://127.0.0.1:11434/api/chat",
    "model": "qwen3.5:4b",
    "api_key": "",
    "temperature": 0.3,
    "thinking_enabled": false,
    "timeout_seconds": 30,
    "hotwords_path": "~/.config/local-asr-qwen/hotwords.txt"
  }
}
```

Why `/api/chat`:

- Ollama also exposes `/v1/chat/completions`.
- For Qwen3.5, `/api/chat` supports `"think": false`, which keeps postprocess
  output cleaner.
- The postprocess module maps `thinking_enabled` to Ollama's `think` field when
  `base_url` ends with `/api/chat`.
- Keep `thinking_enabled: false` for faster, cleaner transcript cleanup. Set it
  to `true` only if you want the Ollama model to reason before producing the
  final cleaned text.

Installed local models verified:

```text
qwen3.5:4b
qwen3.5:9b
```

Use `qwen3.5:4b` first for lower latency.

Important behavior:

- `postprocess.enabled: true` only enables daemon capability.
- The client must still pass `--postprocess` for a request to run LLM
  postprocess.
- Empty ASR transcripts skip the LLM call.
- If postprocess fails, the daemon falls back to raw ASR text and records the
  failure in Rounds Archive metadata.

Hermes command with postprocess:

```bash
local-asr-qwen transcribe --input {input_path} --output {output_path} --language {language} --postprocess
```

Hotwords file format:

```text
# One hotword per line.
Hermes Agent
local-asr-qwen
Qwen3-ASR
MLX Audio
```

## Install The Client Shim

Install the lightweight client command:

```bash
uv run local-asr-qwen daemon install-shim --path ~/.local/bin/local-asr-qwen
```

Make sure `~/.local/bin` is on `PATH` for Hermes.

For an interactive zsh shell:

```bash
export PATH="$HOME/.local/bin:$PATH"
```

To keep it across new shells:

```bash
echo 'export PATH="$HOME/.local/bin:$PATH"' >> ~/.zshrc
```

Verify:

```bash
which local-asr-qwen
```

If Hermes is launched outside your interactive shell, make sure its launch
environment also includes `~/.local/bin` on `PATH`. Otherwise, use the absolute
shim path in the Hermes command.

The shim does not import `mlx-audio`, MLX, or Qwen. It only sends requests to
the daemon socket.

After installing the shim, Hermes can call:

```bash
local-asr-qwen transcribe --input input.wav --output transcript.txt --language zh
```

## Hermes Configuration

Recommended provider config:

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

Recommended stricter config:

```yaml
stt:
  provider: local-asr-qwen
  providers:
    local-asr-qwen:
      type: command
      command: "local-asr-qwen transcribe --require-daemon --input {input_path} --output {output_path} --language {language}"
      format: txt
      language: zh
      timeout: 300
```

`--require-daemon` is recommended for Hermes because it fails clearly if the
daemon is down instead of falling back to slower direct mode.

Use `zh` for Chinese and `en` for English.

Language aliases:

```text
zh -> Chinese
en -> English
ja -> Japanese
ko -> Korean
auto / omitted -> model auto-detect
```

If `--language` is omitted, the daemon sends no language to Qwen ASR. This is
the same as `--language auto`.

## Demo

1. Start daemon:

```bash
uv run local-asr-qwen daemon start
```

2. Install shim:

```bash
uv run local-asr-qwen daemon install-shim --path ~/.local/bin/local-asr-qwen
```

3. Run transcription through the shim:

```bash
local-asr-qwen transcribe \
  --input examples/voice_prompts/en_woman.wav \
  --output /tmp/local-asr-qwen-demo.txt \
  --language en
```

4. Read transcript:

```bash
cat /tmp/local-asr-qwen-demo.txt
```

Expected style:

```text
The radio quietly played a familiar song. Outside, rain tapped against the window in a steady rhythm. Coffee cooled slowly in a ceramic mug. Somewhere down the hall, a door clicked shut.
```

## Direct Mode

Direct mode runs ASR in the current command process. It is useful for debugging
but not recommended for Hermes because it pays process/model startup costs.

```bash
uv run local-asr-qwen transcribe \
  --direct \
  --input examples/voice_prompts/en_woman.wav \
  --output /tmp/direct.txt \
  --language en
```

Require daemon and fail if unavailable:

```bash
local-asr-qwen transcribe \
  --require-daemon \
  --input input.wav \
  --output transcript.txt \
  --language zh
```

## Important CLI Options

```bash
local-asr-qwen transcribe \
  --input input.wav \
  --output transcript.txt \
  --language zh \
  --chunk-seconds 30 \
  --chunk-overlap-seconds 2
```

Options:

- `--input`: required audio file path.
- `--output`: transcript file path. If omitted, transcript goes to stdout.
- `--language`: `zh`, `en`, `ja`, `ko`, full Qwen language name, or omitted.
- `--chunk-seconds`: fixed chunk length. Default: `30`.
- `--chunk-overlap-seconds`: chunk overlap. Default: `2`.
- `--no-chunk`: force a single chunk.
- `--postprocess`: request daemon-side LLM postprocess for this transcription.
- `--archive-dir`: override Rounds Archive root.
- `--direct`: bypass daemon.
- `--require-daemon`: fail instead of falling back to direct mode.

## Rounds Archive

Rounds Archive is enabled by default and is written by the daemon/server.

Default root:

```text
~/.local/share/local-asr-qwen/runs
```

Example:

```text
~/.local/share/local-asr-qwen/runs/2026/06/19/20260619-153012-a8f4c2/
  input.wav
  chunks.json
  asr.txt
  final.txt
  metadata.json
```

Files:

- `input.wav`: copied input audio.
- `chunks.json`: chunk-level ASR records.
- `asr.txt`: raw merged ASR transcript.
- `final.txt`: final transcript returned to Hermes.
- `metadata.json`: model, language, timing, audio metadata, ASR text, final text.

Without postprocess:

```text
asr.txt == final.txt
postprocess_enabled == false
```

With postprocess:

```text
asr.txt      raw merged ASR transcript
final.txt    postprocessed final text
metadata.json postprocess status and non-secret LLM metadata
```

API keys are not written into archive metadata.

## Troubleshooting

Daemon not running:

```bash
uv run local-asr-qwen daemon status
uv run local-asr-qwen daemon start
```

Hermes cannot find `local-asr-qwen`:

```bash
uv run local-asr-qwen daemon install-shim --path ~/.local/bin/local-asr-qwen
echo $PATH
```

Check daemon logs:

```bash
tail -f ~/Library/Logs/local-asr-qwen/daemon.log
```

Test without daemon:

```bash
uv run local-asr-qwen transcribe --direct --input input.wav --output transcript.txt --language zh
```

Use a custom socket:

```bash
uv run local-asr-qwen daemon start --socket-path /tmp/local-asr-qwen.sock
local-asr-qwen transcribe --socket-path /tmp/local-asr-qwen.sock --input input.wav --output transcript.txt
```

If using the installed shim, remember that it is generated with the socket path
from install time.
