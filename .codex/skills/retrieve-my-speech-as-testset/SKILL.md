---
name: retrieve-my-speech-as-testset
description: Retrieve local-asr-qwen archived speech and build an ASR regression test set in this mlx-audio repo. Use when the user wants to review accumulated speech samples in a LAN browser UI and save kept samples as a manifest-backed test set.
---

# Retrieve My Speech As Testset

## Workflow

1. Confirm the repo-local review tool exists:

   ```bash
   test -f mlx_audio/stt/local_asr_qwen_review.py
   uv run local-asr-qwen-review --help
   ```

   Completion criterion: both commands succeed. If either fails, stop and explain that this repo-local skill expects `local-asr-qwen-review` in `mlx-audio`.

2. Locate the archive root. Prefer an explicit user path; otherwise inspect `~/.config/local-asr-qwen/config.json` for `daemon.archive_dir`; otherwise use `~/.local/share/local-asr-qwen/runs`. Completion criterion: an archive root is identified and exists.

3. Estimate archive size before serving:

   ```bash
   find <archive-root> -name metadata.json | wc -l
   ```

   Treat this as a rough count only; the review tool decides validity by requiring archive metadata, audio, `asr.txt`, and `final.txt`. Default limit is 100. Completion criterion: you know whether the archive is probably smaller than the requested limit.

4. Choose a LAN port. Default to `9876`, then check it:

   ```bash
   lsof -nP -iTCP:9876 -sTCP:LISTEN
   ```

   If the listener is a stale `local-asr-qwen-review` server from this workflow, stop that session or process. If the listener is unrelated, choose another port and tell the user which one. Completion criterion: the selected port is free or intentionally reused by this workflow.

5. Start the review server on the LAN interface:

   ```bash
   uv run local-asr-qwen-review serve --limit 100 --host 0.0.0.0 --port 9876
   ```

   Add `--archive-dir <archive-root>` when using a non-default archive. Add `--output-dir <path>` only when the user asks for a stable output path. Completion criterion: the server prints `serving N samples` and an output directory.

6. Discover the Mac's LAN address:

   ```bash
   ifconfig | rg "inet "
   hostname
   scutil --get LocalHostName
   ```

   Prefer a private LAN IP such as `192.168.x.x`, `10.x.x.x`, or `172.16-31.x.x`. Also offer `<LocalHostName>.local` when available.

7. Give the user the browser URL, candidate count, and output directory printed by the server. Use the LAN URL, not `0.0.0.0`, for example `http://192.168.31.78:9876/`. If the server reports fewer than the requested limit, say the exact reported count.

8. Keep the server session running until the user is done or asks to stop it. If the user clicks save, the tool writes `manifest.jsonl`, `manifest.csv`, `review.json`, and copied audio under the printed output directory.

## Defaults

- Sample selection: newest valid archive samples first.
- Sample limit: 100 unless the user specifies another count.
- Review server host: `0.0.0.0` so LAN hosts can connect.
- Review server port: `9876` unless occupied or user-specified.
- Reference text for the ASR test set: `final.txt` from the archive.

## Safety

Expose the server only on trusted local networks. The review UI serves archived audio and writes selected samples to disk.
