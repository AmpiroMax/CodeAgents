# /// script
# requires-python = ">=3.10"
# dependencies = ["deepseek-harness-sdk==0.2.2rc2"]
# ///
"""One opt-in DSH bench turn against local Ollama. Emits the root tool events as JSON."""

import argparse
import json
import os
import signal
import tempfile
import time
from contextlib import closing
from pathlib import Path


def run(model: str, port: int, prompt: str) -> dict:
    from deepseek_harness import DeepSeekHarness

    if not 1 <= port <= 65535:
        raise ValueError("port must be in 1..65535")
    if model.lower().endswith((":cloud", "-cloud")):
        raise ValueError("use a locally installed model")

    started = time.monotonic()
    with tempfile.TemporaryDirectory(prefix="dsh-bench-") as temp:
        root = Path(temp).resolve()
        workspace = root / "workspace"
        workspace.mkdir()
        patch = root / "ollama.yml"
        # sdk-minimal exposes a full-access shell by default. This protocol probe
        # only needs working_directory, which can report the disposable cwd.
        patch.write_text(
            f"""\
- id: persistent-bash
  disabled: true
- id: persistent-pwsh
  disabled: true
- id: tool-fs
  disabled: true
- id: llm-deepseek
  disabled: true
- insert:
    - id: llm-pi-ai
      name: '@deepseek-ai/dsh-llm-pi-ai'
      config:
        providers:
          bench-local:
            api: openai-completions
            baseURL: http://127.0.0.1:{port}/v1
            apiKeyEnv: DSH_BENCH_LOCAL_KEY
            retryPolicy: {{mode: normal, maxRetries: 0}}
            models:
              - id: {json.dumps(model)}
""",
            encoding="utf-8",
        )
        harness = DeepSeekHarness(
            profile="sdk-minimal",
            provider="bench-local",
            model=model,
            max_tokens=128,
            dsh_home=str(root / "dsh"),
            cwd=str(workspace),
            patches=(str(patch),),
            env={"HOME": str(root), "DSH_BENCH_LOCAL_KEY": "ollama", "NO_PROXY": "127.0.0.1"},
        )
        with closing(harness):
            result = harness.run(prompt, session_id="bench")
        return {
            "model": model,
            "finish_reason": result.finish_reason,
            "final_text": result.final_response,
            "events": [
                e for e in result.events if e["type"] in {"tool/call", "tool/result", "turn/end"}
            ],
            "wall_seconds": round(time.monotonic() - started, 3),
        }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=11434)
    parser.add_argument("--model", required=True, help="already installed local model tag")
    parser.add_argument("prompt", nargs="?", default="Reply with OK.")
    args = parser.parse_args()

    # SDK children inherit the host environment, including proxy and provider settings.
    os.environ.clear()
    os.environ["PATH"] = os.defpath

    def timed_out(signum, frame):
        raise TimeoutError("DSH bench turn exceeded 60 s")

    signal.signal(signal.SIGALRM, timed_out)
    signal.alarm(60)
    try:
        report = run(args.model, args.port, args.prompt)
    finally:
        signal.alarm(0)
    print(json.dumps(report, ensure_ascii=False))
    return 0 if report["finish_reason"] == "completed" else 1


if __name__ == "__main__":
    raise SystemExit(main())
