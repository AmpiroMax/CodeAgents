"""Run directly with the optional DSH interpreter on macOS. Never contacts Ollama."""

import json
import os
import signal
import subprocess
import sys
import threading
import unittest
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path


class ProbeTest(unittest.TestCase):
    def test_tool_round_trip_and_shutdown(self):
        requests = []
        call_id = "bench-tool-1"

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                requests.append((self.path, body))
                if self.path != "/v1/chat/completions" or len(requests) > 2:
                    self.send_error(400)
                    return
                if len(requests) == 1:
                    call = {
                        "index": 0,
                        "id": call_id,
                        "type": "function",
                        "function": {"name": "working_directory", "arguments": "{}"},
                    }
                    delta, reason = {"role": "assistant", "tool_calls": [call]}, "tool_calls"
                else:
                    delta, reason = {"role": "assistant", "content": "probe-ok"}, "stop"
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.end_headers()
                for change, finish in [(delta, None), ({}, reason)]:
                    chunk = {
                        "id": "chatcmpl-probe",
                        "object": "chat.completion.chunk",
                        "model": body["model"],
                        "created": 1,
                        "choices": [{"index": 0, "delta": change, "finish_reason": finish}],
                    }
                    self.wfile.write(f"data: {json.dumps(chunk)}\n\n".encode())
                self.wfile.write(b"data: [DONE]\n\n")

            def log_message(self, *args):
                pass

        with HTTPServer(("127.0.0.1", 0), Handler) as server:
            worker = threading.Thread(target=server.serve_forever)
            worker.start()
            try:
                proc = subprocess.Popen(
                    [
                        sys.executable,
                        str(Path(__file__).with_name("probe.py")),
                        "--model",
                        "local-fixture",
                        "--port",
                        str(server.server_port),
                        "Report the working directory.",
                    ],
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    text=True,
                    start_new_session=True,
                )
                try:
                    stdout, stderr = proc.communicate(timeout=75)
                    self.assertEqual(proc.returncode, 0, (stdout, stderr))
                    with self.assertRaises(ProcessLookupError):
                        os.killpg(proc.pid, 0)
                finally:
                    try:
                        os.killpg(proc.pid, signal.SIGKILL)
                    except ProcessLookupError:
                        pass
                    proc.wait()
            finally:
                server.shutdown()
                worker.join()

        self.assertEqual([p for p, _ in requests], ["/v1/chat/completions"] * 2)
        first, second = [body for _, body in requests]
        self.assertEqual(first["model"], "local-fixture")
        self.assertTrue(first["stream"])
        self.assertEqual([t["function"]["name"] for t in first["tools"]], ["working_directory"])
        (replay,) = [m for m in second["messages"] if m["role"] == "tool"]
        self.assertEqual(replay["tool_call_id"], call_id)
        report = json.loads(stdout)
        self.assertEqual((report["finish_reason"], report["final_text"]), ("completed", "probe-ok"))
        call, result, end = report["events"]
        self.assertEqual((end["type"], end["data"]["reason"]["kind"]), ("turn/end", "completed"))
        self.assertEqual((call["type"], result["type"]), ("tool/call", "tool/result"))
        self.assertEqual(
            (call["data"]["name"], call["data"]["callId"]), ("working_directory", call_id)
        )
        message = result["data"]["message"]
        self.assertEqual(message["toolCallId"], call_id)
        self.assertFalse(message["isError"])
        cwd = Path(message["content"][0]["text"])
        self.assertEqual(cwd.name, "workspace")
        self.assertIn(str(cwd), str(replay["content"]))
        self.assertFalse(cwd.parent.exists())


if __name__ == "__main__":
    unittest.main()
