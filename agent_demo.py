"""Bounded agent host for a local synthetic-only MCP server."""

import argparse
from contextlib import contextmanager
import http.client
import json
import math
from pathlib import Path
import queue
import re
import subprocess
import sys
import threading

from vision_sample import CASES, ROI, SIZE

VERSION = "2025-11-25"
ANALYZE = "analyze_fixture"
CATALOG = "list_fixtures"
ALLOWED = {ANALYZE, CATALOG}
LIMIT = 65_536


class DemoError(RuntimeError):
    """A bounded agent or protocol failure."""


class Client:
    def __init__(self, process):
        self.process = process
        self.lines = queue.Queue(maxsize=1)
        self.sequence = 0

        def read():
            while True:
                line = process.stdout.readline(LIMIT + 1)
                self.lines.put(line)
                if not line or len(line) > LIMIT:
                    return

        threading.Thread(target=read, daemon=True).start()

    def send(self, method, params=None, *, notification=False):
        message = {"jsonrpc": "2.0", "method": method}
        if params is not None:
            message["params"] = params
        if not notification:
            self.sequence += 1
            message["id"] = self.sequence
        self.process.stdin.write(json.dumps(message).encode() + b"\n")
        self.process.stdin.flush()
        if notification:
            return None
        try:
            line = self.lines.get(timeout=5)
            if not line or len(line) > LIMIT or not line.endswith(b"\n"):
                raise DemoError("MCP response missing or too large")
            reply = json.loads(line)
        except (queue.Empty, ValueError) as exc:
            raise DemoError("MCP response malformed or timed out") from exc
        if (
            not isinstance(reply, dict)
            or reply.get("jsonrpc") != "2.0"
            or type(reply.get("id")) is not int
            or reply["id"] != self.sequence
            or "error" in reply
            or not isinstance(reply.get("result"), dict)
        ):
            raise DemoError("MCP request rejected or returned invalid envelope")
        return reply["result"]


@contextmanager
def connect():
    server = Path(__file__).with_name("mcp_server.py")
    process = subprocess.Popen(
        [sys.executable, str(server)], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
    )
    try:
        client = Client(process)
        reply = client.send("initialize", {
            "protocolVersion": VERSION, "capabilities": {},
            "clientInfo": {"name": "bungeovision-agent-demo", "version": "1.0.0"},
        })
        capabilities = reply.get("capabilities")
        if reply.get("protocolVersion") != VERSION or not isinstance(
            capabilities, dict
        ) or not isinstance(capabilities.get("tools"), dict):
            raise DemoError("MCP version or tools capability unavailable")
        client.send("notifications/initialized", notification=True)
        yield client
    finally:
        process.stdin.close()
        try:
            process.wait(timeout=2)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait()
        process.stdout.close()


def ollama_plan(model, messages, tools):
    """Ask a pre-running local Ollama model for one native tool proposal."""
    if (not isinstance(model, str)
            or not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_.:-]{0,79}", model)
            or "cloud" in model.lower()):
        raise DemoError("Use a locally installed, non-cloud model name")
    payload = {
        "model": model, "stream": False, "messages": messages,
        "tools": [{
            "type": "function",
            "function": {
                "name": tool["name"], "description": tool.get("description", ""),
                "parameters": tool["inputSchema"],
            },
        } for tool in tools],
        "options": {"temperature": 0, "num_predict": 256},
    }
    con = http.client.HTTPConnection("127.0.0.1", 11434, timeout=45)
    try:
        con.request("POST", "/api/chat", json.dumps(payload),
                    {"Content-Type": "application/json"})
        response = con.getresponse()
        if response.status != 200:
            raise DemoError(f"Local Ollama returned HTTP {response.status}")
        data = response.read(LIMIT + 1)
        if len(data) > LIMIT:
            raise DemoError("Local model response too large")
        message = json.loads(data)["message"]
        calls = message["tool_calls"]
        if not isinstance(calls, list) or len(calls) != 1:
            raise DemoError("Expected exactly one native tool proposal")
        call = calls[0]["function"]
        return call["name"], call["arguments"]
    except (OSError, http.client.HTTPException, ValueError, KeyError, TypeError) as exc:
        raise DemoError("Local model unavailable or did not propose a native tool call") from exc
    finally:
        con.close()


def evidence_roi(report, fixture, roi):
    """Validate shared evidence metadata for measured and abstained results."""
    expected = list(ROI) if roi is None else roi
    if (
        report.get("schema_version") != "1.0" or report.get("fixture") != fixture
        or report.get("roi") != expected
        or report.get("frame_dimensions_px") != [SIZE, SIZE]
    ):
        raise DemoError("MCP evidence did not match the requested fixture and ROI")
    if report.get("units") != {
        "rgb_and_brightness": "8-bit encoded intensity", "counts": "pixels",
    }:
        raise DemoError("Invalid evidence units")
    return expected


def summarize(report, fixture, roi):
    expected = evidence_roi(report, fixture, roi)
    reasons = report.get("uncertainty")
    if not isinstance(reasons, list) or any(
        reason not in ("known_fixture_occlusion", "channel_endpoint",
                       "insufficient_control_coverage", "nonuniform_control")
        for reason in reasons
    ):
        raise DemoError("Invalid uncertainty evidence")
    inference = report.get("inference")
    if report.get("status") == "indeterminate" and reasons and inference is None:
        return "Abstained: " + ", ".join(reasons) + "."
    if report.get("status") != "ok" or reasons or not isinstance(inference, dict):
        raise DemoError("Invalid status or inference evidence")
    count = inference.get("roi_changed_pixels")
    shift = inference.get("estimated_global_rgb_offset")
    x0, y0, x1, y1 = expected
    if (
        type(count) is not int or not 0 <= count <= (x1 - x0) * (y1 - y0)
        or not isinstance(shift, list) or len(shift) != 3
        or any(type(x) not in (int, float) or not math.isfinite(x) or abs(x) > 255
               for x in shift)
    ):
        raise DemoError("Invalid measurement evidence")
    bounds = inference.get("roi_changed_bounds")
    if count == 0:
        if bounds is not None:
            raise DemoError("Unexpected bounds for empty ROI change")
    elif (not isinstance(bounds, list) or len(bounds) != 4
          or not all(type(value) is int for value in bounds)
          or not (x0 <= bounds[0] < bounds[2] <= x1
                  and y0 <= bounds[1] < bounds[3] <= y1)
          or count > (bounds[2] - bounds[0]) * (bounds[3] - bounds[1])):
        raise DemoError("Invalid ROI change bounds")
    return f"ROI changed pixels: {count}; estimated RGB offset: {shift} (8-bit units)."


def run(fixture, roi=None, model=None):
    if fixture not in CASES or (
        roi is not None and (
            len(roi) != 4 or not all(type(x) is int for x in roi)
            or not (0 <= roi[0] < roi[2] <= SIZE and 0 <= roi[1] < roi[3] <= SIZE)
        )
    ):
        raise DemoError("Invalid synthetic fixture or ROI")
    goal = {"fixture": fixture}
    if roi is not None:
        goal["roi"] = roi
    trace = []
    messages = [
        {"role": "system", "content": (
            "Use one native tool call per turn. You may inspect list_fixtures once, "
            "then call analyze_fixture with the exact user arguments. If the user "
            "omitted roi, leave it omitted. Never invent other arguments."
        )},
        {"role": "user", "content": json.dumps(goal)},
    ]
    with connect() as client:
        discovered = client.send("tools/list").get("tools", [])
        tools = [t for t in discovered if isinstance(t, dict) and
                 isinstance(t.get("name"), str) and t["name"] in ALLOWED and
                 isinstance(t.get("inputSchema"), dict)]
        if len(tools) != 2 or {t["name"] for t in tools} != ALLOWED:
            raise DemoError("Required MCP tools not discovered")
        trace.append({"event": "tools_discovered", "tools": sorted(ALLOWED)})
        for turn in range(2):
            name, args = (ollama_plan(model, messages, tools) if model else
                          (CATALOG, {}) if turn == 0 else (ANALYZE, goal.copy()))
            if not isinstance(args, dict) or not (
                (name == CATALOG and args == {} and turn == 0)
                or (name == ANALYZE and args == goal and
                    ("roi" not in args or all(type(x) is int for x in args["roi"])))
            ):
                raise DemoError("Tool proposal rejected by fixture-only policy")
            result = client.send("tools/call", {"name": name, "arguments": args})
            evidence = result.get("structuredContent")
            if result.get("isError") is not False or not isinstance(evidence, dict):
                raise DemoError("MCP tool returned an error or missing structured evidence")
            trace.append({"event": "tool_called", "name": name, "arguments": args})
            if name == ANALYZE:
                summary = summarize(evidence, fixture, roi)
                trace.append({"event": "evidence_validated", "status": evidence["status"]})
                return {
                    "planner": "local_ollama_model" if model else "deterministic_policy_no_llm",
                    "objective": goal, "trace": trace, "summary": summary,
                    "evidence": evidence,
                }
            fixtures = evidence.get("fixtures")
            if (
                not isinstance(fixtures, list) or len(fixtures) != len(CASES)
                or any(not isinstance(x, str) for x in fixtures)
                or set(fixtures) != set(CASES)
            ):
                raise DemoError("Unexpected synthetic fixture catalog")
            messages += [
                {"role": "assistant", "content": "", "tool_calls": [{
                    "function": {"name": name, "arguments": args}
                }]},
                {"role": "tool", "tool_name": name, "content": json.dumps({"fixtures": fixtures})},
            ]
    raise DemoError("Tool budget exhausted")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("fixture", choices=CASES)
    parser.add_argument("--roi", nargs=4, type=int)
    parser.add_argument("--ollama-model", help="opt in to an already installed local model")
    args = parser.parse_args()
    try:
        print(json.dumps(run(args.fixture, args.roi, args.ollama_model), indent=2))
    except (DemoError, OSError) as exc:
        parser.exit(2, f"Agent stopped: {exc}\n")


if __name__ == "__main__":
    main()
