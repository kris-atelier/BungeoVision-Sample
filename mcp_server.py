"""Local synthetic-only MCP stdio server (2025-11-25 subset)."""

import json
import sys

from vision_sample import CASES, ROI, compare

VERSION = "2025-11-25"
MAX_LINE = 65536
TOOLS = [
    {
        "name": "list_fixtures",
        "description": "List built-in synthetic fixture IDs; no files are read.",
        "inputSchema": {"type": "object", "additionalProperties": False},
        "annotations": {"readOnlyHint": True, "openWorldHint": False},
    },
    {
        "name": "analyze_fixture",
        "description": "Compare a built-in synthetic scene within an optional ROI.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "fixture": {"type": "string", "enum": list(CASES)},
                "roi": {
                    "type": "array",
                    "items": {"type": "integer", "minimum": 0, "maximum": 24},
                    "minItems": 4,
                    "maxItems": 4,
                    "description": "Coordinates [x0,y0,x1,y1), top-left origin.",
                },
            },
            "required": ["fixture"],
            "additionalProperties": False,
        },
        "annotations": {"readOnlyHint": True, "openWorldHint": False},
    },
]


def error(code, message):
    return {"error": {"code": code, "message": message}}


def tool_result(data=None, failure=None):
    if failure:
        return {"isError": True, "content": [{"type": "text", "text": failure}]}
    return {
        "isError": False,
        "structuredContent": data,
        "content": [{"type": "text", "text": json.dumps(data, allow_nan=False)}],
    }


def invoke(params):
    name = params.get("name")
    args = params.get("arguments", {})
    if not isinstance(args, dict):
        return tool_result(failure="Tool arguments must be an object.")
    if name == "list_fixtures" and not args:
        return tool_result({"fixtures": list(CASES)})
    if name == "analyze_fixture":
        fixture = args.get("fixture")
        roi = args.get("roi", list(ROI))
        if (
            set(args) - {"fixture", "roi"}
            or not isinstance(fixture, str)
            or fixture not in CASES
            or not isinstance(roi, list)
        ):
            return tool_result(failure="Use a built-in fixture ID and optional ROI only.")
        try:
            report, _, _ = compare(fixture, tuple(roi))
        except ValueError:
            return tool_result(failure="ROI must contain four in-bounds integer coordinates.")
        return tool_result(report)
    return tool_result(failure="Unknown tool or unexpected arguments.")


class Session:
    def __init__(self):
        self.state = "new"

    def handle(self, item):
        if (
            not isinstance(item, dict)
            or item.get("jsonrpc") != "2.0"
            or not isinstance(item.get("method"), str)
            or ("id" in item and type(item["id"]) not in (int, str))
        ):
            return {"jsonrpc": "2.0", "id": None, **error(-32600, "Invalid Request")}
        method = item["method"]
        if "id" not in item:
            if method == "notifications/initialized" and self.state == "negotiated":
                self.state = "ready"
            return None
        params = item.get("params", {})
        if not isinstance(params, dict):
            payload = error(-32602, "Invalid params")
        elif method == "ping":
            payload = {"result": {}}
        elif method == "initialize" and self.state == "new":
            if not isinstance(params.get("protocolVersion"), str):
                payload = error(-32602, "protocolVersion is required")
            else:
                self.state = "negotiated"
                payload = {
                    "result": {
                        "protocolVersion": VERSION,
                        "capabilities": {"tools": {"listChanged": False}},
                        "serverInfo": {"name": "bungeovision-sample", "version": "1.1.0"},
                    }
                }
        elif self.state != "ready":
            payload = error(-32002, "Session is not initialized")
        elif method == "tools/list":
            payload = {"result": {"tools": TOOLS}}
        elif method == "tools/call":
            payload = {"result": invoke(params)}
        else:
            payload = error(-32601, "Method not found")
        return {"jsonrpc": "2.0", "id": item["id"], **payload}


def main():
    session = Session()
    while line := sys.stdin.buffer.readline(MAX_LINE + 1):
        if len(line) > MAX_LINE:
            # Refuse oversized traffic without retaining an unbounded line.
            break
        try:
            response = session.handle(json.loads(line))
        except (ValueError, RecursionError):
            response = {"jsonrpc": "2.0", "id": None, **error(-32700, "Parse error")}
        if response is not None:
            print(json.dumps(response, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
