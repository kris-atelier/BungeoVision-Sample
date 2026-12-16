"""Exercise the actual MCP process without an SDK or network."""

import json
from pathlib import Path
import subprocess
import sys
import unittest


def req(number, method, params=None):
    item = {"jsonrpc": "2.0", "id": number, "method": method}
    if params is not None:
        item["params"] = params
    return item


def interact(*messages, prefix="", initialize=True):
    start = [
        req(0, "initialize", {"protocolVersion": "2025-11-25"}),
        {"jsonrpc": "2.0", "method": "notifications/initialized"},
    ] if initialize else []
    process = subprocess.run(
        [sys.executable, str(Path(__file__).with_name("mcp_server.py"))],
        input=prefix + "".join(json.dumps(message) + "\n" for message in (*start, *messages)),
        capture_output=True, text=True, timeout=5, check=True,
    )
    if process.stderr:
        raise AssertionError(process.stderr)
    return [json.loads(line) for line in process.stdout.splitlines()]


class MCPServerTests(unittest.TestCase):
    def test_negotiation_and_discovery(self):
        handshake, discovery, ping = interact(req(1, "tools/list"), req(2, "ping"))
        self.assertEqual(handshake["result"]["protocolVersion"], "2025-11-25")
        self.assertEqual(ping["result"], {})
        tools = discovery["result"]["tools"]
        self.assertEqual({tool["name"] for tool in tools}, {"list_fixtures", "analyze_fixture"})
        schema = tools[1]["inputSchema"]
        self.assertFalse(schema["additionalProperties"])
        self.assertIn("combined", schema["properties"]["fixture"]["enum"])

    def test_actual_analysis_and_abstention(self):
        _, inventory, combined, clipped = interact(
            req(1, "tools/call", {"name": "list_fixtures"}),
            req(2, "tools/call", {"name": "analyze_fixture", "arguments": {"fixture": "combined"}}),
            req(3, "tools/call", {"name": "analyze_fixture", "arguments": {"fixture": "clipped"}}),
        )
        self.assertIn("combined", inventory["result"]["structuredContent"]["fixtures"])
        result = combined["result"]
        self.assertEqual(result["structuredContent"]["status"], "ok")
        self.assertEqual(json.loads(result["content"][0]["text"]), result["structuredContent"])
        self.assertEqual(clipped["result"]["structuredContent"]["status"], "indeterminate")

    def test_invalid_arguments_do_not_echo_untrusted_input(self):
        for arguments in (
            {"fixture": "/path/not/a/fixture"}, {"fixture": "global", "path": "unexpected"},
            {"fixture": "global", "roi": [0, 0, 25, 1]}, {"fixture": "global", "roi": [True, 0, 1, 1]},
        ):
            with self.subTest(arguments=arguments):
                _, invalid = interact(req(1, "tools/call", {
                    "name": "analyze_fixture", "arguments": arguments,
                }))
                self.assertTrue(invalid["result"]["isError"])
                self.assertNotIn("/path/not/a/fixture", json.dumps(invalid))

    def test_preinitialize_and_parse_errors(self):
        malformed, before = interact(req(1, "tools/list"), prefix="{]\n", initialize=False)
        self.assertEqual(malformed["error"]["code"], -32700)
        self.assertEqual(before["error"]["code"], -32002)
