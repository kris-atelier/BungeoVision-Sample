"""Real subprocess MCP tests and explicitly mocked local-model tests."""

import json
import queue
import unittest
from unittest.mock import Mock, patch

from agent_demo import ANALYZE, CATALOG, Client, DemoError, ollama_plan, run, summarize
from vision_sample import compare


class AgentDemoTests(unittest.TestCase):
    def test_real_subprocess_comparison_and_trace(self):
        report = run("combined")
        self.assertEqual(report["planner"], "deterministic_policy_no_llm")
        self.assertEqual([step["name"] for step in report["trace"]
                          if step["event"] == "tool_called"], [CATALOG, ANALYZE])
        self.assertEqual(report["evidence"]["inference"]["roi_changed_pixels"], 64)
        self.assertIn("64", report["summary"])

    def test_real_subprocess_abstains(self):
        report = run("bad-control", [0, 0, 12, 24])
        self.assertEqual(report["evidence"]["status"], "indeterminate")
        self.assertTrue(report["summary"].startswith("Abstained: "))
        self.assertIsNone(report["evidence"]["inference"])

    def test_rejects_mcp_evidence_with_wrong_or_missing_units(self):
        for fixture in ("combined", "occluded"):
            for units in (None, {"rgb_and_brightness": "percent", "counts": "pixels"}):
                with self.subTest(fixture=fixture, units=units):
                    evidence, _, _ = compare(fixture)
                    if units is None:
                        evidence.pop("units")
                    else:
                        evidence["units"] = units
                    with self.assertRaisesRegex(DemoError, "Invalid evidence units"):
                        summarize(evidence, fixture, None)

    @patch("agent_demo.ollama_plan")
    def test_mock_model_proposal_real_mcp_dispatch(self, planner):
        planner.side_effect = [(CATALOG, {}), (ANALYZE, {"fixture": "local"})]
        report = run("local", model="test-model")
        self.assertEqual(report["planner"], "local_ollama_model")
        self.assertEqual(report["evidence"]["inference"]["roi_changed_pixels"], 64)
        self.assertEqual(planner.call_count, 2)

    @patch("agent_demo.ollama_plan")
    def test_mock_model_cannot_change_scope(self, planner):
        for proposal in [("shell", {}), (ANALYZE, {"fixture": "local"}),
                         (ANALYZE, {"fixture": "combined", "path": "x"})]:
            planner.return_value = proposal
            with self.subTest(proposal=proposal), self.assertRaisesRegex(
                DemoError, "rejected"
            ):
                run("combined", model="test-model")

    def test_client_rejects_wrong_id_and_invalid_lifecycle_response(self):
        # Isolate envelope validation with an explicitly mocked transport.
        for line in (b'{"jsonrpc":"2.0","id":9,"result":{}}\n',
                     b'{"jsonrpc":"2.0","id":1,"error":{"code":-32002}}\n',
                     b'not-json\n', b''):
            with self.subTest(line=line):
                client = Client.__new__(Client)
                client.process = Mock()
                client.lines = queue.Queue(maxsize=1)
                client.sequence = 0
                client.lines.put(line)
                with self.assertRaises(DemoError):
                    client.send("initialize")

    def test_client_stops_on_timeout(self):
        client = Client.__new__(Client)
        client.process = Mock()
        client.lines = Mock()
        client.lines.get.side_effect = queue.Empty
        client.sequence = 0
        with self.assertRaisesRegex(DemoError, "timed out"):
            client.send("tools/list")

    def test_rejects_inconsistent_evidence(self):
        report, _, _ = compare("combined")
        report["inference"]["roi_changed_bounds"] = [0, 0, 24, 24]
        with self.assertRaisesRegex(DemoError, "bounds"):
            summarize(report, "combined", None)
        report, _, _ = compare("occluded")
        report["inference"] = {"roi_changed_pixels": 1}
        with self.assertRaisesRegex(DemoError, "status"):
            summarize(report, "occluded", None)

    @patch("agent_demo.http.client.HTTPConnection")
    def test_cloud_model_name_rejected_before_http(self, connection):
        with self.assertRaises(DemoError):
            ollama_plan("example-cloud", [], [])
        connection.assert_not_called()

    @patch("agent_demo.http.client.HTTPConnection")
    def test_mock_ollama_http_native_tool_format(self, connection):
        response = Mock(status=200)
        response.read.return_value = json.dumps({"message": {"tool_calls": [{
            "function": {"name": ANALYZE, "arguments": {"fixture": "combined"}}
        }]}}).encode()
        connection.return_value.getresponse.return_value = response
        self.assertEqual(ollama_plan("test-model", [], [{
            "name": ANALYZE, "inputSchema": {"type": "object"}
        }]), (ANALYZE, {"fixture": "combined"}))
        connection.assert_called_once_with("127.0.0.1", 11434, timeout=45)
        args = connection.return_value.request.call_args.args
        self.assertEqual(args[:2], ("POST", "/api/chat"))
        self.assertEqual(json.loads(args[2])["tools"][0]["function"]["name"], ANALYZE)


if __name__ == "__main__":
    unittest.main()
