# BungeoVision Sample

A small, synthetic-only computer vision and agent-tool integration demo that
separates measurements from inferences. It estimates a frame-wide RGB shift using a control area, reports
remaining local changes inside a specified region, and abstains when its
assumptions fail.

## Run locally

Python 3.10+; no dependency installation, account, API key, or GPU. The command
accepts a fixture name, not an image file or URL. It runs locally and does not
make network requests. Use a clean directory for generated outputs.

```sh
python3 vision_sample.py combined --svg > report.json
python3 -m unittest -v
```

Open the generated `comparison.svg` locally to compare the reference and
candidate side by side. The dashed box marks the analysis region. Existing
SVGs are not overwritten. The shell redirection shown above can overwrite
`report.json`; use a fresh filename or omit redirection to print to stdout. Use `python3 vision_sample.py --help` to list options.

## Agent and MCP example

The analysis engine is also a local, read-only [Model Context Protocol (MCP)](https://modelcontextprotocol.io/specification/2025-11-25) tool server. The agent-facing interface is deliberately separate from the pixel algorithm. A host discovers typed tools, selects one for the objective, validates arguments and evidence, and either reports observations or abstains.

```mermaid
flowchart LR
    G[Objective] --> P[Planner]
    P --> V[Allowlist and call budget]
    V --> M[MCP stdio client]
    M --> S[MCP server]
    S --> E[Synthetic vision engine]
    E --> S --> M
    M --> Q[Evidence validation]
    Q --> R[Grounded summary or abstention]
```

### Offline, reproducible agent host

```sh
python3 agent_demo.py combined
python3 agent_demo.py occluded
python3 agent_demo.py bad-control --roi 0 0 12 24
python3 -m unittest -v
```

The default planner is **deterministic, not an LLM**. It performs a real subprocess MCP handshake (`initialize`, `notifications/initialized`), discovers two tools (`tools/list`), calls `list_fixtures` and `analyze_fixture` (`tools/call`), validates the structured response and emits an auditable JSON trace. The host limits each objective to two calls; it blocks tool names and arguments outside the original synthetic request. `combined` yields 64 changed ROI pixels and RGB offset `[12,12,12]`; `occluded` returns `indeterminate`, with no inference. No image files, network, model, account, or credentials are needed.

### LLM-driven tool selection (optional local planner)

An already running Ollama instance with a locally installed tool-capable model can propose a tool call using the schemas discovered over MCP:

```sh
python3 agent_demo.py combined --ollama-model YOUR_LOCAL_MODEL
```

The adapter sends only synthetic fixture IDs, ROI coordinates and tool schemas to `127.0.0.1:11434`. Use a trusted local-only Ollama installation; do not select cloud or relayed models. A loopback endpoint and model-name filter do not themselves guarantee that a server cannot relay a request. The host never downloads or starts a model and does not silently fall back to scripted decisions if the model is unavailable. The model adapter tests use mocks; a live Ollama model was not tested. The final summary is deliberately constructed from validated tool data rather than generated prose.

### Reproduce a real TDD cycle

The host must reject missing or unsupported units before summarizing either
measured or abstained evidence. The following commits record that change in
order; the red commit deliberately fails its new test.

| Step | Commit | Observed result |
| --- | --- | --- |
| Red | `d63dfd7201b47cbcb582c3379f160709ec917b6d` | Four subtest failures: `DemoError not raised` for missing or percent units on measured and abstained fixtures. |
| Green | `9a32ff259a1f9fa8cda9964b2fddc745d2ff2b7b` | Minimal metadata guard; targeted test and all 26 tests passed. |
| Refactor | `eebd7f06d855783fc9ea2829b3b449f7b19ddb37` | Extract shared metadata validation; all 26 tests still passed. |

In a clone, use a detached worktree to reproduce the failure without changing
your current branch:

```sh
git worktree add --detach ../bungeovision-tdd-red d63dfd7
(cd ../bungeovision-tdd-red && python3 -m unittest -v test_agent_demo.AgentDemoTests.test_rejects_mcp_evidence_with_wrong_or_missing_units)
# Expected exit: 1, with four failing subtests.
git worktree remove ../bungeovision-tdd-red
python3 -m unittest -q
# Current branch: all tests pass.
```

### Real MCP client / coding agent integration

Start the server through a compatible MCP host with `python3 /absolute/path/to/BungeoVision-Sample/mcp_server.py` over stdio. It implements the tools-only MCP 2025-11-25 lifecycle and does not claim support for every MCP feature, transport or client version. For example, with an existing Codex CLI session/account and the repository as working directory:

```sh
codex exec --sandbox read-only \
  -c 'mcp_servers.sample_vision.command="python3"' \
  -c 'mcp_servers.sample_vision.args=["mcp_server.py"]' \
  'Use sample_vision MCP tools to list fixtures, analyze combined and occluded, and report only actual tool results.'
```

Follow your host's normal approval controls; the Codex example uses your account's normal usage allowance. The server exposes no arbitrary-path, shell, write, or remote URL tools. It is not a production authentication or sandbox system.

**Verified interoperability:** an independent Python MCP SDK 1.28.1 client negotiated the protocol, discovered both tools, analyzed synthetic fixtures, and rejected external-path inputs. A real Codex CLI 0.174.0 agent also completed three native MCP tool calls and correctly reported a measured change and a withheld inference; see the [selected execution trace](examples/live_mcp_trace.json). The trace contains only synthetic tool-call fields, not a full transcript. This verifies actual agent–MCP integration on the tested host, not arbitrary LLM accuracy or direct integration with every chat application.

## How it works

1. **Generate:** Each fixture produces two registered 24 × 24 synthetic grids
   of RGB patches. The occlusion fixture supplies a known invalid-pixel mask;
   it does not demonstrate automatic occlusion detection. The local event
   occupies fixed coordinates `[8,8,16,16)`, independent of the chosen ROI.
2. **Measure:** Frame-wide channel means and brightness (an arithmetic mean
   of encoded RGB, not perceptual luminance) use the 8-bit intensity scale.
   Dark and bright counts use brightness ≤32 and ≥224. Endpoint count measures
   any channel at 0 or 255; these endpoints are conservatively treated as
   ambiguous rather than proved clipping.
3. **Check:** The fixture has designated calibration strips at rows `[0,4)`
   and `[20,24)`. Exclude any pixels inside the user-selected ROI and require at
   least 16 remaining controls on **each** image half (at least 32 total). Check for known invalid pixels, endpoints,
   and nonuniform control. A nonuniform event in a control strip triggers
   abstention; the strips are fixture design, not automatically selected.
4. **Compare:** Estimate each global channel offset using the median control
   difference. Subtract the offsets; abstain if any control residual exceeds
   2 in any channel. Mark ROI changes when the largest absolute residual
   exceeds 3. These are illustrative thresholds, not calibrated accuracy.
5. **Report:** JSON identifies units, conditions, and status. On abstention,
   it retains raw observations but suppresses inferences and gives reasons.
   ROI and change bounds use zero-based, top-left pixel coordinates:
   `[x0,y0,x1,y1)` (the right and bottom coordinates are exclusive).

Example: `combined` returns `status: "ok"`, an estimated RGB offset of
`[12,12,12]`, and 64 changed ROI pixels bounded by `[8,8,16,16]`. Changing the
ROI is supported: `python3 vision_sample.py local --roi 4 4 10 10` measures
only 4 changed pixels inside the selected part of the event. A nonoverlapping
ROI reports no local change there, not no change anywhere in the frame.

| Fixture | Expected outcome with default ROI |
| --- | --- |
| identical | Zero shift and zero changed pixels |
| global | +12 per channel, no local residual above threshold |
| local | Zero shift and 64 changed pixels |
| combined | +12 per channel and 64 changed pixels |
| clipped | Abstains on a channel endpoint |
| occluded | Abstains on a known invalid-pixel mask |
| bad-control | Abstains on a nonuniform control |

## Scope and reuse

This demo does not register images, model exposure nonlinearity or gamma,
infer causes, estimate confidence probabilities, analyze video time series,
or ingest real images. Balanced controls help detect the half-frame bias
fixture but do not prove that controls are unchanged. If both strips undergo
the same local change, it can masquerade as a global shift and bias ROI
residuals without triggering abstention. A low control residual is not
evidence of cause or calibrated confidence.

`vision_sample.py` contains the generator, deterministic comparison functions,
SVG renderer, and CLI. `mcp_server.py` exposes the two read-only tools;
`agent_demo.py` contains the constrained MCP host and optional local-model planner.
The tests cover vision cases, input bounds, reproducibility, output handling,
real subprocess MCP calls, malformed inputs, abstention and mocked-model policy. All visual assets are generated at runtime. No third-party code,
models, or assets are bundled.

## License

Released under the [MIT License](LICENSE).
