# OpenWebUI Compatibility Bridge

A local bridge that lets AI coding tools (Claude Code, Cursor, etc.) talk to
your OpenWebUI instance. You point the tool at `http://localhost:9999/<adapter>`
and the bridge translates requests, handles auth, and smooths over OpenWebUI's
streaming quirks.

## Prerequisites

- Docker and Docker Compose
- An OpenWebUI instance with an API key
- An AI tool you want to connect (Claude Code, Cursor, etc.)

## Quick start

```bash
git clone <this-repo>
cd it-ae-openwebui-compatability-bridge

# 1. Create your .env from the example
cp .env.example .env

# 2. Edit .env — add your OpenWebUI API key (the only required change).
#    The base URL (https://pro-chat-api.tamu.ai) and shared secret are pre-filled.
#    Get your API key from: OpenWebUI → Settings → Account → API Keys

# 3. (Optional) Edit models.yaml if your instance uses different model IDs.
#    The defaults work for the standard TAMU AI catalog.

# 4. Start the bridge
docker compose up -d --build
```

Verify it's running:
```bash
curl -s http://localhost:9999/healthz
# {"status":"ok"}
```

## Connecting Claude Code

```bash
export ANTHROPIC_BASE_URL=http://localhost:9999/anthropic
export ANTHROPIC_AUTH_TOKEN=meself-walk-valdez-backfire
claude
```

That's it. Claude Code talks to the bridge as if it were the Anthropic API; the
bridge translates and forwards to your OpenWebUI instance.

**Tip:** Add these exports to your shell profile (`.zshrc`, `.bashrc`) so you
don't have to set them every time:
```bash
echo 'export ANTHROPIC_BASE_URL=http://localhost:9999/anthropic' >> ~/.zshrc
echo 'export ANTHROPIC_AUTH_TOKEN=meself-walk-valdez-backfire' >> ~/.zshrc
```

### Example: full Claude Code setup from scratch

```bash
# 1. Install Claude Code (if not already installed)
npm install -g @anthropic-ai/claude-code

# 2. Set environment variables for this session
export ANTHROPIC_BASE_URL=http://localhost:9999/anthropic
export ANTHROPIC_AUTH_TOKEN=meself-walk-valdez-backfire

# 3. Navigate to a project directory (Claude Code works best in a project root)
cd ~/my-project

# 4. Launch Claude Code
claude

# 5. (Optional) Select your preferred model inside Claude Code
#    Type /model and pick from the available models.
#    The bridge maps Claude Code's model names to your OpenWebUI catalog
#    via models.yaml. For example:
#      "claude-sonnet-4-6" → "protected.Claude Sonnet 4.6"
#      "claude-opus-4-6"   → "protected.Claude Opus 4.6"
#      "claude-haiku-4-5"  → "protected.Claude-Haiku-4.5"
```

### Persistent configuration (recommended)

To avoid setting environment variables every time, add them to your shell profile:

```bash
# For zsh (default on macOS)
cat >> ~/.zshrc << 'EOF'
# OpenWebUI Bridge for Claude Code
export ANTHROPIC_BASE_URL=http://localhost:9999/anthropic
export ANTHROPIC_AUTH_TOKEN=meself-walk-valdez-backfire
EOF

# For bash
cat >> ~/.bashrc << 'EOF'
# OpenWebUI Bridge for Claude Code
export ANTHROPIC_BASE_URL=http://localhost:9999/anthropic
export ANTHROPIC_AUTH_TOKEN=meself-walk-valdez-backfire
EOF
```

Then open a new terminal (or `source ~/.zshrc`) and `claude` will work
automatically through the bridge.

## Adapters

| Tool | Endpoint | Status |
|---|---|---|
| Claude Code (Anthropic Messages API) | `/anthropic/v1/*` | Working |
| Cursor / OpenAI-compatible tools | `/openai/v1/*` | Planned |

## Configuration

### Environment variables (`.env`)

| Variable | Required | Default | Description |
|---|---|---|---|
| `OPENWEBUI_BASE_URL` | **yes** | `https://pro-chat-api.tamu.ai` | Your OpenWebUI URL (no trailing slash) |
| `OPENWEBUI_TOKEN` | **yes** | — | OpenWebUI API key |
| `OPENWEBUI_MODEL` | recommended | — | Default model ID sent to OpenWebUI when no alias matches |
| `BRIDGE_PORT` | no | `9999` | Port the bridge listens on |
| `BRIDGE_LOG_LEVEL` | no | `info` | `debug` / `info` / `warning` / `error` |
| `BRIDGE_REQUEST_TIMEOUT_S` | no | `600` | Per-request timeout in seconds |
| `BRIDGE_SHARED_SECRET` | no | `meself-walk-valdez-backfire` | Incoming requests must use this as their bearer token |

### Model aliases (`models.yaml`)

AI tools send model names like `claude-sonnet-4-5` or `gpt-4o`. Your OpenWebUI
instance may use different IDs (e.g. `protected.Claude Sonnet 4.5`). The
`models.yaml` file maps between them.

The bridge resolves models in this order:
1. If the tool's requested model matches a key in `models.yaml` → use the mapped value.
2. Otherwise → use `OPENWEBUI_MODEL` from `.env`.
3. Otherwise → forward the name verbatim (OpenWebUI will 404 if it doesn't exist).

The shipped `models.yaml` includes common aliases for Claude, GPT, Gemini, and
other models. **Edit the right-side values** to match your instance's catalog.

To discover your available model IDs:
```bash
curl -s "$OPENWEBUI_BASE_URL/api/models" \
  -H "Authorization: Bearer $OPENWEBUI_TOKEN" \
  | python3 -m json.tool
```

## What gets translated

The Anthropic adapter handles:
- System prompts (string or block list) → OpenAI system message
- Content blocks (text, image, tool_use, tool_result) → OpenAI message format
- Tool schemas (`input_schema`) → OpenAI `function.parameters`
- Tool choice (`auto`/`any`/`tool`/`none`) → OpenAI equivalent
- Streaming SSE translation (OpenAI chunked deltas → Anthropic event sequence)
- Tool-call argument streaming → `input_json_delta` events
- Thinking blocks (with signature) → Anthropic `thinking` content blocks
- Inline `<think>` tag stripping (LiteLLM duplicates thinking output)
- Long tool names (>64 chars) → auto-shortened for Bedrock, restored in responses
- Orphan tool_use blocks (interrupted turns) → auto-stripped to prevent upstream errors

## Limitations

- **Token counts are approximate.** Uses `cl100k_base` (tiktoken), not the exact
  upstream tokenizer. Within ~10% for English text.
- **Prompt caching markers are dropped.** OpenWebUI/LiteLLM may cache internally;
  the bridge cannot control it.
- **Streaming usage is not reported.** `output_tokens` is `0` in streamed
  responses. Non-streaming responses report usage correctly.
- **`max_tokens` must exceed the thinking budget.** If your LiteLLM has extended
  thinking enabled, manual probes with small `max_tokens` (< 1024) will fail
  upstream. Real tools send large values and don't hit this.

## Troubleshooting

**401 Unauthorized from OpenWebUI:**
- Verify your token works directly: `curl -s -o /dev/null -w '%{http_code}' $OPENWEBUI_BASE_URL/api/models -H "Authorization: Bearer $OPENWEBUI_TOKEN"`
- Make sure no stale `OPENWEBUI_TOKEN` is exported in your shell (takes priority over `.env`). Run `unset OPENWEBUI_TOKEN` and restart compose.

**Tool name errors (Bedrock 64-char limit):**
- Handled automatically. The bridge shortens long tool names before sending upstream and restores them in responses. No action needed.

**Empty responses or thinking-budget errors:**
- Your LiteLLM has extended thinking enabled and the request's `max_tokens` is too low. Real AI tools send large values; this only affects manual curl probes.

**Verbose logging:**
- Set `BRIDGE_LOG_LEVEL=debug` in `.env` and restart. The bridge logs every upstream request/response.

## Development

```bash
pip install -e '.[dev]'
OPENWEBUI_BASE_URL=https://your-instance OPENWEBUI_TOKEN=sk-... python -m bridge.main
```

## Repo layout

```
bridge/
  core/
    config.py              # env + models.yaml loader
    openwebui_client.py    # async httpx client for /api/chat/completions
    sse.py                 # event formatter + pipeline-echo filter
  adapters/
    anthropic/
      routes.py            # /anthropic/v1/* FastAPI routes
      translate_request.py # Anthropic Messages -> OpenAI Chat Completions
      translate_response.py# non-streaming response translator
      translate_stream.py  # streaming state machine
      count_tokens.py      # tiktoken approximation
  main.py                  # FastAPI app factory + uvicorn entrypoint
Dockerfile
docker-compose.yml
models.yaml                # model alias map (mounted into container)
.env.example
```

To add a new adapter: create `bridge/adapters/<tool>/`, expose
`build_router(settings) -> APIRouter`, and mount it in `bridge/main.py`.
