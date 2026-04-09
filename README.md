# 🚀 LLMGate

**The Nginx for Local LLMs** — a production-ready orchestration layer for running local AI models.

Instead of talking to Ollama or vLLM directly, your app talks to LLMGate. It handles routing, failover, concurrency, memory monitoring, and streaming — all in one place.

```
Your App
    ↓
[ LLMGate ]
    ↓         ↓         ↓
 Ollama     vLLM    Future models
```

---

## Features

- **Multi-model routing** — automatically sends simple questions to fast small models, complex ones to larger smarter models
- **Automatic failover** — if one model crashes, requests are silently rerouted to another
- **Concurrency control** — handles up to 10 simultaneous requests (configurable)
- **Health monitoring** — checks all models every 30 seconds in the background
- **Memory manager** — monitors RAM and GPU usage, warns before crashes
- **Streaming responses** — word-by-word output like ChatGPT's typing effect
- **Live dashboard** — browser UI showing models, memory, traffic, and a chat tester
- **Unified API** — one interface for Ollama, vLLM, and any future backend

---

## Quick Start

**1. Install Ollama** from [ollama.com](https://ollama.com) and pull a model:
```bash
ollama pull llama3
ollama pull llama3:8b   # optional — enables smart routing
```

**2. Install dependencies:**
```bash
pip install fastapi uvicorn httpx pydantic pydantic-settings psutil
```

**3. Clone and run:**
```bash
git clone https://github.com/kvssyugal/llmgate.git
cd llmgate
python3 main.py
```

**4. Open the dashboard:**
```
http://localhost:8000/dashboard
```

---

## API

### Chat
```bash
curl -X POST http://localhost:8000/chat \
  -H 'Content-Type: application/json' \
  -d '{"message": "What is Python?"}'
```

Response:
```json
{
  "reply": "Python is a high-level programming language...",
  "model_used": "llama3",
  "time_taken_ms": 10866,
  "success": true
}
```

### Streaming
```bash
curl -X POST http://localhost:8000/chat/stream \
  -H 'Content-Type: application/json' \
  -d '{"message": "Explain quantum computing"}'
```

### Other endpoints
| Endpoint | Description |
|---|---|
| `GET /health` | Check if LLMGate is running |
| `GET /models` | List all models and their status |
| `GET /stats` | Live concurrency and memory stats |
| `GET /dashboard` | Open the web dashboard |

---

## Adding Models

Edit `config/settings.py` to add models:

```python
MODELS = [
    ModelConfig(name="llama3",    url="http://localhost:11434", type="ollama", size="medium"),
    ModelConfig(name="llama3:8b", url="http://localhost:11434", type="ollama", size="small"),
    # vLLM (Linux + NVIDIA GPU required):
    # ModelConfig(name="mistral", url="http://localhost:8001", type="vllm", size="medium"),
]
```

No other changes needed — LLMGate auto-detects and health-checks new models on startup.

---

## Project Structure

```
llmgate/
├── main.py               # Entry point
├── dashboard.html        # Live web dashboard
├── api/
│   ├── routes.py         # All endpoints
│   └── schemas.py        # Request/response shapes
├── adapters/
│   ├── ollama.py         # Ollama backend
│   └── vllm.py           # vLLM backend
├── core/
│   ├── router.py         # Smart model selection
│   └── failover.py       # Health checks + auto-retry
├── concurrency/
│   └── handler.py        # Concurrent request control
├── memory/
│   └── manager.py        # RAM + GPU monitoring
└── config/
    └── settings.py       # All configuration
```

---

## Built With

- [FastAPI](https://fastapi.tiangolo.com) — API framework
- [Ollama](https://ollama.com) — Local model runner
- [httpx](https://www.python-httpx.org) — Async HTTP client
- [Pydantic](https://docs.pydantic.dev) — Data validation
- [psutil](https://psutil.readthedocs.io) — System monitoring

---

## License

MIT
