"""Settings, read from environment variables (see .env.example)."""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def _load_dotenv(path: Path) -> None:
    if not path.exists():
        return
    for line in path.read_text().splitlines():
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            key, value = line.split("=", 1)
            os.environ.setdefault(key.strip(), value.strip())


_load_dotenv(ROOT / ".env")

DATA_DIR = Path(os.getenv("DATA_DIR", ROOT / "data"))
GRAPH_JSON = DATA_DIR / "graph.json"

# Graph database: "ladybug" (embedded, no server) or "neo4j"
GRAPH_BACKEND = os.getenv("GRAPH_BACKEND", "ladybug").lower()
LADYBUG_PATH = DATA_DIR / "graph.lbug"
NEO4J_URI = os.getenv("NEO4J_URI", "bolt://localhost:7687")
NEO4J_USER = os.getenv("NEO4J_USER", "neo4j")
NEO4J_PASSWORD = os.getenv("NEO4J_PASSWORD", "")

# Embeddings. Set EMBED_MODEL_PATH to use a local copy of the ONNX model.
EMBED_MODEL = os.getenv("EMBED_MODEL", "sentence-transformers/all-MiniLM-L6-v2")
EMBED_MODEL_PATH = os.getenv("EMBED_MODEL_PATH") or None

# LLM: any server with an OpenAI-style API (Ollama, OpenAI, vLLM, ...).
# Leave LLM_BASE_URL empty to run without an LLM.
LLM_BASE_URL = os.getenv("LLM_BASE_URL", "").rstrip("/")
LLM_API_KEY = os.getenv("LLM_API_KEY", "not-needed")
LLM_TIMEOUT = float(os.getenv("LLM_TIMEOUT", "120"))
# Each agent can use a different model.
FINDER_MODEL = os.getenv("FINDER_MODEL", "llama3.2:3b")
WRITER_MODEL = os.getenv("WRITER_MODEL", "qwen2.5:7b")
