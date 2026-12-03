from pathlib import Path

# Main project directory
PROJECT_ROOT = Path(__file__).resolve().parents[1]

# Ollama model
MODEL_NAME = "llama3.2:3b"

# Folder for automatically generated text files
TEST_FILES_DIR = PROJECT_ROOT / "outputs" / "test_files"

# SQLite memory database
MEMORY_DB = PROJECT_ROOT / "data" / "memory" / "agent_memory.db"

# RAG configuration
EMBEDDING_MODEL = "qwen3-embedding:0.6b"

RAG_COLLECTION = "university_knowledge"

KNOWLEDGE_BASE_DIR = PROJECT_ROOT / "data" / "knowledge_base"

VECTOR_STORE_DIR = PROJECT_ROOT / "data" / "vector_store"

# Google Calendar configuration
CREDENTIALS_DIR = PROJECT_ROOT / "credentials"

GOOGLE_CREDENTIALS_FILE = CREDENTIALS_DIR / "google_credentials.json"

GOOGLE_TOKEN_FILE = CREDENTIALS_DIR / "google_token.json"

CALENDAR_TIMEZONE = "Asia/Colombo"