import os
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
DB_PATH = Path(os.environ.get("APP_DB", BASE_DIR / "data.db"))
REA_PACKAGE = os.environ.get("REA_PACKAGE", "rea-agents@7.2.0")

# None means no artificial limit; kept configurable for tests or local overrides.
MAX_HEADER = None           # safetensors header bytes
MAX_TEXT_FILE = None        # repo text file size to download
MAX_TEXT_SENT = 8_000       # characters per read; the LLM reads on with offset
MAX_FULL_VIEW = 40_000      # larger JSON and text files are condensed for the LLM
MAX_TOTAL_READ = None       # total file characters given to the LLM in one job
MAX_SHARDS = None           # weights files of one type to inspect
GGUF_PREFIX = 16_000_000    # bytes fetched from the start of a GGUF file
MAX_DATA = None             # largest weight area a header may declare
MAX_REA_LLM_CHARS = 32_000  # max REA characters passed to LLM (full output stays in report)
MAX_STEPS = 100
MAX_FIXES = 5

# Hardware estimation constants used in report.md
VRAM_MULTIPLIER = 1.25
RAM_MULTIPLIER = 1.5
RAM_OVERHEAD_GB = 1.0
GPU_REQUIRED_VRAM_GB = 4.0
DISK_OVERHEAD_GB = 1.5
