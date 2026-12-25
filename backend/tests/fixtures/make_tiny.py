"""Write tiny.safetensors (one 2x2 F32 tensor of zeros) next to this script.

Use it to try REA's inspect_model_artifact without any download.
"""
import json
import struct
from pathlib import Path

header = json.dumps(
    {"w": {"dtype": "F32", "shape": [2, 2], "data_offsets": [0, 16]}}
).encode()

out = Path(__file__).with_name("tiny.safetensors")
out.write_bytes(struct.pack("<Q", len(header)) + header + bytes(16))
print(out)
