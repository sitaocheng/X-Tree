import sys
from pathlib import Path

WEBARENA = Path(__file__).resolve().parents[1]
for p in (WEBARENA.parent, WEBARENA / "train", WEBARENA / "data"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))
