import importlib.util
import os
import sys

SW = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ROOT = os.path.dirname(SW)
if importlib.util.find_spec("xtree") is None:
    sys.path.append(ROOT)
if os.environ.get("RLVMR_DIR"):
    sys.path.insert(0, os.environ["RLVMR_DIR"])


def load(relpath, name):
    """Import a file from sciworld/ without touching the RLVMR package namespace."""
    spec = importlib.util.spec_from_file_location(name, os.path.join(SW, relpath))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod
