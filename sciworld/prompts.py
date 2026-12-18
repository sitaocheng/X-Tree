"""RLVMR ScienceWorld prompt templates, read from the RLVMR checkout.

The SFT prompts use the cold-start templates (no available-actions block); evaluation uses
the multiple-choice templates (with the block), exactly as RLVMR trains and evaluates.
"""
import importlib.util
import os


def _load(path):
    spec = importlib.util.spec_from_file_location(os.path.basename(path)[:-3], path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def load_templates(rlvmr_dir=None):
    """Return (sft_first, sft_step, eval_first, eval_step) template strings."""
    rlvmr_dir = rlvmr_dir or os.environ["RLVMR_DIR"]
    base = os.path.join(rlvmr_dir, "agent_system", "environments", "prompts")
    cs = _load(os.path.join(base, "cold_start.py"))
    mc = _load(os.path.join(base, "sciworld.py"))
    return (cs.SCIWORLD_TEMPLATE_NO_HIS_CS, cs.SCIWORLD_TEMPLATE_CS,
            mc.SCIWORLD_TEMPLATE_NO_HIS_MC, mc.SCIWORLD_TEMPLATE_MC)
