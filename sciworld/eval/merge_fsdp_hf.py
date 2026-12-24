#!/usr/bin/env python3
"""Merge an RLVMR (verl) FSDP actor checkpoint into a Hugging Face model directory.

RLVMR's scripts/model_merger.py imports megatron; this keeps only its FSDP branch:
 - world_size==1: the shard is a plain state_dict.
 - world_size>1 : DTensor shards are concatenated along their shard dim.

    python merge_fsdp_hf.py --hf_model_path $SFT_MODEL --local_dir $OUTPUT_DIR/xtree_1.5b_g01_s0/global_step_100/actor --target_dir $OUT
"""
import argparse
import os
import re

import torch
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

ap = argparse.ArgumentParser()
ap.add_argument("--hf_model_path", required=True, help="warm-start HF dir (config and tokenizer)")
ap.add_argument("--local_dir", required=True, help=".../global_step_N/actor")
ap.add_argument("--target_dir", required=True)
args = ap.parse_args()

# discover world_size from filenames
world_size = None
for fn in os.listdir(args.local_dir):
    m = re.match(r"model_world_size_(\d+)_rank_0\.pt", fn)
    if m:
        world_size = int(m.group(1))
        break
assert world_size, f"no model_world_size_*_rank_0.pt in {args.local_dir}"
os.makedirs(args.target_dir, exist_ok=True)
print(f"[merge] base={args.hf_model_path} world_size={world_size}")

def load_rank(r):
    return torch.load(os.path.join(args.local_dir, f"model_world_size_{world_size}_rank_{r}.pt"),
                      map_location="cpu", weights_only=False)

if world_size == 1:
    sd = load_rank(0)
    sd = {k: (v.to(torch.bfloat16) if torch.is_floating_point(v) else v) for k, v in sd.items()}
else:
    from torch.distributed._tensor import DTensor
    shards = [load_rank(r) for r in range(world_size)]
    keys = list(shards[0].keys())
    sd = {}
    for k in keys:
        parts, placement = [], None
        full = None
        for s in shards:
            t = s[k]
            if isinstance(t, DTensor):
                parts.append(t._local_tensor.to(torch.bfloat16))
                placement = t.placements[0]
            else:
                full = t.to(torch.bfloat16) if torch.is_floating_point(t) else t
        if full is not None:
            sd[k] = full
        elif placement is not None and placement.is_replicate():
            sd[k] = parts[0]
        else:  # Shard placement -> concat along shard dim
            dim = placement.dim if placement is not None else 0
            sd[k] = torch.cat(parts, dim=dim).contiguous()

cfg = AutoConfig.from_pretrained(args.hf_model_path)
model = AutoModelForCausalLM.from_config(cfg, torch_dtype=torch.bfloat16)
missing, unexpected = model.load_state_dict(sd, strict=False)
assert not unexpected, f"unexpected keys: {unexpected[:8]}"
missing = [m for m in missing if not (getattr(cfg, "tie_word_embeddings", False) and m == "lm_head.weight")]
assert not missing, f"missing keys: {missing[:8]}"
model.save_pretrained(args.target_dir, safe_serialization=True)
AutoTokenizer.from_pretrained(args.hf_model_path).save_pretrained(args.target_dir)
print(f"[merge] wrote {args.target_dir}; config={os.path.isfile(os.path.join(args.target_dir,'config.json'))}")
