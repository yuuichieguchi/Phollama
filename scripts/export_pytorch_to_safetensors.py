#!/usr/bin/env python3
"""
Export a PyTorch PHOTON (arXiv:2512.20687v2) checkpoint into a SafeTensors directory
ready for `Phollama convert --in <dir> --out model.phuf --quant q8_0`.

Expected state_dict naming convention:
  - embed_0.weight                                    [vocab_size, d_embed_0]
  - enc.{l}.chunker.weight                            [D_l, C_l * D_{l-1}] (when chunker_has_linear=True)
  - enc.{l}.layers.{i}.{attn_norm,wq,wk,wv,wo,ffn_norm,w_gate,w_up,w_down}.weight
  - enc.{l}.norm.weight                               [D_l]
  - dec.{l}.start_latent                              [D_l]
  - dec.{l}.converter.weight                          [R_l * d_target, D_l]
  - dec.{l}.step_seed                                 [d_target] (optional, for l >= 2)
  - dec.1.token_embed.weight                          [vocab_size, D_1]
  - dec.{l}.layers.{i}.{attn_norm,wq,wk,wv,wo,ffn_norm,w_gate,w_up,w_down}.weight
  - dec.{l}.norm.weight                               [d_target]
  - lm_head.weight                                    [vocab_size, D_1]
"""

import argparse
import json
import os
import shutil


def main() -> None:
    parser = argparse.ArgumentParser(description="Export PyTorch PHOTON checkpoint for Phollama")
    parser.add_argument("--checkpoint", required=True, help="Path to PyTorch .pt / .bin state_dict")
    parser.add_argument("--config", required=True, help="Path to PHOTON config.json")
    parser.add_argument("--tokenizer", default=None, help="Optional HuggingFace tokenizer.json")
    parser.add_argument("--out-dir", required=True, help="Output directory for Phollama convert")
    args = parser.parse_args()

    import torch
    from safetensors.torch import save_file

    os.makedirs(args.out_dir, exist_ok=True)

    with open(args.config, "r", encoding="utf-8") as f:
        cfg = json.load(f)

    with open(os.path.join(args.out_dir, "config.json"), "w", encoding="utf-8") as f:
        json.dump(cfg, f, indent=2)

    if args.tokenizer and os.path.isfile(args.tokenizer):
        shutil.copy2(args.tokenizer, os.path.join(args.out_dir, "tokenizer.json"))

    state = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    if "state_dict" in state and isinstance(state["state_dict"], dict):
        state = state["state_dict"]

    clean_tensors = {}
    for k, v in state.items():
        if k.endswith(("attn_norm.weight", "ffn_norm.weight", ".norm.weight", "start_latent", "step_seed")):
            clean_tensors[k] = v.detach().contiguous().to(torch.float32)
        else:
            clean_tensors[k] = v.detach().contiguous()

    save_file(clean_tensors, os.path.join(args.out_dir, "model.safetensors"))
    print(f"Saved {len(clean_tensors)} tensors to {args.out_dir}/model.safetensors")
    print(f"Next step: ./build/Phollama convert --in {args.out_dir} --out model.phuf --quant q8_0")


if __name__ == "__main__":
    main()
