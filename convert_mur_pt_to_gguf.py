#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Convert Kotik Mur model (config.json + model.safetensors + tokenizer.json) to GGUF.

Usage:
    python convert_mur_to_gguf.py <mur_model_dir> -o mur-150m-f16.gguf [--outtype f16|f32|bf16]

GGUF contract for arch "mur" (see MUR_ARCH.md):
  - token_embd.weight is tied with output (no separate output.weight unless untied)
  - GLA layers (i % full_attention_interval != interval - 1):
      blk.i.attn_q/k/v.weight, blk.i.attn_output.weight,
      blk.i.attn_q_norm.weight, blk.i.attn_k_norm.weight,
      blk.i.attn_gate.weight, blk.i.attn_gate.bias,      # per-head log-decay gate: g = -softplus(Wx+b)
      blk.i.ssm_conv1d.weight [K, 3*H*D], blk.i.ssm_conv1d.bias   # depthwise conv over q|k|v
  - Full GQA layers: blk.i.attn_q/k/v.weight, attn_output.weight, attn_q_norm/k_norm.weight
  - Per layer: blk.i.attn_norm.weight, blk.i.ffn_norm.weight, blk.i.ffn_gate/up/down.weight,
               blk.i.layer_output_scale.weight (scalar, multiplies (attn_out + ffn_out))
  - n-gram PLE: ngram_ple.table.weight [heads*buckets, dim], ngram_ple.proj.weight [hidden, heads*dim]
"""
import argparse, json, os, sys
import numpy as np

GGUF_PY = "/mnt/a/robolamp-src/llama.cpp-9a9ca8bef3f44a71d6400e273818e21be4b54448/gguf-py"
if os.path.isdir(GGUF_PY):
    sys.path.insert(0, GGUF_PY)
import gguf  # noqa: E402

DTYPES = {
    "f32": (np.float32, gguf.GGMLQuantizationType.F32),
    "f16": (np.float16, gguf.GGMLQuantizationType.F16),
    "bf16": (None, gguf.GGMLQuantizationType.BF16),
}


def to_bf16(t: np.ndarray) -> np.ndarray:
    u = t.astype(np.float32).view(np.uint32)
    u = u + 0x7FFF + ((u >> 16) & 1)
    return (u >> 16).astype(np.uint16).view(gguf.GGMLQuantizationType.BF16.numpy_dtype)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model_dir")
    ap.add_argument("-o", "--out", required=True)
    ap.add_argument("--outtype", choices=["f32", "f16", "bf16"], default="f16")
    ap.add_argument("--context-length", type=int, default=8192)
    ap.add_argument("--ckpt", default=None, help="torch ckpt (ckpt_latest.pt) instead of model.safetensors")
    args = ap.parse_args()
    d = args.model_dir
    cfg = json.load(open(os.path.join(d, "config.json"), encoding="utf-8"))
    if args.ckpt:
        import torch
        ck = torch.load(args.ckpt, map_location="cpu", weights_only=False)
        m = ck["model"] if isinstance(ck, dict) and "model" in ck else ck
        sd = {k: (v.detach().float().numpy() if v.dtype in (torch.float16, torch.bfloat16) and False else v.detach().numpy()) for k, v in m.items() if not k.startswith("mtp.")}
    else:
        from safetensors.numpy import load_file
        sd = load_file(os.path.join(d, "model.safetensors"))
    if "model.embed_tokens.weight" not in sd and "lm_head.weight" in sd:
        sd["model.embed_tokens.weight"] = sd["lm_head.weight"]
    np_dtype, qtype = DTYPES[args.outtype]

    def conv(np_arr):
        a = np.ascontiguousarray(np_arr, dtype=np.float32)
        if args.outtype == "f32":
            return a
        if args.outtype == "bf16":
            return np.ascontiguousarray(to_bf16(a))
        return a.astype(np.float16)

    w = gguf.GGUFWriter(args.out, "mur")
    arch = "mur"
    H = cfg["hidden_size"]
    I = cfg["intermediate_size"]
    NH = cfg["num_attention_heads"]
    NKV = cfg["num_key_value_heads"]
    HD = cfg["head_dim"]
    L = cfg["num_hidden_layers"]
    ple = cfg.get("ngram_ple") or {}
    w.add_name(os.path.basename(d.rstrip("/")))
    w.add_context_length(args.context_length)
    w.add_embedding_length(H)
    w.add_block_count(L)
    w.add_feed_forward_length(I)
    w.add_head_count(NH)
    w.add_head_count_kv(NKV)
    w.add_key_length(HD)
    w.add_value_length(HD)
    w.add_layer_norm_rms_eps(float(cfg["rms_norm_eps"]))
    w.add_rope_freq_base(float(cfg.get("rope_theta", 10000.0)))
    w.add_rope_dimension_count(HD)
    w.add_uint32(f"{arch}.full_attention_interval", int(cfg.get("full_attention_interval", 4)))
    w.add_float32(f"{arch}.embedding_scale", float(cfg.get("embedding_scale", 1.0)))
    w.add_bool(f"{arch}.tie_word_embeddings", bool(cfg.get("tie_word_embeddings", True)))
    w.add_string(f"{arch}.ffn_type", str(cfg.get("ffn_type", "swiglu")))
    w.add_uint32(f"{arch}.linear_attention.head_count", int(cfg.get("linear_attention_heads", NH)))
    w.add_uint32(f"{arch}.linear_attention.head_dim", int(cfg.get("linear_head_dim", HD)))
    w.add_uint32(f"{arch}.linear_attention.conv_kernel", int(cfg.get("linear_conv_kernel", 4)))
    w.add_uint32(f"{arch}.linear_attention.chunk_size", int(cfg.get("linear_chunk_size", 64)))
    if ple:
        w.add_uint32(f"{arch}.ngram_ple.max_n", int(ple.get("max_n", 3)))
        w.add_uint32(f"{arch}.ngram_ple.heads", int(ple.get("heads", 8)))
        w.add_uint32(f"{arch}.ngram_ple.buckets", int(ple.get("buckets", 65536)))
        w.add_uint32(f"{arch}.ngram_ple.dim", int(ple.get("dim", 16)))
    if cfg.get("attention_sink"):
        raise SystemExit("attention_sink not supported yet")
    if cfg.get("ffn_type", "swiglu") != "swiglu":
        raise SystemExit("only dense swiglu implemented in this converter version")
    if cfg.get("kv_compress_ratio", 1) != 1 or cfg.get("sparse_top_k", 0):
        raise SystemExit("kv compression not supported")

    # ---- tensors ----
    added = {}

    def add(name, arr, shape=None, f32=False):
        arr = np.asarray(arr)
        # 1D tensors (norms, biases, scales) stay F32, like the standard GGUF convention
        if f32 or arr.ndim == 1:
            a = np.ascontiguousarray(arr, dtype=np.float32)
        else:
            a = conv(arr)
        w.add_tensor(name, a)
        added[name] = a.shape

    add("token_embd.weight", sd["model.embed_tokens.weight"])
    add("output_norm.weight", sd["model.norm.weight"])
    if not cfg.get("tie_word_embeddings", True) and "lm_head.weight" in sd:
        add("output.weight", sd["lm_head.weight"])
    if "model.ngram_ple.table.weight" in sd:
        add("ngram_ple.table.weight", sd["model.ngram_ple.table.weight"])
        add("ngram_ple.proj.weight", sd["model.ngram_ple.proj.weight"])

    for i in range(L):
        s = f"model.layers.{i}."
        o = f"blk.{i}."
        add(o + "attn_norm.weight", sd[s + "attn_norm.weight"])
        add(o + "ffn_norm.weight", sd[s + "ffn_norm.weight"])
        add(o + "layer_output_scale.weight", np.array([float(sd[s + "block_scale"].reshape(-1)[0])] if (s + "block_scale") in sd else [1.0], dtype=np.float32), f32=True)
        add(o + "ffn_gate.weight", sd[s + "ffn.w1.weight"])
        add(o + "ffn_up.weight", sd[s + "ffn.w3.weight"])
        add(o + "ffn_down.weight", sd[s + "ffn.w2.weight"])
        if (s + "attn.conv.weight") in sd:
            # PyTorch builds the conv input as cat([q,k,v], dim=-1).reshape(B,T,3*H*D):
            # channel order is [head, part(q/k/v), dim], while after the conv the same flat
            # buffer is reinterpreted as [part, head, dim]. The conv itself is depthwise,
            # so to reproduce this exact function in ggml (which concatenates [q|k|v] as
            # [part, head, dim]) we permute the q/k/v projection rows by the same layout
            # and keep the conv weights/bias in the original PyTorch channel order.
            LH = int(cfg.get("linear_attention_heads", NH))
            LD = int(cfg.get("linear_head_dim", HD))
            qw = sd[s + "attn.q_proj.weight"]; kw = sd[s + "attn.k_proj.weight"]; vw = sd[s + "attn.v_proj.weight"]
            a = np.stack([qw, kw, vw], axis=0).reshape(3, LH, LD, -1).transpose(1, 0, 2, 3).reshape(3 * LH * LD, -1)
            hd = LH * LD
            add(o + "attn_q.weight", a[:hd])
            add(o + "attn_k.weight", a[hd:2 * hd])
            add(o + "attn_v.weight", a[2 * hd:])
            add(o + "attn_output.weight", sd[s + "attn.o_proj.weight"])
            add(o + "attn_q_norm.weight", sd[s + "attn.q_norm.weight"])
            add(o + "attn_k_norm.weight", sd[s + "attn.k_norm.weight"])
            add(o + "attn_gate.weight", sd[s + "attn.gate_proj.weight"])
            add(o + "attn_gate.bias", sd[s + "attn.gate_proj.bias"], f32=True)
            cw = sd[s + "attn.conv.weight"]  # [3*H*D, 1, K] -> GGUF [K, 3*H*D]
            add(o + "ssm_conv1d.weight", np.squeeze(cw, axis=1).copy(), f32=True)
            add(o + "ssm_conv1d.bias", sd[s + "attn.conv.bias"], f32=True)
        else:
            add(o + "attn_q.weight", sd[s + "attn.q_proj.weight"])
            add(o + "attn_k.weight", sd[s + "attn.k_proj.weight"])
            add(o + "attn_v.weight", sd[s + "attn.v_proj.weight"])
            add(o + "attn_output.weight", sd[s + "attn.o_proj.weight"])
            add(o + "attn_q_norm.weight", sd[s + "attn.q_norm.weight"])
            add(o + "attn_k_norm.weight", sd[s + "attn.k_norm.weight"])

    # ---- tokenizer (byte-level BPE, gpt2 style) ----
    tk = json.load(open(os.path.join(d, "tokenizer.json"), encoding="utf-8"))
    vocab = tk["model"]["vocab"]
    V = int(cfg["vocab_size"])
    tokens = [None] * V
    for t, idx in vocab.items():
        if 0 <= idx < V:
            tokens[idx] = t
    added_toks = {a["id"]: a for a in tk.get("added_tokens", [])}
    for i, a in added_toks.items():
        if 0 <= i < V:
            tokens[i] = a["content"]
    assert all(t is not None for t in tokens), "vocab gaps"
    merges = [" ".join(m) if isinstance(m, list) else m for m in tk["model"]["merges"]]
    types = [gguf.TokenType.NORMAL] * V
    for i, a in added_toks.items():
        if 0 <= i < V and (a.get("special") or a.get("normalized") is False):
            types[i] = gguf.TokenType.CONTROL
    w.add_tokenizer_model("gpt2")
    w.add_tokenizer_pre("gpt-2")
    w.add_token_list(tokens)
    w.add_token_types(types)
    w.add_token_merges(merges)
    w.add_bos_token_id(1)
    w.add_eos_token_id(2)
    w.add_pad_token_id(0)
    w.add_add_bos_token(False)
    w.add_add_eos_token(False)
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()
    print("wrote", args.out, "tensors", len(added), "tokens", V, "merges", len(merges))


if __name__ == "__main__":
    main()
