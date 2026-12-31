# Mur architecture for llama.cpp (clean-room proposal)

Architecture name: `mur` (Kotik Mur / Librenox). Decoder-only hybrid LM.

Per layer `i` (0..block_count-1), `full_attention_interval = 4`:
- `i % 4 == 3` -> FullAttention: GQA (q: n_head, k/v: n_head_kv, head_dim), RoPE (theta 1e6,
  adjacent-pair layout = ggml rope type NORM / GPT-J), QK RMSNorm (per head, over head_dim),
  causal SDPA, o_proj. No bias, no attention sink.
- otherwise -> LinearRecurrent (Gated Linear Attention):
  - q,k,v = W x (n_head * head_dim each), then depthwise causal conv1d kernel=4 over the
    concatenated [q|k|v] channels (left pad 3 zeros) + gelu; q/k RMSNorm per head;
  - per-head log-decay: g = -softplus(W_gate x + b_gate)  (float32)
  - recurrence (state S [H, D, D] float32, init 0):
      a_t = exp(g_t); S_t = a_t * S_{t-1} + k_t^T v_t; o_t = (q_t * 1/sqrt(D)) @ S_t
  - chunked form (chunk=64) is mathematically equivalent for prefill.
- FFN: SwiGLU: down(silu(gate(x)) * up(x)), no bias.
- residual block with per-layer scalar `block_scale` (initialised to 0 for layers added during
  dense growth; multiplies the sum attn_out + ffn_out before adding back to the residual).
- RMSNorm pre-attention and pre-FFN; final RMSNorm; input embedding scale 1.0.
- Token embedding is tied with output projection.

n-gram PLE (position-local feature embedding, added to input embeddings):
  max_n=3, heads=8, buckets=65536, dim=16, HASH_MUL=1000003
  n_seed[n] = n*104729+3 (n=2..max_n), head_seed[h] = h*7919+17
  For each n in 2..max_n, for each head h:
     hval = 0; for pos in 0..n-1: tok = input_id[t - n + 1 + pos] (pad with 0 for t<0)
     hval = (hval*1000003 + tok + n_seed[n] + head_seed[h]) mod buckets
     e[n,h] = table[h*buckets + hval]        # table: [heads*buckets, dim]
  ple = proj(concat over h of sum_n e[n,h])   # proj: [hidden, heads*dim]
  x = embed_tokens[tok] * embedding_scale + ple

## GGUF keys (`<arch>` = `mur`)
- general.architecture = "mur"
- mur.context_length, mur.embedding_length, mur.block_count, mur.feed_forward_length
- mur.attention.head_count, mur.attention.head_count_kv, mur.attention.key_length,
  mur.attention.value_length, mur.attention.layer_norm_rms_epsilon, mur.rope.freq_base,
  mur.rope.dimension_count
- mur.full_attention_interval, mur.embedding_scale, mur.tie_word_embeddings, mur.ffn_type
- mur.linear_attention.head_count, mur.linear_attention.head_dim,
  mur.linear_attention.conv_kernel, mur.linear_attention.chunk_size
- mur.ngram_ple.max_n, mur.ngram_ple.heads, mur.ngram_ple.buckets, mur.ngram_ple.dim
- tokenizer.ggml.model = "gpt2", pre = "gpt-2", bos=1, eos=2, pad=0 (byte-level BPE 64k)

## Tensors
- token_embd.weight [hidden, vocab] (tied; output.weight only if untied)
- output_norm.weight [hidden]
- ngram_ple.table.weight [dim, heads*buckets]
- ngram_ple.proj.weight [heads*dim, hidden]
- blk.i.attn_norm.weight, blk.i.ffn_norm.weight, blk.i.block_scale (1)
- blk.i.ffn_gate.weight [hidden, inter], blk.i.ffn_up.weight [hidden, inter],
  blk.i.ffn_down.weight [inter, hidden]
- full layers: blk.i.attn_q.weight, attn_k.weight, attn_v.weight, attn_output.weight,
  attn_q_norm.weight [head_dim], attn_k_norm.weight [head_dim]
- GLA layers: same q/k/v/output, q_norm/k_norm,
  blk.i.attn_gate.weight [hidden, n_head], blk.i.attn_gate.bias [n_head],
  blk.i.attn_conv1d.weight [K, 3*n_head*head_dim], blk.i.attn_conv1d.bias [3*n_head*head_dim]

## Status
- [x] GGUF export: convert_mur_to_gguf.py (Mur-150M -> mur-150m-f16.gguf, 216 tensors)
- [ ] llama.cpp: arch enum, gguf keys/tensors, model loader, mur.cpp graph (full attn + GLA),
      GGUF runtime checks against PyTorch logits
- [ ] MoE variant (ffn_type=moe) + dense 1B growth config
