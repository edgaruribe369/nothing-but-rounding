"""Makes test files: honest GGUF, MLX and FP8 copies of a small original, and copies of a harmlessly changed one.
The integers come from the real quantizer of llama.cpp (reference.py); the MLX and FP8 rules are written out here."""
import json, os, struct, sys
import numpy as np
from files import Place, safetensors
from formats import F, GGUF, f32_to_bf16
from genuine import to_f32, heads
from reference import quantize
import small

PART = {"input_layernorm": "attn_norm", "post_attention_layernorm": "ffn_norm", "self_attn.q_proj": "attn_q", "self_attn.k_proj": "attn_k", "self_attn.v_proj": "attn_v", "self_attn.o_proj": "attn_output",
        "self_attn.q_norm": "attn_q_norm", "self_attn.k_norm": "attn_k_norm", "mlp.gate_proj": "ffn_gate", "mlp.up_proj": "ffn_up", "mlp.down_proj": "ffn_down",
        "shared_mlp.gate_half": "ffn_gate", "shared_mlp.up_half": "ffn_up", "shared_mlp.output_linear": "ffn_down"}


def gguf_name(n):
    n, _, e = n.rpartition(".")
    if n.startswith("model.layers."): _, _, i, p = n.split(".", 3); return f"blk.{i}.{PART[p]}.{e}"
    return {"model.embed_tokens": "token_embd", "model.norm": "output_norm", "lm_head": "output"}[n] + "." + e


def pack(v):
    if isinstance(v, bool): return 7, struct.pack("<?", v)
    if isinstance(v, int): return 4, struct.pack("<I", v)
    if isinstance(v, float): return 6, struct.pack("<f", v)
    if isinstance(v, str): b = v.encode(); return 8, struct.pack("<Q", len(b)) + b
    t = pack(v[0])[0]; return 9, struct.pack("<IQ", t, len(v)) + b"".join(pack(x)[1] for x in v)


def write_gguf(path, keys, tensors):
    """tensors: list of (name, shape, kind, bytes)"""
    head = b"GGUF" + struct.pack("<IQQ", 3, len(tensors), len(keys))
    for k, v in keys.items(): b = k.encode(); t, d = pack(v); head += struct.pack("<Q", len(b)) + b + struct.pack("<I", t) + d
    at = 0
    for n, shape, kind, b in tensors:
        s = n.encode(); head += struct.pack("<Q", len(s)) + s + struct.pack("<I", len(shape)) + b"".join(struct.pack("<Q", x) for x in shape[::-1]) + struct.pack("<IQ", GGUF[kind][0], at); at += -(-len(b) // 32) * 32
    with open(path, "wb") as f:
        f.write(head + bytes(-len(head) % 32))
        for _, _, _, b in tensors: f.write(b); f.write(bytes(-len(b) % 32))


def originals(folder):
    p = Place(folder); return p, json.loads(p.small("config.json")), safetensors(p)


def settings(p, conf, arch):
    words, merges = small.vocabulary(p); t = small.template(p); n = conf["vocab_size"]
    k = {"general.architecture": arch, f"{arch}.block_count": conf["num_hidden_layers"], f"{arch}.embedding_length": conf["hidden_size"], f"{arch}.feed_forward_length": conf["intermediate_size"], f"{arch}.attention.head_count": conf["num_attention_heads"],
         f"{arch}.attention.head_count_kv": conf["num_key_value_heads"], f"{arch}.attention.layer_norm_rms_epsilon": float(conf["rms_norm_eps"]), f"{arch}.rope.freq_base": float(conf.get("rope_theta") or 10000.), f"{arch}.context_length": conf["max_position_embeddings"],
         "tokenizer.ggml.tokens": [words.get(i, f"[PAD{i}]") for i in range(n)], "tokenizer.ggml.merges": merges}
    if isinstance(conf.get("eos_token_id"), int): k["tokenizer.ggml.eos_token_id"] = conf["eos_token_id"]
    if t: k["tokenizer.chat_template"] = t
    return k


FALLBACK = {"Q2_K": "Q4_0", "Q3_K": "Q4_0", "IQ4_XS": "Q4_0", "Q4_K": "Q5_0", "Q5_K": "Q5_1", "Q6_K": "Q8_0"}    # rows that are not a multiple of 256, as in llama-quantize


def gguf_copy(folder, path, kind, weights=None, change=None, build="on", arch=None, via=None, only=None):
    """kind: format of the matrices. weights: function(name, columns) -> importance per column. change: function(name, x) -> x. via: 'f16' for a stop at half precision"""
    p, conf, ts = originals(folder); arch = arch or conf["model_type"]; out = []
    def pieces():
        for n, t in ts.items():
            x = to_f32(t.file.read(t.at, t.size), t.kind).reshape(t.shape)
            if change: x = np.ascontiguousarray(change(n, x), F)
            if n.endswith("shared_mlp.input_linear.weight"): h = len(x) // 2; yield n.replace("input_linear", "gate_half"), x[:h]; yield n.replace("input_linear", "up_half"), x[h:]      # Granite keeps two matrices in one
            else: yield n, x
    for n, x in pieces():
        if via == "f16": x = x.astype(np.float16).astype(F)
        g = gguf_name(n)
        if arch == "llama" and ("q_proj" in n or "k_proj" in n) and x.ndim == 2: x = x[heads(conf["num_attention_heads" if "q_proj" in n else "num_key_value_heads"], len(x))]
        if x.ndim < 2: out.append((g, x.shape, "F32", x.tobytes())); continue
        k = kind if x.shape[1] % GGUF[kind][1] == 0 else FALLBACK[kind]
        if k in ("F16", "BF16"): b = (x.astype("<f2") if k == "F16" else f32_to_bf16(x)).tobytes()
        else: b = quantize(k, x, weights(n, x.shape[1]) if weights else None, build).tobytes()
        out.append((g, x.shape, k, b))
    keys = settings(p, conf, arch); write_gguf(path, only(keys) if only else keys, out); return path


def write_safetensors(path, tensors):
    """tensors: name -> (dtype, shape, bytes)"""
    head, at = {}, 0
    for n, (d, s, b) in tensors.items(): head[n] = {"dtype": d, "shape": list(s), "data_offsets": [at, at + len(b)]}; at += len(b)
    h = json.dumps(head).encode(); h += b" " * (-len(h) % 8)
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(h)) + h)
        for _, _, b in tensors.values(): f.write(b)


def folder_copy(source, out, convert, note):
    os.makedirs(out, exist_ok=True); p, conf, ts = originals(source); new = {}
    for n, t in ts.items():
        x = to_f32(t.file.read(t.at, t.size), t.kind).reshape(t.shape); new.update(convert(n, x, t) or {n: (t.kind, t.shape, t.file.read(t.at, t.size).tobytes())})
    write_safetensors(f"{out}/model.safetensors", new); json.dump({**conf, **note}, open(f"{out}/config.json", "w"))
    for f in ("tokenizer.json", "tokenizer_config.json", "generation_config.json", "chat_template.jinja"):
        b = p.small(f)
        if b: open(f"{out}/{f}", "wb").write(b)
    return out


def bf16(x): return f32_to_bf16(x).astype("<u2").tobytes()


def mlx_rule(x, bits, group):
    """MLX: ops.cpp, affine_quantize"""
    g = x.reshape(-1, group); lo, hi = g.min(1), g.max(1); top = F(2 ** bits - 1); left = np.abs(lo) > np.abs(hi); s = np.maximum((hi - lo) / top, F(1e-7)); s = np.where(left, s, -s); e = np.where(left, lo, hi)
    n = np.rint(e / s); s = np.where(n != 0, e / np.where(n == 0, 1, n), s).astype(F); b = np.where(n != 0, e, F(0)); q = np.clip(np.rint((g - b[:, None]) / s[:, None]), 0, top).astype(np.uint8)
    raw = np.packbits((q[..., None] >> np.arange(bits, dtype=np.uint8) & 1).reshape(len(q), -1), axis=1, bitorder="little"); return raw, s, b


def mlx_copy(source, out, bits=4, group=64, change=None):
    def convert(n, x, t):
        if x.ndim < 2 or x.shape[1] % group: return None
        x = np.ascontiguousarray(change(n, x), F) if change else x; raw, s, b = mlx_rule(x, bits, group); base = n[:-7]; sh = (x.shape[0], x.shape[1] // group)
        return {n: ("U32", (x.shape[0], x.shape[1] * bits // 32), raw.tobytes()), base + ".scales": ("BF16", sh, bf16(s)), base + ".biases": ("BF16", sh, bf16(b))}
    return folder_copy(source, out, convert, {"quantization": {"group_size": group, "bits": bits}})


def fp8_copy(source, out, change=None, block=128):
    from judge import cast, fp8_round
    def convert(n, x, t):
        if x.ndim < 2 or "embed" in n or "lm_head" in n or x.shape[0] % block or x.shape[1] % block: return None
        x = np.ascontiguousarray(change(n, x), F) if change else x; r, c = x.shape; y = x.reshape(r // block, block, c // block, block); k = cast("BF16", F(448) / np.abs(y).max((1, 3)))
        q = fp8_round(cast("BF16", (y * k[:, None, :, None]).reshape(r, c))); return {n: ("F8_E4M3", t.shape, q.tobytes()), n + "_scale_inv": ("BF16", k.shape, bf16(cast("BF16", F(1) / k)))}
    return folder_copy(source, out, convert, {"quantization_config": {"quant_method": "fp8"}})
