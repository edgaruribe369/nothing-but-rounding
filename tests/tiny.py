"""A tiny model of the Llama type whose numbers come from a hash, so that they are the same on every machine. Nothing in it is trained."""
import hashlib, json, os, struct, sys
import numpy as np

TOP = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path[:0] = [TOP, TOP + "/exam"]
from formats import F, bf16_to_f32, f32_to_bf16

CONF = dict(model_type="llama", num_hidden_layers=1, hidden_size=256, intermediate_size=512, num_attention_heads=4, num_key_value_heads=2, vocab_size=320, rms_norm_eps=1e-5, rope_theta=10000.0, max_position_embeddings=2048, eos_token_id=2, bos_token_id=1, tie_word_embeddings=True)
L = "model.layers.0."
SHAPES = {"model.embed_tokens.weight": (320, 256), L + "input_layernorm.weight": (256,), L + "post_attention_layernorm.weight": (256,), "model.norm.weight": (256,), L + "self_attn.q_proj.weight": (256, 256), L + "self_attn.k_proj.weight": (128, 256),
          L + "self_attn.v_proj.weight": (128, 256), L + "self_attn.o_proj.weight": (256, 256), L + "mlp.gate_proj.weight": (512, 256), L + "mlp.up_proj.weight": (512, 256), L + "mlp.down_proj.weight": (256, 512)}
GGUF_NAME = {"model.embed_tokens.weight": "token_embd.weight", "model.norm.weight": "output_norm.weight", L + "input_layernorm.weight": "blk.0.attn_norm.weight", L + "post_attention_layernorm.weight": "blk.0.ffn_norm.weight", L + "self_attn.q_proj.weight": "blk.0.attn_q.weight",
             L + "self_attn.k_proj.weight": "blk.0.attn_k.weight", L + "self_attn.v_proj.weight": "blk.0.attn_v.weight", L + "self_attn.o_proj.weight": "blk.0.attn_output.weight", L + "mlp.gate_proj.weight": "blk.0.ffn_gate.weight", L + "mlp.up_proj.weight": "blk.0.ffn_up.weight",
             L + "mlp.down_proj.weight": "blk.0.ffn_down.weight"}


def numbers(name, shape):
    """bell-shaped numbers in bf16 from a hash of the name; one weight in 64 is ten times larger, one in 64 ten thousand times smaller"""
    n = int(np.prod(shape)); u = np.frombuffer(hashlib.shake_256(name.encode()).digest(8 * n), "<u2").reshape(n, 4).astype(np.float64) / 65536
    x = (u[:, 0] + u[:, 1] + u[:, 2] - 1.5) * .1; k = (u[:, 3] * 64).astype(int); x = np.where(k == 0, x * 10, np.where(k == 1, x * 1e-4, x)) + (1 if len(shape) == 1 else 0)
    return bf16_to_f32(f32_to_bf16(x.astype(F))).reshape(shape).astype(F)


def model(): return {n: numbers(n, s) for n, s in SHAPES.items()}


def importance(name, cols): u = np.frombuffer(hashlib.shake_256(("importance " + name).encode()).digest(2 * cols), "<u2").astype(np.float64) / 65536; return np.exp(4 * (u - .5)).astype(F)


def words(): return {f"w{i}": i for i in range(320)}


def save_original(folder, tensors=None, template="{{ messages }}", conf=None):
    os.makedirs(folder, exist_ok=True); from make import write_safetensors
    write_safetensors(f"{folder}/model.safetensors", {n: ("BF16", x.shape, f32_to_bf16(x).astype("<u2").tobytes()) for n, x in (tensors or model()).items()}); json.dump(conf or CONF, open(f"{folder}/config.json", "w"))
    json.dump({"model": {"vocab": words(), "merges": ["w 1", "w 2"]}, "added_tokens": []}, open(f"{folder}/tokenizer.json", "w")); json.dump({"chat_template": template}, open(f"{folder}/tokenizer_config.json", "w")); return folder


def keys(**more):
    k = {"general.architecture": "llama", "llama.block_count": 1, "llama.embedding_length": 256, "llama.feed_forward_length": 512, "llama.attention.head_count": 4, "llama.attention.head_count_kv": 2, "llama.context_length": 2048, "llama.rope.freq_base": 10000.0,
         "llama.attention.layer_norm_rms_epsilon": 1e-5, "tokenizer.ggml.eos_token_id": 2, "tokenizer.ggml.tokens": list(words()), "tokenizer.ggml.merges": ["w 1", "w 2"], "tokenizer.chat_template": "{{ messages }}"}
    return {**k, **more}
