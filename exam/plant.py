"""Harmless planted changes with a size that can be chosen, and what the check finds."""
import json, os
import numpy as np
from files import Place, safetensors
from formats import F, GGUF, RANGE, unpack, value, plain
from genuine import to_f32
from reference import quantize
import judge


class Adapter:
    """a small public training (LoRA) as change per matrix"""
    def __init__(self, folder):
        c = json.load(open(f"{folder}/adapter_config.json")); self.t = safetensors(Place(f"{folder}/adapter_model.safetensors")); self.scale = c["lora_alpha"] / (c["r"] ** .5 if c.get("use_rslora") else c["r"])
        assert not any(c.get(b) for b in ("use_dora", "alpha_pattern", "rank_pattern", "modules_to_save", "fan_in_fan_out"))
        self.names = {k.replace("base_model.model.", "").replace(".lora_A.default.weight", ".weight").replace(".lora_A.weight", ".weight"): k for k in self.t if "lora_A" in k}

    def get(self, t): return to_f32(t.file.read(t.at, t.size), t.kind).reshape(t.shape)
    def change(self, name): k = self.names[name]; return (self.get(self.t[k.replace("lora_A", "lora_B")]) @ self.get(self.t[k]) * F(self.scale)).astype(F)


def expected(kind, raw, x, d):
    """how many steps of the integers the change d should cause: sum of |d|/step, without the weights at the ends of the range"""
    q, s, off = unpack(kind, raw); lo, hi, _ = RANGE[kind]; s = np.abs(s.astype(np.float64))[..., None]; inner = (q > lo) & (q < hi) & (s > 0)
    return float((np.abs(d.reshape(q.shape)) / np.where(s > 0, s, 1) * inner).sum()), int(inner.sum())
