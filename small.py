"""The small parts of a model file: settings, tokenizer, chat template. They are read completely, because a few bytes there can change every answer."""
import json

SETTINGS = {"block_count": ("num_hidden_layers",), "embedding_length": ("hidden_size",), "feed_forward_length": ("intermediate_size", "shared_intermediate_size"), "attention.head_count": ("num_attention_heads",),
            "attention.head_count_kv": ("num_key_value_heads",), "attention.layer_norm_rms_epsilon": ("rms_norm_eps", "norm_eps"), "rope.freq_base": ("rope_theta",), "context_length": ("max_position_embeddings",),
            "expert_count": ("num_local_experts", "num_experts"), "expert_used_count": ("num_experts_per_tok",), "embedding_scale": ("embedding_multiplier",), "residual_scale": ("residual_multiplier",),
            "attention.scale": ("attention_multiplier",), "logit_scale": ("logits_scaling",)}


def load(place, name):
    b = place.small(name)
    try: return json.loads(b) if b else None
    except ValueError: return None


def vocabulary(place):
    """number -> text of every token, and the list of merges, from tokenizer.json (or vocab.json and merges.txt)"""
    t = load(place, "tokenizer.json"); c = load(place, "tokenizer_config.json") or {}; words, merges = {}, None
    if t:
        v = t["model"].get("vocab", {}); words = {i: w for w, i in v.items()} if isinstance(v, dict) else {i: w[0] for i, w in enumerate(v)}
        merges = [m if isinstance(m, str) else " ".join(m) for m in t["model"].get("merges") or []] or None
        words.update({a["id"]: a["content"] for a in t.get("added_tokens", [])})
    elif load(place, "vocab.json"):
        words = {i: w for w, i in load(place, "vocab.json").items()}; m = place.small("merges.txt"); merges = [l for l in m.decode("utf-8", "replace").splitlines() if l and not l.startswith("#version")] if m else None
    words.update({int(i): a["content"] for i, a in c.get("added_tokens_decoder", {}).items()}); return words, merges


def template(place):
    b = place.small("chat_template.jinja")
    if b: return b.decode("utf-8", "replace")
    c = (load(place, "tokenizer_config.json") or {}).get("chat_template") or (load(place, "chat_template.json") or {}).get("chat_template")
    return next((t["template"] for t in c if t.get("name") == "default"), None) if isinstance(c, list) else c


def near(a, b):
    """the same number? A list with one value per layer agrees with a single number if every layer has it (0 = a layer without this part)"""
    if isinstance(a, list) and not isinstance(b, list): return bool(a) and all(near(x, b) or x == 0 for x in a) and any(near(x, b) for x in a)
    try: return abs(float(a) - float(b)) <= 1e-6 * max(abs(float(a)), abs(float(b)))
    except (TypeError, ValueError): return a == b


def flat(conf):
    r = conf.get("rope_parameters") or {}; return {**{k: v for k, v in r.items() if k == "rope_theta"}, **conf}


_show = [*range(33, 127), *range(161, 173), *range(174, 256)]; BYTE = {chr(b): b for b in _show} | {chr(256 + i): b for i, b in enumerate(sorted(set(range(256)) - set(_show)))}      # how GPT-2 style word lists write bytes


def written(w):
    """the bytes of a word that may be written in the GPT-2 way (a space as \u0120, a line break as \u010a)"""
    return bytes(BYTE[c] for c in w) if all(c in BYTE for c in w) else w.encode("utf-8", "replace")


def words_say(mine, theirs, name):
    miss = [i for i, w in enumerate(theirs) if i in mine and mine[i] != w and written(mine[i]) != w.encode("utf-8", "replace") and not (w.startswith("[PAD") or w.startswith("<|") and mine[i] == "")]; extra = [i for i, w in enumerate(theirs) if i not in mine and not w.startswith(("[PAD", "<pad", "<dummy", "[unused"))]
    gone = [i for i in mine if i >= len(theirs)]
    return f"same ({len(theirs):,} {name})" if not miss and not extra and not gone else f"DIFFERENT: {len(miss)} changed, {len(extra)} unknown, {len(gone)} missing" + (f" (first: number {(miss + extra + gone)[0]})")


def text_say(mine, theirs):
    if theirs is None: return "not in the copy" if mine is None else "missing in the copy (a program will use its own)"
    if mine is None: return f"cannot compare: only the copy has one ({len(theirs)} characters)"
    if mine == theirs: return f"same ({len(theirs):,} characters)"
    if mine.strip() == theirs.strip(): return "same, up to white space at the ends"
    at = next((i for i, (a, b) in enumerate(zip(mine, theirs)) if a != b), min(len(mine), len(theirs))); return f"DIFFERENT from character {at:,} on ({len(mine):,} against {len(theirs):,} characters)"


def compare(A, B, settings, conf, is_gguf):
    out = {}; conf = flat(conf); words, merges = vocabulary(A); mine = template(A)
    if is_gguf:
        arch = settings.get("general.architecture", ""); bad, good = [], 0
        for k, names in SETTINGS.items():
            v = settings.get(f"{arch}.{k}"); w = next((conf[n] for n in names if conf.get(n) is not None), None)
            if v is None or w is None: continue
            if near(v, w): good += 1
            else: bad.append(f"{k} {v} instead of {w}")
        out["settings"] = f"DIFFERENT: {'; '.join(bad)}" if bad else f"same ({good} compared)"
        ids = [(k, settings.get(f"tokenizer.ggml.{k}_token_id"), conf.get(f"{k}_token_id")) for k in ("bos", "eos", "pad")]; ids = [(k, a, b if isinstance(b, list) else [b]) for k, a, b in ids if a is not None and b is not None]
        gen = load(A, "generation_config.json") or {}
        for i, (k, a, b) in enumerate(ids): e = gen.get(f"{k}_token_id"); ids[i] = (k, a, b + (e if isinstance(e, list) else [e]))
        wrong = [f"{k} {a} instead of {b[0]}" for k, a, b in ids if a not in b]; out["special tokens"] = f"DIFFERENT: {'; '.join(wrong)}" if wrong else f"same ({len(ids)} compared)"
        t = settings.get("tokenizer.ggml.tokens"); m = settings.get("tokenizer.ggml.merges"); out["words"] = words_say(words, t, "words") if t and words else "cannot compare"
        out["merges"] = "same (%s)" % f"{len(m):,}" if m and merges == m else "DIFFERENT" if m and merges else "cannot compare"
        out["chat template"] = text_say(mine, settings.get("tokenizer.chat_template")); more = [k for k in settings if k.startswith("tokenizer.chat_template.")]
        done = {f"{arch}.{k}" for k, names in SETTINGS.items() if any(conf.get(n) is not None for n in names)} | {f"tokenizer.ggml.{k}_token_id" for k, _, _ in ids} | {"tokenizer.ggml.tokens", "tokenizer.ggml.merges", "tokenizer.chat_template"}
        rest = [k.replace("tokenizer.ggml.", "").replace(arch + ".", "") for k in settings if k not in done and not k.startswith(("general.", "split.", "quantize.", "tokenizer.chat_template."))]
        if rest: out["not compared"] = f"{len(rest)} settings ({', '.join(rest[:12])}{', ...' if len(rest) > 12 else ''})"
        if more: out["more templates"] = f"{len(more)} in the copy: " + ", ".join(k.rpartition('.')[2] for k in more[:4])
        return out
    theirs = flat({**settings, **settings.get("text_config", {})}); skip = {"quantization", "quantization_config", "torch_dtype", "dtype", "transformers_version", "_name_or_path", "use_cache", "text_config"}
    bad = [f"{k} {theirs[k]} instead of {conf[k]}" for k in conf if k in theirs and k not in skip and not isinstance(conf[k], dict) and not near(conf[k], theirs[k])]; new = [k for k in theirs if k not in conf and k not in skip]
    out["settings"] = f"DIFFERENT: {'; '.join(bad)[:200]}" if bad else "same" + (f" (new keys: {', '.join(new[:5])})" if new else ""); w, m = vocabulary(B)
    out["words"] = "cannot compare" if not w or not words else words_say(words, [w.get(i, "[PAD") for i in range(max(w) + 1)], "words"); out["merges"] = "same" if m and m == merges else "DIFFERENT" if m and merges else "cannot compare"; out["chat template"] = text_say(mine, template(B)); return out
