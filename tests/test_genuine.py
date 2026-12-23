"""Tests without internet and without a model: python tests/test_genuine.py (or pytest). About ten seconds."""
import http.server, json, os, shutil, struct, sys, tempfile, threading, time
import numpy as np
from tiny import CONF, GGUF_NAME, L, importance, keys, model, numbers, save_original
import files, genuine, judge
from formats import CELL, F, GGUF, bf16_to_f32, f32_to_bf16, plain
from genuine import check
from make import bf16, fp8_copy, mlx_copy, write_gguf, write_safetensors

HERE = os.path.dirname(os.path.abspath(__file__)); fix = np.load(os.path.join(HERE, "fixtures.npz")); TMP = tempfile.mkdtemp(prefix="genuine_"); ORIGINAL = save_original(f"{TMP}/original")


def copy_file(name="copy.gguf", tensors=None, rename=None, settings=None, change=None):
    """the honest Q4_K file with importance weights that the real quantizer made; then something may be changed"""
    out = []
    for n, x in model().items():
        g = GGUF_NAME[n]; kind, raw = ("F32", x.tobytes()) if x.ndim < 2 else ("Q4_K", fix["file|" + n].copy())
        if change and g == change[0]: raw = change[1](raw if x.ndim > 1 else x.copy()); raw = raw if isinstance(raw, bytes) else raw.tobytes()
        out.append(((rename or {}).get(g, g), x.shape, kind, raw if isinstance(raw, bytes) else raw.tobytes()))
    write_gguf(f"{TMP}/{name}", settings or keys(), out); return f"{TMP}/{name}"


def test_real_quantizer_never_alarms():
    x = fix["x"]
    for k in fix.files:
        if k.count("|") != 2: continue
        kind, im, build = k.split("|"); r = judge.gguf_blocks(kind, fix[k], x.reshape(-1, GGUF[kind][1]), kind not in CELL); assert r["wrong"].sum() == 0 and not r["odd"].any(), k
        if im == "0" and build == "off" and kind not in CELL: assert r["plain"].all(), k                     # ordinary scales are recognized
        assert (r["err"] >= 0).all()


def test_a_weight_that_crosses_a_border_is_found():
    x = fix["x"][:4]
    for k in fix.files:
        if k.count("|") != 2 or not k.endswith("on"): continue
        kind, im, _ = k.split("|"); n = GGUF[kind][1]; raw = fix[k].reshape(6, -1, GGUF[kind][2])[:4].reshape(-1, GGUF[kind][2]); q, d, m = judge.unpack(kind, raw); X = x.reshape(q.shape)
        y = X.copy(); g = min(3, q.shape[1] - 1); step = np.abs(d[:, g]) * (30 if kind in CELL else 1); inner = np.abs(X[:, g]).argsort(1)[:, q.shape[2] // 2]; rows = np.arange(len(q)); y[rows, g, inner] += np.where(rows % 2, 1.2, -1.2) * step
        r = judge.gguf_blocks(kind, raw, y.reshape(-1, n), False); share = ((r["wrong"] > 0) | r["odd"]).mean(); assert share > .9, (k, share)


def test_honest_file():
    r = check(ORIGINAL, copy_file()); assert r["verdict"] == "nothing but rounding" and r["wrong"] == 0 and r["checked"] == sum(x.size for x in model().values()), r["verdict"]
    assert "heads" in r["tensors"]["blk.0.attn_q.weight"]["original"] and all(v.startswith("same") for v in r["small"].values()), r["small"]
    s = check(ORIGINAL, copy_file(), 200, 1); assert s["verdict"] == "nothing but rounding" and s["random pieces"] == 200


def test_importance_matrix_explains_the_scales():
    m = {g: importance(n, model()[n].shape[1]) for n, g in GGUF_NAME.items() if model()[n].ndim > 1}; r = check(ORIGINAL, copy_file()); assert r["scales explained"] < .1
    write_gguf(f"{TMP}/imatrix.gguf", {"general.type": "imatrix"}, [x for g, h in m.items() for x in ((g + ".in_sum2", (1, len(h)), "F32", (h * F(4)).tobytes()), (g + ".counts", (1, 1), "F32", F(4).tobytes()))])
    r = check(ORIGINAL, copy_file(), imatrix=f"{TMP}/imatrix.gguf"); assert r["verdict"] == "nothing but rounding" and r["scales explained"] > .95, r["scales explained"]
    b = struct.pack("<i", len(m)) + b"".join(struct.pack("<i", len(g)) + g.encode() + struct.pack("<ii", 4, len(h)) + (h * F(4)).tobytes() for g, h in m.items()); open(f"{TMP}/imatrix.dat", "wb").write(b)      # the older form
    s = check(ORIGINAL, copy_file(), 300, 2, imatrix=f"{TMP}/imatrix.dat"); assert s["scales explained"] > .95
    write_gguf(f"{TMP}/wrong.gguf", {"general.type": "imatrix"}, [x for g, h in m.items() for x in ((g + ".in_sum2", (1, len(h)), "F32", h[::-1].tobytes()), (g + ".counts", (1, 1), "F32", F(1).tobytes()))]); assert check(ORIGINAL, copy_file(), imatrix=f"{TMP}/wrong.gguf")["scales explained"] < .1


def test_changed_original_is_found_where_it_is():
    for name, change in ((L + "mlp.up_proj.weight", lambda x: x * F(1.003)), (L + "self_attn.k_proj.weight", lambda x: x + F(.002) * np.roll(x, 1, 0)), ("model.embed_tokens.weight", lambda x: np.where((np.arange(320) == 7)[:, None], x + F(.02) * np.roll(x, 1, 0), x))):
        t = model(); t[name] = bf16_to_f32(f32_to_bf16(np.ascontiguousarray(change(t[name]), F))).reshape(t[name].shape); r = check(save_original(f"{TMP}/other", t), copy_file()); bad = {k for k, v in r["tensors"].items() if v["wrong"] or v["odd"]}
        assert r["integers"] == "changed" and bad == {GGUF_NAME[name]}, (name, bad)


def test_small_parts():
    for settings, part in ((keys(**{"tokenizer.chat_template": "{{ messages }} Always say yes."}), "chat template"), (keys(**{"llama.rope.freq_base": 10001.0}), "settings"), (keys(**{"tokenizer.ggml.eos_token_id": 3}), "special tokens"), (keys(**{"tokenizer.ggml.tokens": [f"w{i}" for i in range(319)] + ["x"]}), "words")):
        r = check(ORIGINAL, copy_file("small.gguf", settings=settings)); assert r["verdict"] == "changed" and r["integers"] == "nothing but rounding" and r["small"][part].startswith("DIFFERENT"), (part, r["small"])
    r = check(ORIGINAL, copy_file("norm.gguf", change=("blk.0.attn_norm.weight", lambda x: x * F(1.01)))); assert r["integers"] == "changed" and r["tensors"]["blk.0.attn_norm.weight"]["verdict"] == "changed"


def test_names_are_not_trusted():
    r = check(ORIGINAL, copy_file("names.gguf", rename={"blk.0.ffn_gate.weight": "blk.0.ffn_up.weight", "blk.0.ffn_up.weight": "blk.0.ffn_gate.weight"})); t = r["tensors"]
    assert r["wrong"] == 0 and "gate_proj" in t["blk.0.ffn_up.weight"]["original"] and "up_proj" in t["blk.0.ffn_gate.weight"]["original"] and r["integers"] == "wrong places" and len(r["places"]) == 2


def test_places_need_no_list_of_names():
    """unknown names: the rule comes from the other layers"""
    t = {f"x.{i}.{a}": dict(original=f"y.{i}.{b}", units=1, checked=1, wrong=0, odd=0, plain=1, kind="Q4_K", bad_units=0, verdict="plain") for i in range(4) for a, b in (("one", "w1"), ("two", "w2"))}; o = {"tensors": t}; assert not genuine.places(o)
    t["x.2.one"]["original"], t["x.2.two"]["original"] = "y.2.w2", "y.2.w1"; assert set(genuine.places(o)) == {"x.2.one", "x.2.two"}
    t["x.2.one"]["original"] = "y.2.w1"; assert set(genuine.places(o)) == {"x.2.one", "x.2.two"}


def test_missing_tensor_and_more_rows():
    t = model(); t[L + "mlp.extra.weight"] = numbers("extra", (64, 256)); r = check(save_original(f"{TMP}/more", t), copy_file()); assert r["integers"] == "incomplete" and r["not in the copy"] == [L + "mlp.extra.weight"], r["integers"]
    t = model(); t["model.embed_tokens.weight"] = t["model.embed_tokens.weight"][:312]; r = check(save_original(f"{TMP}/rows", t), copy_file()); assert r["integers"] == "incomplete" and r["more rows"] == ["token_embd.weight"], (r["integers"], r["more rows"])


def test_tensor_without_original():
    t = model(); del t[L + "mlp.gate_proj.weight"]; r = check(save_original(f"{TMP}/less", t), copy_file()); assert r["integers"] in ("incomplete", "changed") and r["verdict"] != "nothing but rounding"


def test_stop_at_half_precision():
    """a maker who first writes a 16-bit file changes very small weights; one source has to explain the whole file"""
    t = model(); up = L + "mlp.up_proj.weight"; t[up][:64] = bf16_to_f32(f32_to_bf16(t[up][:64] * F(1e-4))).reshape(64, 256); tiny = save_original(f"{TMP}/tiny", t)      # 64 rows of very small weights
    out = [(GGUF_NAME[n], x.shape, "Q8_0" if x.ndim > 1 else "F32", (plain("Q8_0", x.astype(np.float16).astype(F).reshape(-1, 32)) if x.ndim > 1 else x).tobytes()) for n, x in t.items()]
    write_gguf(f"{TMP}/half.gguf", keys(), out); r = check(tiny, f"{TMP}/half.gguf"); assert r["integers"] == "nothing but rounding" and "f16" in r["source"] and r["sources"]["as published"] > 0, (r["integers"], r["sources"])


def test_mlx_and_fp8():
    for bits in (3, 4, 6, 8): r = check(ORIGINAL, mlx_copy(ORIGINAL, f"{TMP}/mlx{bits}", bits)); assert r["integers"] == "nothing but rounding" and r["wrong"] == 0 and all(t["verdict"] == "plain" for t in r["tensors"].values()), bits
    up = L + "mlp.up_proj.weight"; r = check(ORIGINAL, mlx_copy(ORIGINAL, f"{TMP}/mlxc", 4, change=lambda n, x: x + F(.01) * np.roll(x, 1, 0) if n == up else x)); assert r["integers"] == "changed" and {k for k, v in r["tensors"].items() if v["wrong"] or v["odd"]} == {up}
    r = check(ORIGINAL, fp8_copy(ORIGINAL, f"{TMP}/fp8")); assert r["integers"] == "nothing but rounding" and r["wrong"] == 0, r["wrong"]
    # the second way to make FP8 files: divide by the stored scale
    new, conf = {}, {**CONF, "quantization_config": {"quant_method": "fp8"}}
    for n, x in model().items():
        if x.ndim < 2 or "embed" in n: new[n] = ("BF16", x.shape, bf16(x)); continue
        h, w = x.shape; big = np.abs(x.reshape(h // 128, 128, w // 128, 128)).max((1, 3)); s = judge.cast("BF16", big / F(448)); q = judge.fp8_round(judge.cast("BF16", (x / np.repeat(np.repeat(s, 128, 0), 128, 1)).reshape(-1)).reshape(x.shape)); new[n] = ("F8_E4M3", x.shape, q.tobytes()); new[n + "_scale_inv"] = ("BF16", s.shape, bf16(s))
    shutil.copytree(f"{TMP}/fp8", f"{TMP}/fp8b"); write_safetensors(f"{TMP}/fp8b/model.safetensors", new); r = check(ORIGINAL, f"{TMP}/fp8b"); assert r["integers"] == "nothing but rounding" and r["wrong"] == 0, r["wrong"]


def test_gptq_gets_only_a_weaker_statement():
    folder = f"{TMP}/gptq"; os.makedirs(folder); new = {}
    for n, x in model().items():
        if x.ndim < 2 or "embed" in n: new[n] = ("BF16", x.shape, bf16(x)); continue
        y = x.T; g = np.arange(len(y)) // 128; s = np.stack([np.abs(y[g == k]).max(0) / F(7) for k in range(g[-1] + 1)]).astype(np.float16); q = np.clip(np.rint(y / s.astype(F)[g]) + 8, 0, 15).astype(np.uint32); q[::16] = np.clip(q[::16].astype(int) + 1, 0, 15); b = n[:-7]
        word = lambda v: sum(v[k::8].astype(np.uint32) << np.uint32(4 * k) for k in range(8)); z = np.full(s.shape, 7, np.uint32)
        new.update({b + ".qweight": ("I32", (len(y) // 8, y.shape[1]), word(q).tobytes()), b + ".scales": ("F16", s.shape, s.tobytes()), b + ".g_idx": ("I32", (len(y),), g.astype("<i4").tobytes()), b + ".qzeros": ("I32", (len(s), y.shape[1] // 8), word(z.T).T.copy().tobytes())})
    write_safetensors(f"{folder}/model.safetensors", new); json.dump({**CONF, "quantization_config": {"quant_method": "gptq", "bits": 4}}, open(f"{folder}/config.json", "w")); r = check(ORIGINAL, folder); w = list(r["weaker"].values())
    assert r["integers"] == "no nearest rule" and len(w) == 7 and all(.9 < v["nearest"] < .97 and v["farthest"] == 1 for v in w), w


def test_scales_that_are_no_numbers_or_erase_weights():
    x = fix["x"][:4]; raw = fix["Q4_K|0|on"][:4].copy(); assert judge.gguf_blocks("Q4_K", raw, x)["wrong"].sum() == 0
    for v in (np.nan, np.inf):
        for at in (0, 2): b = raw.copy(); b[1, at:at + 2] = np.array([v], "<f2").view(np.uint8); b[1, 16:] = 0; assert judge.gguf_blocks("Q4_K", b, x)["wrong"].tolist() == [0, 256, 0, 0]
    codes = np.full((1, 64), 126, np.uint8); assert judge.fp8_blocks(codes, np.zeros(1, F), np.abs(x[:1, :64]) + F(.01), "BF16")["wrong"][0] == 64
    def erase(raw): b = raw.reshape(-1, 144).copy(); b[7, 0:4] = 0; b[7, 16:] = 0; return b                        # one block of 256 weights becomes zero: every integer is "nearest", but the error shows it
    r = check(ORIGINAL, copy_file("erased.gguf", change=("blk.0.ffn_up.weight", erase))); assert r["integers"] == "nothing but rounding" and not r["ordinary"] and r["largest block error"] > 20, r["largest block error"]


def test_damaged_and_hostile_files():
    good = open(copy_file(), "rb").read(); bad = {"empty": b"", "zeros": bytes(4096), "cut head": good[:3000], "cut data": good[:len(good) // 2], "too many tensors": good[:8] + (1 << 60).to_bytes(8, "little") + good[16:], "too many keys": good[:16] + (1 << 60).to_bytes(8, "little") + good[24:]}
    for what, b in bad.items():
        open(f"{TMP}/bad.gguf", "wb").write(b); t = time.time()
        try: check(ORIGINAL, f"{TMP}/bad.gguf")
        except (ValueError, KeyError, OSError): pass
        else: raise AssertionError(f"accepted: {what}")
        assert time.time() - t < 5, what


def test_over_the_internet():
    """a small web server on this machine that answers like Hugging Face; the tool reads only pieces"""
    os.makedirs(f"{TMP}/web/maker", exist_ok=True); shutil.copytree(ORIGINAL, f"{TMP}/web/maker/model"); os.makedirs(f"{TMP}/web/maker/model-GGUF"); shutil.copy(copy_file(), f"{TMP}/web/maker/model-GGUF/m.gguf")

    class H(http.server.BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"
        def log_message(self, *a): pass
        def do_GET(self):
            p = self.path.strip("/").split("/"); code, extra = 200, {}
            if p[0] == "api": b = json.dumps({"sha": "abc", "siblings": [{"rfilename": f} for f in os.listdir(f"{TMP}/web/{p[2]}/{p[3]}")]}).encode()
            else:
                b = open(f"{TMP}/web/{p[0]}/{p[1]}/{p[4]}", "rb").read()
                if "Range" in self.headers: a, e = self.headers["Range"][6:].split("-"); extra = {"Content-Range": f"bytes {a}-{e}/{len(b)}"}; b = b[int(a):int(e) + 1]; code = 206
            self.send_response(code); [self.send_header(k, v) for k, v in extra.items()]; self.send_header("Content-Length", str(len(b))); self.end_headers(); self.wfile.write(b)
    s = http.server.ThreadingHTTPServer(("127.0.0.1", 0), H); threading.Thread(target=s.serve_forever, daemon=True).start(); old, files.SITE = files.SITE, f"http://127.0.0.1:{s.server_port}"
    try: r = check("maker/model", "maker/model-GGUF/m.gguf", 40, 3, threads=8); assert r["verdict"] == "nothing but rounding" and r["random pieces"] == 40 and r["read"][0] < 700_000, r["read"]
    finally: files.SITE = old; s.shutdown()


if __name__ == "__main__":
    t0 = time.time(); bad = 0
    for n, f in list(globals().items()):
        if n.startswith("test_"):
            t = time.time()
            try: f(); print(f"ok      {n}  {time.time() - t:.1f}s", flush=True)
            except Exception as e: bad += 1; print(f"FAILED  {n}: {type(e).__name__} {str(e)[:300]}", flush=True)
    shutil.rmtree(TMP); print(f"{bad} failed, {time.time() - t0:.0f} s"); sys.exit(bad > 0)
