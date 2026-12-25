"""Downstream LLM reader, answer scoring, and GPU energy metering."""
import os
import re
import string
import threading
import time

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

PROMPT = "Answer the question using only the context.\n\nContext: {ctx}\n\nQuestion: {q}\n{instr}"
YESNO = "Reply with 'yes' or 'no' only."
SHORT = "Reply with a short answer (a few words) only."
AUX = {"can", "could", "may", "might", "is", "are", "was", "were", "do", "does", "did", "will", "would", "should",
       "has", "have", "had", "must"}


def is_yesno(q):
    """Choose the answer-format instruction from the question's surface form only."""
    return q.split()[0].lower() in AUX


class Reader:
    def __init__(self, name="Qwen/Qwen2.5-1.5B-Instruct", device="cuda", bits=16, cpu_embed=False):
        self.tok = AutoTokenizer.from_pretrained(name, padding_side="left")
        kw = {}
        if bits in (4, 8):  # bitsandbytes quantization, to fit 3B/7B readers on a 6 GB GPU
            from transformers import AutoConfig, BitsAndBytesConfig
            if bits == 4:
                # cpu_embed: keep the input embedding on the CPU and also quantize lm_head (7B on 6 GB)
                kw["quantization_config"] = BitsAndBytesConfig(
                    load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.float16,
                    **(dict(llm_int8_skip_modules=[], llm_int8_enable_fp32_cpu_offload=True) if cpu_embed else {}))
            else:
                kw["quantization_config"] = BitsAndBytesConfig(load_in_8bit=True)
            if cpu_embed:
                n_layers = AutoConfig.from_pretrained(name).num_hidden_layers
                device = {"model.embed_tokens": "cpu", "model.rotary_emb": 0, "model.norm": 0, "lm_head": 0,
                          **{f"model.layers.{i}": 0 for i in range(n_layers)}}
        self.m = AutoModelForCausalLM.from_pretrained(name, dtype=torch.float16, device_map=device, **kw).eval()
        device = "cuda" if isinstance(device, dict) else device
        self.device = device
        self.name = name

    def prompt(self, ctx, q):
        instr = YESNO if is_yesno(q) else SHORT
        msgs = [{"role": "user", "content": PROMPT.format(ctx=ctx, q=q, instr=instr)}]
        return self.tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)

    @torch.no_grad()
    def answer(self, ctxs, qs, bs=32, max_new_tokens=16):
        outs, n_tok = [], []
        for i in range(0, len(qs), bs):
            ps = [self.prompt(c, q) for c, q in zip(ctxs[i:i + bs], qs[i:i + bs])]
            enc = self.tok(ps, return_tensors="pt", padding=True).to(self.device)
            n_tok += enc["attention_mask"].sum(1).tolist()
            gen = self.m.generate(**enc, max_new_tokens=max_new_tokens, do_sample=False,
                                  pad_token_id=self.tok.pad_token_id)
            outs += self.tok.batch_decode(gen[:, enc["input_ids"].shape[1]:], skip_special_tokens=True)
        return outs, n_tok

    @torch.no_grad()
    def prefill_latency(self, ctx, q, reps=3):
        """Single-query prefill + 1 token latency in ms (batch size 1)."""
        enc = self.tok([self.prompt(ctx, q)], return_tensors="pt").to(self.device)
        self.m(**enc)
        torch.cuda.synchronize()
        t = time.perf_counter()
        for _ in range(reps):
            self.m(**enc)
        torch.cuda.synchronize()
        return (time.perf_counter() - t) / reps * 1000


# ---------------------------------------------------------------- scoring
NUM = {w: str(i) for i, w in enumerate("zero one two three four five six seven eight nine ten eleven twelve".split())}


def normalize(s):
    s = s.lower()
    s = "".join(ch if ch not in string.punctuation else " " for ch in s)
    toks = [NUM.get(t, t) for t in s.split() if t not in {"a", "an", "the"}]
    toks = [re.sub(r"(\d+)(st|nd|rd|th)$", r"\1", t) for t in toks]
    return toks


def contains(pred, gold):
    p, g = normalize(pred), normalize(gold)
    if not g:
        return False
    return any(p[i:i + len(g)] == g for i in range(len(p) - len(g) + 1))


def f1(pred, gold):
    p, g = normalize(pred), normalize(gold)
    common = sum(min(p.count(t), g.count(t)) for t in set(g))
    if not p or not g or common == 0:
        return 0.0
    pr, rc = common / len(p), common / len(g)
    return 2 * pr * rc / (pr + rc)


def score(pred, ex):
    if ex["answer_type"] == "yesno":
        m = re.search(r"\b(yes|no)\b", pred.lower())
        ok = bool(m) and m.group(1) == ex["answer"]
        return float(ok), float(ok)
    golds = ex.get("answers") or [ex["answer"]]
    return float(any(contains(pred, g) for g in golds)), max(f1(pred, g) for g in golds)


# ---------------------------------------------------------------- energy
def nvml_handle(nv):
    """NVML handle of the GPU that torch uses as cuda:0. NVML ignores CUDA_VISIBLE_DEVICES, so on a shared
    multi-GPU node index 0 can be another job's GPU; match by UUID instead."""
    try:
        uuid = str(torch.cuda.get_device_properties(0).uuid)
        for i in range(nv.nvmlDeviceGetCount()):
            h = nv.nvmlDeviceGetHandleByIndex(i)
            u = nv.nvmlDeviceGetUUID(h)
            u = u.decode() if isinstance(u, bytes) else u
            if u.replace("GPU-", "") == uuid.replace("GPU-", ""):
                return h
    except Exception:
        pass
    vis = os.environ.get("CUDA_VISIBLE_DEVICES", "0").split(",")[0]
    return nv.nvmlDeviceGetHandleByIndex(int(vis) if vis.isdigit() else 0)


def idle_power(seconds=10.0, interval=0.1):
    """Mean GPU board power (W) while nothing runs, for reporting energy above idle."""
    import pynvml
    pynvml.nvmlInit()
    h = nvml_handle(pynvml)
    torch.cuda.synchronize()
    xs, t0 = [], time.perf_counter()
    while time.perf_counter() - t0 < seconds:
        xs.append(pynvml.nvmlDeviceGetPowerUsage(h) / 1000.0)
        time.sleep(interval)
    return sum(xs) / len(xs)


class EnergyMeter:
    """GPU energy in joules via NVML (hardware counter if available, else power sampling)."""

    def __init__(self, interval=0.02):
        self.interval = interval
        try:
            import pynvml
            pynvml.nvmlInit()
            self.nv = pynvml
            self.h = nvml_handle(pynvml)
            try:
                pynvml.nvmlDeviceGetTotalEnergyConsumption(self.h)
                self.counter = True
            except pynvml.NVMLError:
                self.counter = False
        except Exception:
            self.nv = None

    def __enter__(self):
        self.joules = float("nan")
        if self.nv is None:
            return self
        torch.cuda.synchronize()
        self.ts = time.perf_counter()
        if self.counter:
            self.e0 = self.nv.nvmlDeviceGetTotalEnergyConsumption(self.h)
        else:
            self.samples, self.stop = [], False
            self.th = threading.Thread(target=self._sample, daemon=True)
            self.t0 = time.perf_counter()
            self.th.start()
        return self

    def _sample(self):
        while not self.stop:
            self.samples.append(self.nv.nvmlDeviceGetPowerUsage(self.h) / 1000.0)
            time.sleep(self.interval)

    def __exit__(self, *a):
        if self.nv is None:
            return
        torch.cuda.synchronize()
        self.seconds = time.perf_counter() - self.ts
        if self.counter:
            self.joules = (self.nv.nvmlDeviceGetTotalEnergyConsumption(self.h) - self.e0) / 1000.0
        else:
            self.stop = True
            self.th.join()
            dt = time.perf_counter() - self.t0
            self.joules = (sum(self.samples) / max(1, len(self.samples))) * dt
