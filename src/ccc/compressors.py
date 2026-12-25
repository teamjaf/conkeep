"""Context compressors. Each returns a boolean keep-mask over context words."""
import math
import random
import re

import torch
from rank_bm25 import BM25Okapi

from .model import ConKeep, load_tokenizer, word_probs
from .tagger import tag_words

_tok_re = re.compile(r"\w+")


def budget(n, ratio):
    return max(1, int(round(ratio * n)))


def topk_mask(scores, k):
    order = sorted(range(len(scores)), key=lambda i: -scores[i])
    keep = [False] * len(scores)
    for i in order[:k]:
        keep[i] = True
    return keep


def span_protected_mask(scores, spans, k):
    """Greedy budgeted selection where each constraint span is an atomic unit.

    A span is scored by its best word, so a confident cue (e.g. "not") pulls in
    the whole span ("not allowed"); units that do not fit are skipped.
    """
    n = len(scores)
    in_span = [False] * n
    units = []
    for s, e, _ in spans:
        units.append((max(scores[s:e]), list(range(s, e))))
        for i in range(s, e):
            in_span[i] = True
    units += [(scores[i], [i]) for i in range(n) if not in_span[i]]
    units.sort(key=lambda u: -u[0])
    keep, used = [False] * n, 0
    for _, idx in units:
        if used >= k:
            break
        if used + len(idx) <= k:
            for i in idx:
                keep[i] = True
            used += len(idx)
    return keep


def _sentences(words):
    out, cur = [], []
    for i, w in enumerate(words):
        cur.append(i)
        if re.search(r"[.!?]$", w):
            out.append(cur)
            cur = []
    if cur:
        out.append(cur)
    return out


class Truncate:
    name = "truncate"

    def __call__(self, q, words, ratio):
        k = budget(len(words), ratio)
        return [i < k for i in range(len(words))]


class RandomDrop:
    name = "random"

    def __init__(self, seed=0):
        self.rng = random.Random(seed)

    def __call__(self, q, words, ratio):
        k = budget(len(words), ratio)
        return topk_mask([self.rng.random() for _ in words], k)


class BM25Sentences:
    name = "bm25"

    def __call__(self, q, words, ratio):
        k = budget(len(words), ratio)
        sents = _sentences(words)
        docs = [[t.lower() for t in _tok_re.findall(" ".join(words[i] for i in s))] or ["_"] for s in sents]
        scores = BM25Okapi(docs).get_scores([t.lower() for t in _tok_re.findall(q)])
        keep, used = [False] * len(words), 0
        for j in sorted(range(len(sents)), key=lambda j: -scores[j]):
            if used + len(sents[j]) <= k:
                for i in sents[j]:
                    keep[i] = True
                used += len(sents[j])
        if used == 0:  # budget smaller than every sentence: take the best sentence's prefix
            best = sents[max(range(len(sents)), key=lambda j: scores[j])]
            for i in best[:k]:
                keep[i] = True
        return keep


class BM25Tags:
    """Rule-only constraint baseline: tagged constraint spans first (ordered by the BM25 score of their
    sentence), then the remaining words of the best BM25 sentences; spans are kept whole."""
    name = "bm25_tags"

    def __call__(self, q, words, ratio):
        k = budget(len(words), ratio)
        sents = _sentences(words)
        docs = [[t.lower() for t in _tok_re.findall(" ".join(words[i] for i in s))] or ["_"] for s in sents]
        sc = BM25Okapi(docs).get_scores([t.lower() for t in _tok_re.findall(q)])
        rank = {j: r for r, j in enumerate(sorted(range(len(sents)), key=lambda j: -sc[j]))}
        tags, spans = tag_words(words)
        n, scores = len(words), [0.0] * len(words)
        for j, s in enumerate(sents):
            for i in s:
                # higher is better: sentence rank dominates, earlier words break ties
                scores[i] = (len(sents) - rank[j]) + (1 - i / (n + 1)) * 0.5
        bonus = len(sents) + 1
        for i in range(n):
            if tags[i] > 0:
                scores[i] += bonus
        return span_protected_mask(scores, spans, k)


class _OffsetsMixin:
    @staticmethod
    def word_of_char(words):
        text, owner = "", []
        for wi, w in enumerate(words):
            if wi:
                text += " "
                owner.append(-1)
            text += w
            owner += [wi] * len(w)
        return text, owner


class SelectiveContext(_OffsetsMixin):
    """Self-information filtering (Li et al., 2023), word-level, GPT-2 scorer, query-agnostic."""
    name = "selective_context"

    def __init__(self, device, lm="gpt2"):
        from transformers import AutoModelForCausalLM, AutoTokenizer
        self.tok = AutoTokenizer.from_pretrained(lm)
        self.lm = AutoModelForCausalLM.from_pretrained(lm).to(device).eval()
        self.device = device

    @torch.no_grad()
    def scores(self, words):
        if len(words) > 400:  # GPT-2 sees at most 1024 tokens: score long contexts in 400-word windows
            return [s for i in range(0, len(words), 400) for s in self.scores(words[i:i + 400])]
        text, owner = self.word_of_char(words)
        enc = self.tok(self.tok.bos_token + text, return_offsets_mapping=True, return_tensors="pt",
                       truncation=True, max_length=1024)
        ids = enc["input_ids"].to(self.device)
        logp = torch.log_softmax(self.lm(ids).logits.float(), -1)[0]
        info = (-logp[:-1].gather(-1, ids[0, 1:, None]).squeeze(-1)).cpu().tolist()
        off = enc["offset_mapping"][0].tolist()
        sc = [0.0] * len(words)
        bos_len = len(self.tok.bos_token)
        for t in range(1, ids.shape[1]):
            s, e = off[t]
            s, e = s - bos_len, e - bos_len
            for c in range(max(s, 0), max(e, 0)):
                if c < len(owner) and owner[c] >= 0:
                    sc[owner[c]] += info[t - 1]
                    break
        return sc

    def __call__(self, q, words, ratio):
        return topk_mask(self.scores(words), budget(len(words), ratio))


class LongLLMLingua(_OffsetsMixin):
    """Word-level re-implementation of LongLLMLingua's question-aware fine-grained criterion
    (Jiang et al., 2024): contrastive perplexity, i.e. how much more likely each context token becomes
    when the small LM is conditioned on the question,  s_i = log p(x_i | q, x_<i) - log p(x_i | x_<i).
    Word score = sum over its subtokens. The coarse document-level step is skipped (one passage per query)."""
    name = "longllmlingua"

    def __init__(self, device, lm="Qwen/Qwen2.5-0.5B", max_len=4096):
        from transformers import AutoModelForCausalLM, AutoTokenizer
        self.tok = AutoTokenizer.from_pretrained(lm)
        dtype = torch.float16 if str(device).startswith("cuda") else torch.float32
        self.lm = AutoModelForCausalLM.from_pretrained(lm, dtype=dtype).to(device).eval()
        self.device, self.max_len = device, max_len

    @torch.no_grad()
    def _token_logp(self, prefix, text):
        """log-prob of every token of `text` given `prefix`, with character offsets into `text`."""
        p_ids = self.tok(prefix, add_special_tokens=False)["input_ids"]
        enc = self.tok(text, add_special_tokens=False, return_offsets_mapping=True)
        t_ids = enc["input_ids"][: self.max_len - len(p_ids)]
        ids = torch.tensor([p_ids + t_ids], device=self.device)
        logp = torch.log_softmax(self.lm(ids).logits.float()[0], -1)
        lp = logp[len(p_ids) - 1:-1].gather(-1, ids[0, len(p_ids):, None]).squeeze(-1).cpu().tolist()
        return lp, enc["offset_mapping"][: len(t_ids)]

    def scores(self, q, words):
        text, owner = self.word_of_char(words)
        cond, off = self._token_logp(f"Question: {q}\n\n", text)
        base, _ = self._token_logp("\n\n", text)
        sc = [0.0] * len(words)
        for (s, e), a, b in zip(off, cond, base):
            for c in range(s, e):
                if c < len(owner) and owner[c] >= 0:
                    sc[owner[c]] += a - b
                    break
        return sc

    def __call__(self, q, words, ratio):
        return topk_mask(self.scores(q, words), budget(len(words), ratio))


class LLMLingua2(_OffsetsMixin):
    """Public LLMLingua-2 token classifier (query-agnostic), mean subtoken keep-prob per word."""
    name = "llmlingua2"
    CKPT = "microsoft/llmlingua-2-bert-base-multilingual-cased-meetingbank"

    def __init__(self, device):
        from transformers import AutoModelForTokenClassification, AutoTokenizer
        self.tok = AutoTokenizer.from_pretrained(self.CKPT)
        self.m = AutoModelForTokenClassification.from_pretrained(self.CKPT).to(device).eval()
        self.device = device

    @torch.no_grad()
    def scores(self, words):
        sc = [0.0] * len(words)
        for s in range(0, len(words), 300):
            chunk = words[s:s + 300]
            enc = self.tok(chunk, is_split_into_words=True, truncation=True, max_length=512, return_tensors="pt")
            p = torch.softmax(self.m(**{k: v.to(self.device) for k, v in enc.items()}).logits.float(), -1)[0, :, 1]
            acc, cnt = {}, {}
            for t, w in enumerate(enc.word_ids()):
                if w is not None:
                    acc[w] = acc.get(w, 0.0) + p[t].item()
                    cnt[w] = cnt.get(w, 0) + 1
            for w in acc:
                sc[s + w] = acc[w] / cnt[w]
        return sc

    def __call__(self, q, words, ratio):
        return topk_mask(self.scores(words), budget(len(words), ratio))


class ConKeepCompressor:
    def __init__(self, ckpt, device, span_protect=True, name=None):
        self.m = ConKeep.load(ckpt, device)
        self.tok = load_tokenizer(self.m.backbone)
        self.device = device
        self.span_protect = span_protect
        self.name = name or ckpt

    def __call__(self, q, words, ratio):
        p = word_probs(self.m, self.tok, q, words, self.device)
        k = budget(len(words), ratio)
        if self.span_protect:
            _, spans = tag_words(words)
            return span_protected_mask(p, spans, k)
        return topk_mask(p, k)


def apply_mask(words, keep):
    return " ".join(w for w, k in zip(words, keep) if k)
