"""ConKeep: a small query-aware token classifier for constraint-preserving compression."""
import json
import os

import torch
import torch.nn as nn
from transformers import AutoModel, AutoTokenizer

from .tagger import tag_words

BACKBONE = "google/electra-small-discriminator"
CHUNK_WORDS = 220


class ConKeep(nn.Module):
    def __init__(self, backbone=BACKBONE, use_type_emb=True, query_aware=True):
        super().__init__()
        self.backbone = backbone
        self.use_type_emb = use_type_emb
        self.query_aware = query_aware
        self.enc = AutoModel.from_pretrained(backbone)
        cfg = self.enc.config
        emb_dim = getattr(cfg, "embedding_size", cfg.hidden_size)
        self.type_emb = nn.Embedding(5, emb_dim)
        nn.init.zeros_(self.type_emb.weight)
        self.head = nn.Linear(cfg.hidden_size, 1)

    def forward(self, input_ids, attention_mask, token_type_ids, ctags):
        e = self.enc.get_input_embeddings()(input_ids)
        if self.use_type_emb:
            e = e + self.type_emb(ctags)
        h = self.enc(inputs_embeds=e, attention_mask=attention_mask, token_type_ids=token_type_ids).last_hidden_state
        return self.head(h).squeeze(-1)

    def save(self, path):
        os.makedirs(path, exist_ok=True)
        torch.save(self.state_dict(), os.path.join(path, "model.pt"))
        with open(os.path.join(path, "config.json"), "w") as f:
            json.dump(dict(backbone=self.backbone, use_type_emb=self.use_type_emb, query_aware=self.query_aware), f)

    @classmethod
    def load(cls, path, device="cpu"):
        with open(os.path.join(path, "config.json")) as f:
            cfg = json.load(f)
        m = cls(**cfg)
        m.load_state_dict(torch.load(os.path.join(path, "model.pt"), map_location=device))
        return m.to(device).eval()


def chunks(n, size=CHUNK_WORDS):
    return [(s, min(n, s + size)) for s in range(0, n, size)] or [(0, 0)]


def encode(tok, question, words, labels=None, max_len=512, query_aware=True):
    """Encode (question, context-chunk) pairs. Returns list of feature dicts, one per chunk.

    Each feature carries `word_pos`: for each subtoken, the context word index it
    starts (or -1), so word-level predictions use the first subtoken. With
    `query_aware=False` the question is not given to the encoder (LLMLingua-2 style).
    """
    ctx_seq = 1 if query_aware else 0
    q_words = question.split()
    q_tags, _ = tag_words(q_words)
    c_tags, _ = tag_words(words)
    feats = []
    for s, e in chunks(len(words)):
        if query_aware:
            enc = tok(q_words, words[s:e], is_split_into_words=True, truncation="only_second", max_length=max_len)
        else:
            enc = tok(words[s:e], is_split_into_words=True, truncation=True, max_length=max_len)
        wid = enc.word_ids()
        seq = enc.sequence_ids()
        word_pos, ctags, labs = [], [], []
        prev = None
        for k, (w, sq) in enumerate(zip(wid, seq)):
            if sq == ctx_seq and w is not None:
                ctags.append(c_tags[s + w])
                if w != prev:
                    word_pos.append(s + w)
                    labs.append(labels[s + w] if labels is not None else -1)
                else:
                    word_pos.append(-1)
                    labs.append(-100)
                prev = w
            else:
                ctags.append(q_tags[w] if (query_aware and sq == 0 and w is not None) else 0)
                word_pos.append(-1)
                labs.append(-100)
                if sq != ctx_seq:
                    prev = None
        feats.append(dict(input_ids=enc["input_ids"], attention_mask=enc["attention_mask"],
                          token_type_ids=enc.get("token_type_ids", [0] * len(enc["input_ids"])),
                          ctags=ctags, word_pos=word_pos, labels=labs))
    return feats


def collate(batch, pad_id=0):
    L = max(len(b["input_ids"]) for b in batch)

    def pad(key, val):
        return torch.tensor([b[key] + [val] * (L - len(b[key])) for b in batch])

    return dict(input_ids=pad("input_ids", pad_id), attention_mask=pad("attention_mask", 0),
                token_type_ids=pad("token_type_ids", 0), ctags=pad("ctags", 0),
                labels=pad("labels", -100), word_pos=pad("word_pos", -1))


@torch.no_grad()
def word_probs(model, tok, question, words, device):
    """Keep-probability for every context word."""
    feats = encode(tok, question, words, query_aware=getattr(model, "query_aware", True))
    b = collate(feats, tok.pad_token_id)
    logits = model(**{k: b[k].to(device) for k in ("input_ids", "attention_mask", "token_type_ids", "ctags")})
    p = torch.sigmoid(logits.float()).cpu()
    out = [0.0] * len(words)
    wp = b["word_pos"]
    mask = wp >= 0
    for pos, val in zip(wp[mask].tolist(), p[mask].tolist()):
        out[pos] = val
    return out


def load_tokenizer(backbone=BACKBONE):
    return AutoTokenizer.from_pretrained(backbone)
