"""SPIRE: Semantic Pessimistic Imputed-Reward offline actor-critic for multimodal
sequential recommendation, plus all baselines in one framework.

Methods (cfg["method"]):
  gru4rec      ID-only GRU encoder, CE
  sasrec       ID-only transformer, CE
  sasrec_t     ID + LLM text features, CE
  sasrec_mm    ID + LLM text + CLIP image features, CE         (backbone of RL variants)
  sqn          sasrec_mm + Q head, TD on logged actions only     (Xin et al. 2020)
  snqn         sqn + negative actions with reward 0              (Xin et al. 2022)
  sa2c         snqn + advantage-weighted actor                   (Xin et al. 2022)
  spire        sa2c + pessimistic semantic reward imputation for unlogged actions,
               imputed actions used in critic targets and reward-weighted actor update
Flags allow ablations (no pessimism, cosine imputation, no image, no text, ...).
"""
import os, json, time, math, argparse, copy
import numpy as np
import torch, torch.nn as nn, torch.nn.functional as F

# ----------------------------------------------------------------------------- data
class Data:
    def __init__(self, path, maxlen=50, device="cuda"):
        z = np.load(path, allow_pickle=True)
        self.seqs = list(z["seq_items"]); self.rats = list(z["seq_rat"])
        self.text = torch.tensor(z["text_emb"].astype(np.float32))
        self.img = torch.tensor(z["img_emb"].astype(np.float32))
        self.img_mask = torch.tensor(z["img_mask"].astype(np.float32))
        self.n_items = self.text.shape[0] - 1
        self.maxlen = maxlen; self.device = device
        self.n_users = len(self.seqs)
        # popularity on training part
        pop = np.zeros(self.n_items + 1, dtype=np.int64)
        for s in self.seqs:
            np.add.at(pop, s[:-2], 1)
        self.pop = pop
        order = np.argsort(-pop[1:]) + 1
        head_n = int(0.2 * self.n_items)
        self.is_tail = np.ones(self.n_items + 1, dtype=bool); self.is_tail[order[:head_n]] = False
        self.is_tail[0] = False

    def train_arrays(self):
        """Left-padded windows of the training prefix (everything except last 2).
        Long prefixes are cut into chunks so every training transition is used."""
        L = self.maxlen
        X, R, U = [], [], []
        for ui, (s, r) in enumerate(zip(self.seqs, self.rats)):
            s = s[:-2]; r = r[:-2]
            if len(s) < 2: continue
            # chunks of length L+1 (inputs L, targets L), stride L
            end = len(s)
            while end > 1:
                st = max(0, end - (L + 1))
                ch, rc = s[st:end], r[st:end]
                x = np.zeros(L + 1, dtype=np.int64); rr = np.zeros(L + 1, dtype=np.float32)
                x[-len(ch):] = ch; rr[-len(ch):] = rc
                X.append(x); R.append(rr); U.append(ui)
                if st == 0: break
                end = st + 1
        self.train_uid = torch.tensor(np.array(U, dtype=np.int64))
        return torch.tensor(np.stack(X)), torch.tensor(np.stack(R))

    def eval_arrays(self, split):
        if not hasattr(self, "_ev"): self._ev = {}
        if split in self._ev: return self._ev[split]
        L = self.maxlen
        X, T, TR, H = [], [], [], []
        for s, r in zip(self.seqs, self.rats):
            if split == "valid": hist, tgt, tr = s[:-2], s[-2], r[-2]
            else: hist, tgt, tr = s[:-1], s[-1], r[-1]
            h = hist[-L:]
            x = np.zeros(L, dtype=np.int64); x[-len(h):] = h
            X.append(x); T.append(tgt); TR.append(tr); H.append(hist)
        mh = max(len(h) for h in H)
        Hp = np.zeros((len(H), mh), dtype=np.int64)
        for i, h in enumerate(H): Hp[i, :len(h)] = h
        self._ev[split] = (torch.tensor(np.stack(X)), torch.tensor(T), torch.tensor(TR, dtype=torch.float32), torch.tensor(Hp))
        return self._ev[split]


def reward_of(r, scheme):
    if scheme == "rating": return r / 5.0          # 1,2,3,4,5 -> .2,.4,.6,.8,1
    return (r > 0).float()                          # binary


# ----------------------------------------------------------------------------- model
class ItemEncoder(nn.Module):
    def __init__(self, data, d, use_id=True, use_text=True, use_img=True, drop=0.2):
        super().__init__()
        self.use_id, self.use_text, self.use_img = use_id, use_text, use_img
        n = data.n_items + 1
        self.id_emb = nn.Embedding(n, d, padding_idx=0)
        nn.init.normal_(self.id_emb.weight, std=0.02)
        self.register_buffer("text", data.text); self.register_buffer("img", data.img)
        self.register_buffer("img_mask", data.img_mask.unsqueeze(-1))
        if use_text:
            self.pt = nn.Sequential(nn.Linear(data.text.shape[1], 2 * d), nn.GELU(), nn.Linear(2 * d, d))
        if use_img:
            self.pv = nn.Sequential(nn.Linear(data.img.shape[1], 2 * d), nn.GELU(), nn.Linear(2 * d, d))
        n_mod = int(use_id) + int(use_text) + int(use_img)
        self.gate = nn.Linear(d * n_mod, n_mod) if n_mod > 1 else None
        self.ln = nn.LayerNorm(d); self.drop = nn.Dropout(drop)

    def all_items(self):
        parts = []
        if self.use_id: parts.append(self.id_emb.weight)
        if self.use_text: parts.append(self.pt(self.text))
        if self.use_img: parts.append(self.pv(self.img) * self.img_mask)
        if self.gate is None: e = parts[0]
        else:
            g = torch.softmax(self.gate(torch.cat(parts, -1)), -1)       # per-item modality gate
            e = sum(g[:, k:k + 1] * p for k, p in enumerate(parts)) * len(parts)
        e = self.ln(e)
        e = e.clone(); e[0] = 0
        return e


class SeqEncoder(nn.Module):
    def __init__(self, d, maxlen, layers=2, heads=2, drop=0.2, kind="sasrec"):
        super().__init__()
        self.kind = kind
        if kind == "gru":
            self.rnn = nn.GRU(d, d, batch_first=True)
        else:
            self.pos = nn.Embedding(maxlen, d)
            layer = nn.TransformerEncoderLayer(d, heads, 2 * d, drop, batch_first=True, norm_first=True, activation="gelu")
            self.tf = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)
            self.register_buffer("causal", torch.triu(torch.ones(maxlen, maxlen, dtype=torch.bool), 1))
        self.ln = nn.LayerNorm(d); self.drop = nn.Dropout(drop)

    def forward(self, x_emb, pad):
        if self.kind == "gru":
            h, _ = self.rnn(self.drop(x_emb))
            return self.ln(h)
        L = x_emb.shape[1]
        h = self.drop(x_emb + self.pos.weight[:L].unsqueeze(0))
        # left padding: allow attending to self so fully padded rows stay finite
        h = self.tf(h, mask=self.causal[:L, :L])
        return self.ln(h)


class Net(nn.Module):
    def __init__(self, data, cfg):
        super().__init__()
        d = cfg["d"]
        m = cfg["method"]
        use_text = m not in ("gru4rec", "sasrec") and not cfg.get("no_text", False)
        use_img = m not in ("gru4rec", "sasrec", "sasrec_t") and not cfg.get("no_img", False)
        self.items = ItemEncoder(data, d, True, use_text, use_img, cfg["drop"])
        self.enc = SeqEncoder(d, cfg["maxlen"], cfg["layers"], cfg["heads"], cfg["drop"], "gru" if m == "gru4rec" else "sasrec")
        self.rl = m in ("sqn", "snqn", "sa2c", "spire")
        if self.rl:
            self.qproj = nn.Sequential(nn.Linear(d, d), nn.GELU(), nn.Linear(d, d))

    def states(self, x, E):
        return self.enc(E[x], x == 0)

    def q_values(self, h, E):          # Q(s, a) = g(h) . e_a   (content-aware critic)
        return self.qproj(h) @ E.T


# ----------------------------------------------------------------------------- LLM-ESR baseline
class LLMESRItems(nn.Module):
    """LLM-ESR item side (Liu et al., NeurIPS 2024): semantic view = frozen LLM item embedding through a
    two-layer linear adapter (d_llm -> d_llm/2 -> d, no activation); collaborative view = trainable ID
    embedding initialised with a PCA (to d dims) of the LLM embeddings. Items are the concatenation [id : se]."""
    def __init__(self, llm, d):
        super().__init__()
        self.register_buffer("llm", llm)
        dl = llm.shape[1]
        self.adapter = nn.Sequential(nn.Linear(dl, dl // 2), nn.Linear(dl // 2, d))
        x = llm[1:] - llm[1:].mean(0, keepdim=True)
        _, _, V = torch.linalg.svd(x, full_matrices=False)
        pca = torch.cat([torch.zeros(1, d), x @ V[:d].T], 0)
        self.id_emb = nn.Embedding(llm.shape[0], d, padding_idx=0)
        with torch.no_grad(): self.id_emb.weight.copy_(pca)
        # per-view LayerNorm, as in the shared ItemEncoder: without it the PCA/adapter outputs (norm ~0.1-0.3)
        # are swamped by the positional embeddings and the softmax starts almost flat
        self.ln_id, self.ln_se = nn.LayerNorm(d), nn.LayerNorm(d)

    def all_items(self):
        e = torch.cat([self.ln_id(self.id_emb.weight), self.ln_se(self.adapter(self.llm))], -1)
        e = e.clone(); e[0] = 0
        return e


class LLMESRNet(nn.Module):
    """Dual-view LLM-ESR on a SASRec backbone: sequence-level fusion by two causal cross-attentions
    (semantic->ID, ID->semantic), one shared sequence encoder for both views, logit-level fusion by
    concatenating the two user representations (score = sum of the per-view dot products)."""
    def __init__(self, data, cfg):
        super().__init__()
        d = cfg["d"]; self.d = d; self.rl = False
        if cfg.get("esr_feats", "text") == "mm":
            llm = frozen_features(data, "cpu")
        else:
            llm = F.normalize(data.text, dim=-1); llm[0] = 0
        self.items = LLMESRItems(llm, d)
        self.enc = SeqEncoder(d, cfg["maxlen"], cfg["layers"], cfg["heads"], cfg["drop"], "sasrec")
        self.se2id = nn.MultiheadAttention(d, cfg["heads"], dropout=cfg["drop"], batch_first=True)
        self.id2se = nn.MultiheadAttention(d, cfg["heads"], dropout=cfg["drop"], batch_first=True)
        self.register_buffer("causal", torch.triu(torch.ones(cfg["maxlen"], cfg["maxlen"], dtype=torch.bool), 1))

    def states(self, x, E):
        d = self.d; L = x.shape[1]; msk = self.causal[:L, :L]
        s_id, s_se = E[x][..., :d], E[x][..., d:]
        f_se = s_se + self.se2id(s_se, s_id, s_id, attn_mask=msk, need_weights=False)[0]
        f_id = s_id + self.id2se(s_id, s_se, s_se, attn_mask=msk, need_weights=False)[0]
        pad = x == 0
        return torch.cat([self.enc(f_id, pad), self.enc(f_se, pad)], -1)


def similar_users(data, llm, n_sim, device, chunk=1024):
    """Retrieval for LLM-ESR self-distillation: user semantic embedding = normalised mean of the frozen LLM
    embeddings of the user's training items; top-n_sim other users by cosine."""
    llm = F.normalize(llm, dim=-1).to(device)
    U = torch.stack([llm[torch.as_tensor(np.asarray(s[:-2]), device=device)].mean(0) if len(s) > 2 else torch.zeros(llm.shape[1], device=device)
                     for s in data.seqs])
    U = F.normalize(U, dim=-1)
    out = torch.zeros(len(data.seqs), n_sim, dtype=torch.long)
    for b in range(0, U.shape[0], chunk):
        sim = U[b:b + chunk] @ U.T
        sim[torch.arange(sim.shape[0], device=device), torch.arange(b, b + sim.shape[0], device=device)] = -9
        out[b:b + chunk] = sim.topk(n_sim, -1).indices.cpu()
    L = data.maxlen
    seq = torch.zeros(len(data.seqs), L, dtype=torch.long)
    for u, s in enumerate(data.seqs):
        s = s[:-2][-L:]
        if len(s): seq[u, -len(s):] = torch.as_tensor(np.asarray(s))
    return out, seq


# ----------------------------------------------------------------------------- reward model
class RewardEnsemble(nn.Module):
    """K bootstrapped heads predicting reward of (state, item) from frozen LLM-text + CLIP
    features. Mean = semantic reward estimate, std = epistemic uncertainty."""
    def __init__(self, fdim, K=5, hid=256):
        super().__init__()
        self.heads = nn.ModuleList([nn.Sequential(nn.Linear(3 * fdim, hid), nn.GELU(), nn.Linear(hid, hid), nn.GELU(), nn.Linear(hid, 1)) for _ in range(K)])
    def forward(self, u, c):           # u: [..., f], c: [..., f]  -> [K, ...]
        z = torch.cat([u, c, u * c], -1)
        return torch.stack([torch.sigmoid(h(z).squeeze(-1)) for h in self.heads])


def cf_features(data, k=64):
    """Collaborative item vectors: truncated SVD of the binary user-item matrix of the training prefixes
    (item factor V * sqrt(S)); items without training interactions get a zero vector."""
    import scipy.sparse as sp
    from scipy.sparse.linalg import svds
    rows, cols = [], []
    for ui, s in enumerate(data.seqs):
        it = np.unique(np.asarray(s[:-2], dtype=np.int64))
        rows.append(np.full(len(it), ui)); cols.append(it)
    rows = np.concatenate(rows); cols = np.concatenate(cols)
    X = sp.csr_matrix((np.ones(len(rows), dtype=np.float64), (rows, cols)), shape=(data.n_users, data.n_items + 1))
    v0 = np.random.RandomState(0).rand(min(X.shape))
    _, S, Vt = svds(X, k=k, v0=v0)
    f = torch.tensor((Vt.T * np.sqrt(S)).astype(np.float32))
    f[0] = 0
    return f


def frozen_features(data, device, kind="mm"):
    """Item vectors that define the soft targets. mm (default): [LLM text : 0.5 * CLIP image];
    text / img: one modality only; cf: collaborative SVD vectors (no content at all)."""
    t = F.normalize(data.text, dim=-1); v = F.normalize(data.img, dim=-1) * data.img_mask.unsqueeze(-1)
    if kind == "text": f = t.clone()
    elif kind == "img": f = v.clone()
    elif kind == "cf": f = cf_features(data)
    else: f = torch.cat([t, 0.5 * v], -1)
    f[0] = 0
    return f.to(device)


def state_profile(x, feats, window=10):
    """Semantic user profile at every position: mean of frozen features of the last `window` items."""
    f = feats[x]                                   # B, L, D
    m = (x > 0).float().unsqueeze(-1)
    cs = torch.cumsum(f * m, 1); cn = torch.cumsum(m, 1)
    cs_shift = torch.cat([torch.zeros_like(cs[:, :window]), cs[:, :-window]], 1)
    cn_shift = torch.cat([torch.zeros_like(cn[:, :window]), cn[:, :-window]], 1)
    return (cs - cs_shift) / (cn - cn_shift).clamp(min=1)


def semantic_neighbors(feats, k, device, chunk=4096):
    n = feats.shape[0]
    nb = torch.zeros(n, k, dtype=torch.long, device=device)
    fn = F.normalize(feats, dim=-1)
    for s in range(1, n, chunk):
        sim = fn[s:s + chunk] @ fn.T
        sim[:, 0] = -9
        sim[torch.arange(sim.shape[0]), torch.arange(s, min(s + chunk, n))] = -9
        nb[s:s + chunk] = sim.topk(k, -1).indices
    return nb


def alt_neighbors(data, kind, k, seed, device, ds):
    """Near-miss pools that are not defined by the content embedding (third review round):
    itemknn  : top-k items by cosine of item columns of the binary training matrix (behavioural neighbours)
    category : k random items of the same second-level Amazon category (taxonomy only, no embedding)"""
    n = data.n_items + 1
    if kind == "itemknn":
        import scipy.sparse as sp
        rows, cols = [], []
        for ui, s in enumerate(data.seqs):
            it = np.unique(np.asarray(s[:-2], dtype=np.int64))
            rows.append(np.full(len(it), ui)); cols.append(it)
        rows = np.concatenate(rows); cols = np.concatenate(cols)
        X = sp.csr_matrix((np.ones(len(rows), dtype=np.float32), (rows, cols)), shape=(data.n_users, n)).tocsc()
        norm = np.sqrt(np.asarray(X.multiply(X).sum(0)).ravel()).clip(min=1e-8)
        Xt = X.T.tocsr()
        nb = np.zeros((n, k), dtype=np.int64)
        rng = np.random.RandomState(seed)
        for s0 in range(1, n, 2048):
            C = (Xt[s0:s0 + 2048] @ X).toarray() / norm[s0:s0 + 2048, None] / norm[None, :]
            C[:, 0] = -9; C[np.arange(C.shape[0]), np.arange(s0, min(s0 + 2048, n))] = -9
            C = C + 1e-6 * rng.rand(*C.shape)      # random tie-break among items without co-occurrence
            nb[s0:s0 + 2048] = np.argpartition(-C, k, 1)[:, :k]
        return torch.tensor(nb, device=device)
    cats = np.load(os.path.join(os.path.dirname(os.path.abspath(__file__)), f"cats_{ds}.npy"))
    rng = np.random.RandomState(seed)
    nb = np.zeros((n, k), dtype=np.int64)
    groups = {}
    for i in range(1, n): groups.setdefault(int(cats[i]), []).append(i)
    for i in range(1, n):
        g = np.array([j for j in groups[int(cats[i])] if j != i]) if len(groups[int(cats[i])]) > 1 else np.arange(1, n)
        nb[i] = rng.choice(g, k, replace=len(g) < k)
    return torch.tensor(nb, device=device)


def simrec_targets(feats, k, thr, temp, device, chunk=2048):
    """SimRec (Brody & Lagziel, 2024) target distribution per item: softmax(cos/T) over the k most similar items
    (the item itself included), items below the similarity threshold removed."""
    fn = F.normalize(feats, dim=-1); n = fn.shape[0]
    idx = torch.zeros(n, k, dtype=torch.long, device=device); p = torch.zeros(n, k, device=device)
    for s in range(1, n, chunk):
        sim = fn[s:s + chunk] @ fn.T
        sim[:, 0] = -9
        v, i = sim.topk(k, -1)
        v = torch.where(v >= thr, v / temp, torch.full_like(v, -1e9))
        idx[s:s + chunk] = i; p[s:s + chunk] = torch.softmax(v, -1)
    return idx, p


def train_reward_model(data, cfg, feats, X, Rr, nbrs, device, log):
    K = cfg["rm_heads"]
    rm = RewardEnsemble(feats.shape[1], K).to(device)
    opt = torch.optim.Adam(rm.parameters(), lr=1e-3)
    N = X.shape[0]
    for ep in range(cfg["rm_epochs"]):
        perm = torch.randperm(N)
        tot = 0
        for b in range(0, N, 512):
            idx = perm[b:b + 512]
            x = X[idx].to(device); rr = Rr[idx].to(device)
            inp, tgt, r = x[:, :-1], x[:, 1:], reward_of(rr[:, 1:], cfg["reward"])
            valid = (inp > 0) & (tgt > 0)
            u = state_profile(inp, feats, cfg["window"])[valid]
            pos = tgt[valid]; rpos = r[valid]
            n = pos.shape[0]
            neg_u = torch.randint(1, data.n_items + 1, (n, 2), device=device)
            neg_s = nbrs[pos.unsqueeze(1), torch.randint(0, nbrs.shape[1], (n, 2), device=device)]
            negs = torch.cat([neg_u, neg_s], 1)
            cand = torch.cat([pos.unsqueeze(1), negs], 1)                 # n, 5
            y = torch.cat([rpos.unsqueeze(1), torch.zeros_like(negs, dtype=torch.float)], 1)
            pred = rm(u.unsqueeze(1).expand(-1, cand.shape[1], -1), feats[cand])   # K, n, 5
            # bootstrap: each head sees a Poisson(1)-weighted resample
            w = torch.poisson(torch.ones(K, n, 1, device=device))
            loss = (F.binary_cross_entropy(pred.clamp(1e-6, 1 - 1e-6), y.unsqueeze(0).expand_as(pred), reduction="none") * w).mean()
            opt.zero_grad(); loss.backward(); opt.step(); tot += loss.item()
        log(f"  reward-model epoch {ep} loss {tot:.3f}")
    rm.eval()
    for p in rm.parameters(): p.requires_grad_(False)
    return rm


# ----------------------------------------------------------------------------- evaluation
@torch.no_grad()
def evaluate(net, data, split, device, eta=0.0, ks=(10, 20), bs=1024):
    net.eval()
    X, T, TR, H = data.eval_arrays(split)
    E = net.items.all_items()
    ranks = []
    for b in range(0, X.shape[0], bs):
        x = X[b:b + bs].to(device)
        h = net.states(x, E)[:, -1]
        s = h @ E.T
        if eta > 0 and net.rl:
            s = torch.log_softmax(s, -1) + eta * net.q_values(h, E)
        s.scatter_(1, H[b:b + bs].to(device), -1e9)
        s[:, 0] = -1e9
        t = T[b:b + bs].to(device)
        ts = s.gather(1, t.unsqueeze(1))
        ranks.append(((s > ts).sum(1) + 0.5 * ((s == ts).sum(1) - 1)).floor().long().cpu())
    r = torch.cat(ranks).numpy()
    tr = TR.numpy(); tgt = T.numpy()
    out = {}
    for k in ks:
        hit = (r < k).astype(float); nd = hit / np.log2(r + 2)
        out[f"HR@{k}"] = hit.mean(); out[f"NDCG@{k}"] = nd.mean()
        sat = tr / 5.0
        out[f"SatNDCG@{k}"] = (nd * sat).mean()                      # satisfaction-weighted
        tail = data.is_tail[tgt]
        out[f"TailHR@{k}"] = hit[tail].mean() if tail.any() else 0.0
        liked = tr >= 4
        out[f"LikedHR@{k}"] = hit[liked].mean()
        out[f"LowHR@{k}"] = hit[tr <= 2].mean() if (tr <= 2).any() else 0.0
    out["MRR"] = (1.0 / (r + 1)).mean()
    net.train()
    return out, r


@torch.no_grad()
def critic_diagnostics(net, data, device, bs=1024):
    """Does the critic carry ranking information of its own? Test ranking by Q alone (history excluded),
    and the Spearman correlation between Q(s, logged test item) and that item's rating."""
    net.eval()
    X, T, TR, H = data.eval_arrays("test")
    E = net.items.all_items(); ranks, qt = [], []
    for b in range(0, X.shape[0], bs):
        x = X[b:b + bs].to(device)
        h = net.states(x, E)[:, -1]
        s = net.q_values(h, E)
        t = T[b:b + bs].to(device)
        qt.append(s.gather(1, t.unsqueeze(1)).squeeze(1).cpu())
        s.scatter_(1, H[b:b + bs].to(device), -1e9); s[:, 0] = -1e9
        ts = s.gather(1, t.unsqueeze(1))
        ranks.append(((s > ts).sum(1) + 0.5 * ((s == ts).sum(1) - 1)).floor().long().cpu())
    r = torch.cat(ranks).numpy(); q = torch.cat(qt).numpy(); tr = TR.numpy()
    from scipy.stats import spearmanr
    out = _metrics_from_ranks(data, r, T, TR)
    out["spearman_q_rating"] = float(spearmanr(q, tr).correlation)
    out["q_mean"] = float(q.mean()); out["q_std"] = float(q.std())
    net.train()
    return out


# ----------------------------------------------------------------------------- training
def run_pop(cfg, data, out_dir, device, log):
    class P(nn.Module):
        rl = False
        def __init__(s):
            super().__init__(); s.p = torch.tensor(np.log1p(data.pop), dtype=torch.float32, device=device)
        def all_items(s): return None
        def states(s, x, E): return torch.zeros(x.shape[0], x.shape[1], 1, device=device)
    class Items:
        def all_items(self): return None
    net = P(); net.items = Items()
    X, T, TR, H = data.eval_arrays("test")
    # popularity scores: emulate evaluate() with a constant score vector
    out = {}
    for split in ("valid", "test"):
        X, T, TR, H = data.eval_arrays(split)
        s = net.p.unsqueeze(0).repeat(X.shape[0], 1)
        s.scatter_(1, H.to(device), -1e9); s[:, 0] = -1e9
        ts = s.gather(1, T.to(device).unsqueeze(1)); r = ((s > ts).sum(1) + 0.5 * ((s == ts).sum(1) - 1)).floor().long().cpu().numpy()
        tr = TR.numpy(); tgt = T.numpy(); res = {}
        for k in (10, 20):
            hit = (r < k).astype(float); nd = hit / np.log2(r + 2)
            res[f"HR@{k}"] = hit.mean(); res[f"NDCG@{k}"] = nd.mean(); res[f"SatNDCG@{k}"] = (nd * tr / 5).mean()
            tail = data.is_tail[tgt]; res[f"TailHR@{k}"] = hit[tail].mean(); res[f"LikedHR@{k}"] = hit[tr >= 4].mean()
            res[f"LowHR@{k}"] = hit[tr <= 2].mean() if (tr <= 2).any() else 0.0
        res["MRR"] = (1.0 / (r + 1)).mean()
        out[split] = {k: float(v) for k, v in res.items()}
        if split == "test": ranks = r
    o = {"cfg": cfg, "best_ep": 0, "train_time_s": 0, "eta": 0, "valid": {"0.0": out["valid"]}, "test_policy": out["test"], "test": out["test"], "hist": []}
    os.makedirs(out_dir, exist_ok=True)
    json.dump(o, open(f"{out_dir}/{cfg['name']}.json", "w"), indent=1)
    np.save(f"{out_dir}/{cfg['name']}_ranks.npy", ranks.astype(np.int32))
    log(f"  DONE {cfg['name']}: test NDCG@10 {out['test']['NDCG@10']:.4f} HR@10 {out['test']['HR@10']:.4f}")
    return o


def _metrics_from_ranks(data, r, T, TR):
    tr = TR.numpy(); tgt = T.numpy(); res = {}
    for k in (10, 20):
        hit = (r < k).astype(float); nd = hit / np.log2(r + 2)
        res[f"HR@{k}"] = hit.mean(); res[f"NDCG@{k}"] = nd.mean(); res[f"SatNDCG@{k}"] = (nd * tr / 5).mean()
        tail = data.is_tail[tgt]; res[f"TailHR@{k}"] = hit[tail].mean(); res[f"LikedHR@{k}"] = hit[tr >= 4].mean()
        res[f"LowHR@{k}"] = hit[tr <= 2].mean() if (tr <= 2).any() else 0.0
    res["MRR"] = (1.0 / (r + 1)).mean()
    return {k: float(v) for k, v in res.items()}


@torch.no_grad()
def _rank_with_item_matrix(data, split, W, device, bs=1024):
    """Score = binary history (whole history, as for the other methods) @ W, history items excluded."""
    X, T, TR, H = data.eval_arrays(split)
    n = data.n_items + 1; ranks = []
    for b in range(0, H.shape[0], bs):
        h = H[b:b + bs].to(device)
        xb = torch.zeros(h.shape[0], n, device=device, dtype=W.dtype); xb.scatter_(1, h, 1.0); xb[:, 0] = 0
        s = xb @ W
        s.scatter_(1, h, -1e9); s[:, 0] = -1e9
        ts = s.gather(1, T[b:b + bs].to(device).unsqueeze(1))
        ranks.append(((s > ts).sum(1) + 0.5 * ((s == ts).sum(1) - 1)).floor().long().cpu())
    r = torch.cat(ranks).numpy()
    return _metrics_from_ranks(data, r, T, TR), r


def run_itemitem(cfg, data, out_dir, device, log):
    """Non-neural item-item baselines on the binary training matrix (training prefixes, as for the neural models):
    EASE (Steck 2019) with L2 weight lambda; ItemKNN with cosine similarity, shrinkage and top-k neighbours.
    Hyperparameters are selected on validation NDCG@10; the selected model is evaluated on test."""
    t0 = time.time(); n = data.n_items + 1
    rows, cols = [], []
    for ui, s in enumerate(data.seqs):
        it = np.unique(np.asarray(s[:-2], dtype=np.int64))
        rows.append(np.full(len(it), ui)); cols.append(it)
    import scipy.sparse as sp
    rows = np.concatenate(rows); cols = np.concatenate(cols)
    Xs = sp.csr_matrix((np.ones(len(rows), dtype=np.float32), (rows, cols)), shape=(data.n_users, n))
    G = torch.from_numpy((Xs.T @ Xs).toarray().astype(np.float32)).to(device)   # item-item co-occurrence
    del Xs
    G[0, :] = 0; G[:, 0] = 0
    diag = torch.diagonal(G).clone()
    if cfg["method"] == "ease":
        grid = [dict(lam=l) for l in cfg.get("ease_grid", [10.0, 50.0, 100.0, 250.0, 500.0, 1000.0, 3000.0, 10000.0, 30000.0])]
    else:
        grid = [dict(k=k, shrink=sh) for k in cfg.get("knn_k", [20, 50, 100, 200, 500]) for sh in cfg.get("knn_shrink", [0.0, 10.0, 100.0, 1000.0])]
    def build(p):
        if cfg["method"] == "ease":
            A = G.clone(); A.diagonal().add_(p["lam"]); A[0, 0] = 1.0
            P = torch.cholesky_inverse(torch.linalg.cholesky(A)); del A
            B = P / (-torch.diagonal(P)).unsqueeze(0); B.fill_diagonal_(0.0); B[0, :] = 0; B[:, 0] = 0
            return B
        nrm = diag.sqrt()
        S = G / (nrm.unsqueeze(1) * nrm.unsqueeze(0) + p["shrink"] + 1e-12); S.fill_diagonal_(0.0)
        v, idx = S.topk(min(p["k"], n - 1), dim=0)            # keep top-k neighbours of each target item (column)
        W = torch.zeros_like(S); W.scatter_(0, idx, v); del S
        return W
    best = None; valid = {}
    for p in grid:
        W = build(p); res, _ = _rank_with_item_matrix(data, "valid", W, device)
        key = json.dumps(p); valid[key] = res
        log(f"  {cfg['method']} {key}: valid NDCG@10 {res['NDCG@10']:.4f}")
        if best is None or res["NDCG@10"] > valid[best]["NDCG@10"]: best = key
        del W
        if device != "cpu": torch.cuda.empty_cache()
    W = build(json.loads(best)); test, r = _rank_with_item_matrix(data, "test", W, device)
    o = {"cfg": dict(cfg, selected=json.loads(best)), "best_ep": 0, "train_time_s": time.time() - t0, "eta": 0,
         "valid": {"0.0": valid[best]}, "valid_grid": valid, "test_policy": test, "test": test, "hist": []}
    os.makedirs(out_dir, exist_ok=True)
    json.dump(o, open(f"{out_dir}/{cfg['name']}.json", "w"), indent=1)
    np.save(f"{out_dir}/{cfg['name']}_ranks.npy", r.astype(np.int32))
    log(f"  DONE {cfg['name']}: selected {best}, test NDCG@10 {test['NDCG@10']:.4f} HR@10 {test['HR@10']:.4f}")
    return o


_DIAG = {}


def impute_rewards(cfg, u, negs, a, feats, rm, kappa):
    """Imputed reward for unlogged actions `negs` (n, k). Returns lam * r * mask (target excluded).
    ensemble / const / cosine as in the paper; reviewer-requested magnitude-matched controls:
      cosmean     : a constant equal to the batch mean of the cosine reward (same mass, no grading)
      ens_matched : the pessimistic-ensemble reward rescaled to the batch mean of the cosine reward"""
    imp = cfg["impute"]
    mask = (negs != a.unsqueeze(1)).float()
    if imp in ("ensemble", "ens_matched"):
        pr = rm(u.unsqueeze(1).expand(-1, negs.shape[1], -1), feats[negs])   # K, n, k
        mu, sd = pr.mean(0), pr.std(0)
        msum = mask.sum().clamp(min=1)
        _DIAG.update(rm_mu=((mu * mask).sum() / msum).item(), rm_sd=((sd * mask).sum() / msum).item(),
                     rm_cv=((sd / mu.clamp(min=1e-6)) * mask).sum().item() / msum.item(),
                     rm_zero=(((mu - kappa * sd) <= 0).float() * mask).sum().item() / msum.item())
        r = (mu - kappa * sd).clamp(min=0)
    elif imp == "const":
        r = torch.full(negs.shape, cfg["const_r"], device=negs.device)
    else:   # cosine, cosmean: raw cosine similarity (no learned model, no uncertainty)
        r = F.cosine_similarity(u.unsqueeze(1), feats[negs], dim=-1).clamp(min=0)
    if cfg.get("rmean"):   # rescale to a fixed mean imputed reward per batch (equal-mass controls), grading kept
        r = r * cfg["rmean"] / ((r * mask).sum() / mask.sum().clamp(min=1)).clamp(min=1e-8)
    if imp in ("cosmean", "ens_matched"):
        cos = r if imp == "cosmean" else F.cosine_similarity(u.unsqueeze(1), feats[negs], dim=-1).clamp(min=0)
        target = (cos * mask).sum() / mask.sum().clamp(min=1)
        if imp == "cosmean":
            r = target.expand_as(r)
        else:
            r = r * target / ((r * mask).sum() / mask.sum().clamp(min=1)).clamp(min=1e-8)
    return cfg["lam"] * r * mask


def contrastive_loss(net, inp, valid, h, a, cfg, device):
    """DuoRec-style regulariser: InfoNCE between a sampled position's representation and a second,
    independently dropped-out view of a sequence with the same next item (supervised positive),
    falling back to the same position (unsupervised dropout augmentation)."""
    E2 = net.items.all_items()
    h2 = net.states(inp, E2)[valid]
    n = h.shape[0]; ns = min(cfg.get("cl_n", 512), n)
    sel = torch.randperm(n, device=device)[:ns]
    same = a[sel].unsqueeze(1) == a.unsqueeze(0)
    same[torch.arange(ns, device=device), sel] = False
    has = same.any(1)
    partner = (same.float() * torch.rand(same.shape, device=device)).argmax(1)
    pick = torch.where(has, partner, sel)
    z1, z2 = h[sel], h2[pick]
    lg = z1 @ z2.T / cfg.get("cl_tau", 1.0)
    lbl = torch.arange(ns, device=device)
    return 0.5 * (F.cross_entropy(lg, lbl) + F.cross_entropy(lg.T, lbl))


def run(cfg, data_path, out_dir, device="cuda", log=print):
    torch.manual_seed(cfg["seed"]); np.random.seed(cfg["seed"])
    if cfg.get("rmean") == "auto":   # mean similarity reward of SPIRE's default sampler and features (spire_cosmean runs)
        cfg["rmean"] = {"Musical_Instruments": 0.6067, "Industrial_and_Scientific": 0.5403, "Video_Games": 0.5379}[cfg["dataset"]]
    data = Data(data_path, cfg["maxlen"], device)
    if cfg["method"] == "pop":
        return run_pop(cfg, data, out_dir, device, log)
    if cfg["method"] in ("ease", "itemknn"):
        return run_itemitem(cfg, data, out_dir, device, log)
    X, Rr = data.train_arrays()
    net = (LLMESRNet(data, cfg) if cfg["method"] == "llmesr" else Net(data, cfg)).to(device)
    if cfg["method"] == "llmesr":
        sim_u, user_seq = similar_users(data, net.items.llm, cfg["esr_n"], device)
        sim_u, user_seq, train_uid = sim_u.to(device), user_seq.to(device), data.train_uid.to(device)
    tgt_net = copy.deepcopy(net) if net.rl else None
    if tgt_net is not None:
        for p in tgt_net.parameters(): p.requires_grad_(False)
        tgt_net.eval()
    opt = torch.optim.Adam(net.parameters(), lr=cfg["lr"], weight_decay=cfg.get("wd", 0.0))
    m = cfg["method"]
    feats = rm = nbrs = None
    esr_sst = m == "llmesr" and cfg.get("esr_sst", False)     # LLM-ESR + semantic soft targets (additivity test)
    use_sem_neg = (m in ("snqn", "sa2c", "spire", "semsup") or esr_sst) and cfg.get("sem_neg", True)
    if use_sem_neg or m in ("spire", "semsup"):
        feats = frozen_features(data, device, cfg.get("sem_feats", "mm"))
        if cfg.get("placebo", False):
            g = torch.Generator().manual_seed(1234 + cfg["seed"])
            perm = torch.randperm(feats.shape[0] - 1, generator=g) + 1
            feats = torch.cat([feats[:1], feats[perm.to(device)]], 0)
        nbrs = semantic_neighbors(feats, cfg["n_nbr"], device)
        if cfg.get("nbr_src", "emb") != "emb":
            nbrs = alt_neighbors(data, cfg["nbr_src"], cfg["n_nbr"], 4321, device, cfg["dataset"])
    if m == "simrec":
        sr_idx, sr_p = simrec_targets(frozen_features(data, device, cfg.get("sem_feats", "text")),
                                      cfg["simrec_k"], cfg["simrec_thr"], cfg["simrec_T"], device)
    if m in ("spire", "semsup") and cfg["impute"] in ("ensemble", "ens_matched"):
        rm = train_reward_model(data, cfg, feats, X, Rr, nbrs, device, log)
    gamma, kappa = cfg["gamma"], cfg["kappa"]
    best, best_ep, bad, hist = -1, 0, 0, []
    best_state = None
    N = X.shape[0]
    t0 = time.time()
    step = 0
    for ep in range(cfg["epochs"]):
        perm = torch.randperm(N)
        stats = {"ce": 0, "td": 0, "act": 0, "rneg": 0.0, "nb": 0}
        for b in range(0, N, cfg["bs"]):
            idx = perm[b:b + cfg["bs"]]
            x = X[idx].to(device); rr = Rr[idx].to(device)
            inp, tgt = x[:, :-1], x[:, 1:]
            valid = (inp > 0) & (tgt > 0)
            E = net.items.all_items()
            H = net.states(inp, E)                            # B, L, d
            h = H[valid]; a = tgt[valid]
            logits = h @ E.T
            logits[:, 0] = -1e9
            ce = F.cross_entropy(logits, a, reduction="none")
            if cfg.get("ls", 0.0) > 0:   # uniform label smoothing over real items (column 0 is padding)
                smooth = torch.logsumexp(logits, -1) - logits[:, 1:].mean(1)
                ce = (1 - cfg["ls"]) * ce + cfg["ls"] * smooth
            loss_actor = ce.mean(); stats["ce"] += ce.mean().item()
            if cfg.get("cl", 0.0) > 0:
                loss_actor = loss_actor + cfg["cl"] * contrastive_loss(net, inp, valid, h, a, cfg, device)
            if net.rl:
                r = reward_of(rr[:, 1:], cfg["reward"])[valid]
                # next state: position t+1 of same sequence; done if t is last position
                Hn_full = torch.cat([H[:, 1:], H[:, -1:]], 1)
                last = torch.zeros_like(valid); last[:, -1] = True
                nvalid_next = torch.cat([valid[:, 1:], torch.zeros_like(valid[:, :1])], 1)
                done = (~nvalid_next)[valid].float()
                with torch.no_grad():
                    Et = tgt_net.items.all_items()
                    Ht = tgt_net.states(inp, Et)
                    Htn = torch.cat([Ht[:, 1:], Ht[:, -1:]], 1)[valid]
                    Hn = Hn_full[valid].detach()
                    # double Q: argmax with online net, value with target net
                    qn_online = net.q_values(Hn, E.detach()); qn_online[:, 0] = -1e9
                    an = qn_online.argmax(-1)
                    qn_t = tgt_net.q_values(Htn, Et).gather(1, an.unsqueeze(1)).squeeze(1)
                    y_pos = r + gamma * (1 - done) * qn_t
                q_all = net.q_values(h, E)
                q_pos = q_all.gather(1, a.unsqueeze(1)).squeeze(1)
                td = F.mse_loss(q_pos, y_pos)
                if m in ("snqn", "sa2c", "spire"):
                    n = a.shape[0]; Ku, Ks = cfg["neg_u"], (cfg["neg_s"] if use_sem_neg else 0)
                    negs = [torch.randint(1, data.n_items + 1, (n, Ku), device=device)]
                    if Ks > 0: negs.append(nbrs[a.unsqueeze(1), torch.randint(0, nbrs.shape[1], (n, Ks), device=device)])
                    negs = torch.cat(negs, 1)
                    with torch.no_grad():
                        # unlogged action keeps the user in the same state
                        qs_online = net.q_values(h.detach(), E.detach()); qs_online[:, 0] = -1e9
                        a_s = qs_online.argmax(-1)
                        Hts = Ht[valid]
                        v_same = tgt_net.q_values(Hts, Et).gather(1, a_s.unsqueeze(1)).squeeze(1)
                        r_neg = torch.zeros_like(negs, dtype=torch.float)
                        if m == "spire":
                            u = state_profile(inp, feats, cfg["window"])[valid]
                            r_neg = impute_rewards(cfg, u, negs, a, feats, rm, kappa)
                            stats["rneg"] += (r_neg.sum() / (negs != a.unsqueeze(1)).sum().clamp(min=1)).item(); stats["nb"] += 1
                            for kd in ("rm_mu", "rm_sd", "rm_cv", "rm_zero"):
                                if kd in _DIAG: stats[kd] = stats.get(kd, 0.0) + _DIAG[kd]
                        # default (SNQN/SA2C convention): an unlogged action keeps the user in the same state and
                        # bootstraps from it; neg_boot=False treats it as a one-step outcome with target r_neg only
                        y_neg = r_neg + gamma * v_same.unsqueeze(1) if cfg.get("neg_boot", True) else r_neg
                    q_neg = q_all.gather(1, negs)
                    td = td + F.mse_loss(q_neg, y_neg)
                    if m in ("sa2c", "spire") and ep >= cfg["warm"]:
                        with torch.no_grad():
                            adv = q_pos - torch.cat([q_pos.unsqueeze(1), q_neg], 1).mean(1)
                            w0 = torch.exp(adv / cfg["beta"])
                            w = w0.clamp(max=cfg["wmax"])
                            w = w / w.mean()
                            stats["w_sd"] = stats.get("w_sd", 0.0) + w.std().item()
                            stats["w_clip"] = stats.get("w_clip", 0.0) + (w0 > cfg["wmax"]).float().mean().item()
                            stats["adv_sd"] = stats.get("adv_sd", 0.0) + adv.std().item()
                            stats["nw"] = stats.get("nw", 0) + 1
                        loss_actor = (w * ce).mean()
                    if m == "spire" and cfg["rho"] > 0:
                        # reward-weighted MLE on imputed (pessimistic) actions
                        lp = torch.log_softmax(logits, -1).gather(1, negs)
                        act = -(r_neg * lp).sum(1).mean()
                        loss_actor = loss_actor + cfg["rho"] * act
                        stats["act"] += act.item()
                loss = loss_actor + cfg["alpha"] * td
                stats["td"] += td.item()
            elif m == "llmesr":
                # retrieval-augmented self-distillation: student = user representation at the last position,
                # teacher = mean representation of the user's esr_n most similar users (gradient stopped)
                with torch.no_grad():
                    nb_u = sim_u[train_uid[idx.to(device)]]                       # B, N
                    tch = net.states(user_seq[nb_u.reshape(-1)], E)[:, -1].view(nb_u.shape[0], nb_u.shape[1], -1).mean(1)
                sd = F.mse_loss(H[:, -1], tch); stats["td"] += sd.item()
                loss = loss_actor + cfg["esr_alpha"] * sd
                if esr_sst:
                    # same semantic soft-target term as Sup+Sim / SPIRE, on the LLM-ESR encoder
                    n = a.shape[0]
                    negs = torch.cat([torch.randint(1, data.n_items + 1, (n, cfg["neg_u"]), device=device),
                                      nbrs[a.unsqueeze(1), torch.randint(0, nbrs.shape[1], (n, cfg["neg_s"]), device=device)]], 1)
                    with torch.no_grad():
                        u = state_profile(inp, feats, cfg["window"])[valid]
                        r_neg = impute_rewards(cfg, u, negs, a, feats, rm, kappa)
                        stats["rneg"] += (r_neg.sum() / (negs != a.unsqueeze(1)).sum().clamp(min=1)).item(); stats["nb"] += 1
                    lp = torch.log_softmax(logits, -1).gather(1, negs)
                    act = -(r_neg * lp).sum(1).mean(); stats["act"] += act.item()
                    loss = loss + cfg["rho"] * act
            elif m == "semsup":
                # supervised control: same imputed-reward actor term, no critic / TD / advantage weighting
                n = a.shape[0]
                negs = torch.cat([torch.randint(1, data.n_items + 1, (n, cfg["neg_u"]), device=device),
                                  nbrs[a.unsqueeze(1), torch.randint(0, nbrs.shape[1], (n, cfg["neg_s"]), device=device)]], 1)
                with torch.no_grad():
                    u = state_profile(inp, feats, cfg["window"])[valid]
                    r_neg = impute_rewards(cfg, u, negs, a, feats, rm, kappa)
                    stats["rneg"] += (r_neg.sum() / (negs != a.unsqueeze(1)).sum().clamp(min=1)).item(); stats["nb"] += 1
                lp = torch.log_softmax(logits, -1).gather(1, negs)
                act = -(r_neg * lp).sum(1).mean(); stats["act"] += act.item()
                loss = loss_actor + cfg["rho"] * act
            elif m == "simrec":
                # (1 - lambda) * next-item CE + lambda * CE towards the item-similarity distribution of the target
                lsm = torch.log_softmax(logits, -1)
                sim_l = -(sr_p[a] * lsm.gather(1, sr_idx[a])).sum(1).mean(); stats["act"] += sim_l.item()
                loss = (1 - cfg["simrec_lam"]) * loss_actor + cfg["simrec_lam"] * sim_l
            else:
                loss = loss_actor
            opt.zero_grad(); loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 5.0)
            opt.step(); step += 1
            if tgt_net is not None:
                with torch.no_grad():
                    for p, pt in zip(net.parameters(), tgt_net.parameters()):
                        pt.mul_(1 - cfg["tau"]).add_(cfg["tau"] * p)
        deadline = float(os.environ.get("SPIRE_DEADLINE", "1e18"))
        if (ep + 1) % cfg["eval_every"] == 0 or ep == cfg["epochs"] - 1 or (time.time() > deadline and best_state is None):
            res, _ = evaluate(net, data, "valid", device)
            hist.append({"ep": ep, **{k: float(v) for k, v in res.items()}, **stats, "rneg_mean": stats["rneg"] / max(stats["nb"], 1),
                         **{kd + "_mean": stats[kd] / max(stats["nb"], 1) for kd in ("rm_mu", "rm_sd", "rm_cv", "rm_zero") if kd in stats},
                         **{kd + "_mean": stats[kd] / max(stats.get("nw", 0), 1) for kd in ("w_sd", "w_clip", "adv_sd") if kd in stats}})
            log(f"  ep {ep:3d} {time.time()-t0:6.0f}s ce {stats['ce']:.1f} td {stats['td']:.2f} act {stats['act']:.2f} | valid NDCG@10 {res['NDCG@10']:.4f} HR@10 {res['HR@10']:.4f}")
            if res["NDCG@10"] > best:
                best, best_ep, bad = res["NDCG@10"], ep, 0
                best_state = {k: v.detach().clone() for k, v in net.state_dict().items()}
            else:
                bad += 1
                if bad >= cfg["patience"]: break
        if time.time() > deadline and best_state is not None:
            log(f"  deadline reached at epoch {ep}; stopping early"); cfg["stopped_by_deadline"] = True; break
    net.load_state_dict(best_state)
    # choose eta (policy + critic score fusion) on validation only
    etas = cfg.get("eta_grid") or ([0.0] + ([0.5, 1.0, 2.0, 4.0] if net.rl else []))
    vres = {e: evaluate(net, data, "valid", device, eta=e)[0] for e in etas}
    eta = max(etas, key=lambda e: vres[e]["NDCG@10"])
    test0, r0 = evaluate(net, data, "test", device, eta=0.0)
    testE, rE = evaluate(net, data, "test", device, eta=eta)
    critic = critic_diagnostics(net, data, device) if net.rl else None
    out = {"cfg": cfg, "best_ep": best_ep, "train_time_s": time.time() - t0, "eta": eta,
           "valid": {str(e): {k: float(v) for k, v in vres[e].items()} for e in etas},
           "test_policy": {k: float(v) for k, v in test0.items()},
           "test": {k: float(v) for k, v in testE.items()}, "hist": hist}
    if critic is not None: out["critic"] = critic
    name = cfg["name"]
    os.makedirs(out_dir, exist_ok=True)
    json.dump(out, open(f"{out_dir}/{name}.json", "w"), indent=1)
    np.save(f"{out_dir}/{name}_ranks.npy", rE.astype(np.int32))
    log(f"  DONE {name}: best_ep {best_ep} eta {eta} test NDCG@10 {testE['NDCG@10']:.4f} HR@10 {testE['HR@10']:.4f} (policy-only NDCG@10 {test0['NDCG@10']:.4f})")
    return out


DEFAULT = dict(d=64, maxlen=50, layers=2, heads=2, drop=0.3, lr=1e-3, wd=0.0, bs=256, epochs=200,
               eval_every=2, patience=8, seed=0, reward="rating",
               gamma=0.5, alpha=0.5, tau=0.01, neg_u=8, neg_s=8, n_nbr=50, sem_neg=True,
               warm=4, beta=1.0, wmax=3.0,
               impute="ensemble", const_r=0.05, rm_heads=5, rm_epochs=3, window=10, kappa=1.0, lam=1.0, rho=0.1,
               esr_n=10, esr_alpha=0.1,
               simrec_k=1000, simrec_thr=0.6, simrec_T=0.5, simrec_lam=0.3)
