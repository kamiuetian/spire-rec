# SPIRE stage 1 (CPU, internet): sequences, item text, product images (224px JPEG bytes)
import os, sys, json, time, io, subprocess
import numpy as np, pandas as pd, requests
from concurrent.futures import ThreadPoolExecutor
from PIL import Image
OUT = "/kaggle/working"
B = "https://huggingface.co/datasets/McAuley-Lab/Amazon-Reviews-2023/resolve/main"
DATASETS = ["Musical_Instruments", "Industrial_and_Scientific", "Video_Games"]
t0 = time.time()
def log(*a): print(f"[{time.time()-t0:7.1f}s]", *a, flush=True)
def dl(url, path):
    subprocess.run(["wget", "-q", "-O", path, url], check=True); return path
def build_text(m):
    parts = []
    if m.get("title"): parts.append("Title: " + str(m["title"]))
    if m.get("store"): parts.append("Brand: " + str(m["store"]))
    cats = m.get("categories") or []
    if cats: parts.append("Category: " + " > ".join(cats))
    feats = m.get("features") or []
    if feats: parts.append("Features: " + " ; ".join(str(f) for f in feats[:5]))
    desc = m.get("description") or []
    if desc: parts.append("Description: " + " ".join(str(d) for d in desc)[:600])
    return "\n".join(parts)[:1500] if parts else "Unknown product"
def first_img(m):
    for im in (m.get("images") or []):
        if im.get("variant") == "MAIN" and im.get("large"): return im["large"]
    for im in (m.get("images") or []):
        if im.get("large"): return im["large"]
    return None
sess = requests.Session()
sess.mount("https://", requests.adapters.HTTPAdapter(pool_connections=96, pool_maxsize=96, max_retries=2))
def fetch(url):
    if url is None: return b""
    for _ in range(2):
        try:
            r = sess.get(url, timeout=20)
            if r.status_code != 200: continue
            im = Image.open(io.BytesIO(r.content)).convert("RGB"); im.thumbnail((256, 256))
            bio = io.BytesIO(); im.save(bio, "JPEG", quality=90); return bio.getvalue()
        except Exception: pass
    return b""
for ds in DATASETS:
    log("=====", ds)
    df = pd.read_csv(dl(f"{B}/benchmark/5core/rating_only/{ds}.csv", f"/tmp/{ds}.csv"))
    df.columns = ["user", "item", "rating", "ts"]
    n0 = len(df); df = df.drop_duplicates(["user", "item"], keep="first")
    item2idx = {a: i + 1 for i, a in enumerate(sorted(df.item.unique()))}
    df["iid"] = df.item.map(item2idx)
    df = df.sort_values(["user", "ts", "iid"], kind="mergesort")
    g = df.groupby("user", sort=True)
    seq_items = [np.array(x, dtype=np.int32) for x in g.iid.apply(list)]
    seq_rat = [np.array(x, dtype=np.int8) for x in g.rating.apply(lambda s: list(s.astype(int)))]
    seq_ts = [np.array(x, dtype=np.int64) for x in g.ts.apply(list)]
    lens = np.array([len(s) for s in seq_items])
    log("users", len(seq_items), "items", len(item2idx), "inter", len(df), "dups dropped", n0 - len(df), "min len", lens.min())
    mp = dl(f"{B}/raw/meta_categories/meta_{ds}.jsonl", f"/tmp/meta_{ds}.jsonl")
    n = len(item2idx) + 1
    texts = ["Unknown product"] * n; titles = [""] * n; urls = [None] * n; cats = [""] * n; found = 0
    with open(mp) as f:
        for line in f:
            m = json.loads(line); idx = item2idx.get(m.get("parent_asin"))
            if idx is None: continue
            found += 1; texts[idx] = build_text(m); titles[idx] = str(m.get("title") or ""); urls[idx] = first_img(m)
            c = m.get("categories") or []; cats[idx] = c[1] if len(c) > 1 else (c[0] if c else "")
    os.remove(mp)
    log("meta found", found, "urls", sum(u is not None for u in urls))
    with ThreadPoolExecutor(96) as ex:
        imgs = list(ex.map(fetch, urls))
    ok = sum(len(b) > 0 for b in imgs[1:])
    log("images ok", ok, "of", n - 1)
    np.savez(f"{OUT}/{ds}_raw.npz", seq_items=np.array(seq_items, dtype=object), seq_rat=np.array(seq_rat, dtype=object),
             seq_ts=np.array(seq_ts, dtype=object), texts=np.array(texts, dtype=object),
             imgs=np.array(imgs, dtype=object))
    pd.DataFrame({"iid": range(n), "asin": [""] + sorted(item2idx), "title": titles, "cat": cats,
                  "has_img": [len(b) > 0 for b in imgs]}).to_csv(f"{OUT}/{ds}_items.csv", index=False)
    rd = df.rating.value_counts().sort_index()
    json.dump({"dataset": ds, "users": len(seq_items), "items": n - 1, "interactions": int(len(df)),
               "density": float(len(df) / (len(seq_items) * (n - 1))), "mean_len": float(lens.mean()),
               "median_len": float(np.median(lens)), "meta_found": found, "img_coverage": ok / (n - 1),
               "rating_dist": {int(k): int(v) for k, v in rd.items()},
               "ts_min": int(df.ts.min()), "ts_max": int(df.ts.max())}, open(f"{OUT}/{ds}_stats.json", "w"), indent=1)
    os.remove(f"/tmp/{ds}.csv")
log("DONE")
