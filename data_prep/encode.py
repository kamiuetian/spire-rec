import subprocess, sys, os
def _gpu_ok():
    r = subprocess.run([sys.executable, "-c", "import torch;x=torch.randn(256,256,device='cuda');print(torch.cuda.get_device_name(0), float((x@x).sum()))"], capture_output=True, text=True)
    print("GPU check:", r.returncode, r.stdout.strip(), r.stderr.strip()[-300:], flush=True)
    return r.returncode == 0
if os.environ.get("SPIRE_TORCH_FIXED") != "1" and not _gpu_ok():
    print("Installing torch 2.8.0+cu126 for this GPU", flush=True)
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "torch==2.8.0", "torchvision==0.23.0", "--index-url", "https://download.pytorch.org/whl/cu126"])
    os.environ["SPIRE_TORCH_FIXED"] = "1"
    _gpu_ok()
    os.execv(sys.executable, [sys.executable] + sys.argv)
# SPIRE stage 2: LLM text embeddings (Qwen3-Embedding-0.6B) + CLIP ViT-B/16 image embeddings
import os, sys, glob, io, time, subprocess, gc, json
DATASETS = "Musical_Instruments,Industrial_and_Scientific,Video_Games".split(",")
try:
    import sentence_transformers
except ImportError:
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "sentence-transformers"], check=False)
import numpy as np, torch
from PIL import Image
t0 = time.time()
def log(*a): print(f"[{time.time()-t0:7.1f}s]", *a, flush=True)
dev = "cuda" if torch.cuda.is_available() else "cpu"
torch.set_num_threads(os.cpu_count())
log("device", dev, "threads", os.cpu_count())
for ds in DATASETS:
    raw = glob.glob(f"/kaggle/input/**/{ds}_raw.npz", recursive=True)[0]
    z = np.load(raw, allow_pickle=True)
    texts = list(z["texts"]); imgs = list(z["imgs"]); n = len(texts)
    from sentence_transformers import SentenceTransformer
    st = SentenceTransformer("Qwen/Qwen3-Embedding-0.6B", device=dev,
                             model_kwargs={"torch_dtype": torch.float16 if dev == "cuda" else torch.float32})
    st.max_seq_length = 256
    # sort by length for efficient batching
    order = np.argsort([len(t) for t in texts[1:]]) + 1
    e = st.encode([texts[i] for i in order], batch_size=64 if dev == "cuda" else 16, normalize_embeddings=True,
                  show_progress_bar=False, convert_to_numpy=True)
    temb = np.zeros((n, e.shape[1]), dtype=np.float16); temb[order] = e.astype(np.float16)
    del st; gc.collect()
    log(ds, "text", temb.shape)
    from transformers import CLIPModel, CLIPProcessor
    clip = CLIPModel.from_pretrained("openai/clip-vit-base-patch16").to(dev).eval()
    if dev == "cuda": clip = clip.half()
    proc = CLIPProcessor.from_pretrained("openai/clip-vit-base-patch16")
    iemb = np.zeros((n, clip.config.projection_dim), dtype=np.float16); imask = np.zeros(n, dtype=bool)
    idx = [i for i in range(1, n) if len(imgs[i]) > 0]
    for b in range(0, len(idx), 128):
        sub = idx[b:b + 128]
        ims = [Image.open(io.BytesIO(imgs[i])).convert("RGB") for i in sub]
        px = proc(images=ims, return_tensors="pt")["pixel_values"].to(dev)
        if dev == "cuda": px = px.half()
        with torch.no_grad():
            v = torch.nn.functional.normalize(clip.get_image_features(pixel_values=px).float(), dim=-1).cpu().numpy()
        iemb[sub] = v.astype(np.float16); imask[sub] = True
        if (b // 128) % 50 == 0: log(ds, "img", b, "/", len(idx))
    del clip; gc.collect()
    log(ds, "img", iemb.shape, "coverage", imask[1:].mean())
    np.savez_compressed(f"/kaggle/working/{ds}.npz", seq_items=z["seq_items"], seq_rat=z["seq_rat"], seq_ts=z["seq_ts"],
                        text_emb=temb, img_emb=iemb, img_mask=imask)
    log("saved", ds)
log("DONE")
