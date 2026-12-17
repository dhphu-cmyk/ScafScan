"""Stage 2: retrains the networks on pre-generated mixtures with GPU augmentation (shift jitter, intensity jitter, sign
removal, peak dropout)."""
import inputs
inputs.install()
import argparse, glob, json, math, time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from train_stage1 import NF, ScafScanNet, prepare_set, predict
from evaluation_utils import auprc, label_matrix, vocabulary
from simulator import ComponentStore


class Store:
    def __init__(self, folder):
        ps = sorted(glob.glob(str(Path(folder) / "**/shard_*.npz"), recursive=True))
        parts = [dict(np.load(p)) for p in ps]
        self.n_sc, self.n_pw, self.n_cl = int(parts[0]["n_sc"]), int(parts[0]["n_pw"]), int(parts[0]["n_cl"])
        cat = lambda k: np.concatenate([p[k] for p in parts])
        self.c, self.h, self.li, self.s, self.hs = (cat(k) for k in ("c", "h", "li", "s", "hs"))
        offs, base = [np.zeros(1, np.int64)], 0
        for p in parts:
            offs.append(p["off"][1:] + base); base += p["off"][-1]
        self.off = np.concatenate(offs)
        self.solv, self.lib, self.share = cat("solv"), cat("lib").astype(np.float32), cat("share").astype(np.float32)
        self.ysc = np.unpackbits(cat("ysc"), 1)[:, :self.n_sc]; self.ypw = np.unpackbits(cat("ypw"), 1)[:, :self.n_pw]
        self.ycl = np.unpackbits(cat("ycl"), 1)[:, :self.n_cl]
        self.n = len(self.solv)
        print("batch store:", len(ps), "shards,", self.n, "mixtures,", len(self.c), "peaks", flush=True)

    def batch(self, idx):
        L = self.off[idx + 1] - self.off[idx]; m = int(L.max()); B = len(idx)
        X = np.zeros((B, m, 5), np.float32); M = np.ones((B, m), bool)
        for r, (i, l) in enumerate(zip(idx, L)):
            a, b = self.off[i], self.off[i + 1]
            X[r, :l, 0] = self.c[a:b] / 50.0; X[r, :l, 1] = self.h[a:b] / 1000.0; X[r, :l, 2] = self.li[a:b] / 1000.0
            X[r, :l, 3] = self.s[a:b]; X[r, :l, 4] = self.hs[a:b]; M[r, :l] = False
        return (torch.from_numpy(X), torch.from_numpy(M), torch.from_numpy(self.solv[idx].astype(np.int64)),
                torch.from_numpy(self.lib[idx]), torch.from_numpy(self.ysc[idx].astype(np.float32)),
                torch.from_numpy(self.ypw[idx].astype(np.float32)), torch.from_numpy(self.ycl[idx].astype(np.float32)),
                torch.from_numpy(self.share[idx]))


def encode_peaks_gpu(X, solv, f):
    c = X[..., 0:1] / 220.0 * f; h = X[..., 1:2] / 12.0 * f
    li = X[..., 2:3].clamp(-4, 0) / 4 + 1
    oh = F.one_hot(solv, 3).float()[:, None, :].expand(-1, X.size(1), -1)
    return torch.cat([torch.sin(c), torch.cos(c), torch.sin(h), torch.cos(h), li, X[..., 3:5], oh], -1)


def augment(X, M, g):
    B, N, _ = X.shape; dev = X.device
    X = X.clone()
    X[..., 0] += torch.randn(B, 1, device=dev, generator=g) * 0.2 + torch.randn(B, N, device=dev, generator=g) * 0.1
    X[..., 1] += torch.randn(B, 1, device=dev, generator=g) * 0.02 + torch.randn(B, N, device=dev, generator=g) * 0.005
    X[..., 2] += torch.randn(B, N, device=dev, generator=g) * 0.1
    strip_accents = torch.rand(B, 1, device=dev, generator=g) < 0.1
    X[..., 3] = torch.where(strip_accents, 0.0, X[..., 3]); X[..., 4] = torch.where(strip_accents, 0.0, X[..., 4])
    p = torch.rand(B, 1, device=dev, generator=g) * 0.15
    drop = (torch.rand(B, N, device=dev, generator=g) < p) & ~M
    li = X[..., 2].masked_fill(M, -99.0)
    drop.scatter_(1, li.argmax(1, keepdim=True), False)
    return X, M | drop


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", default="main"); ap.add_argument("--seed", type=int, default=0); ap.add_argument("--shard", required=True)
    ap.add_argument("--hours", type=float, default=1.35)  # training time per run of the article
    ap.add_argument("--out", required=True); ap.add_argument("--bs", type=int, default=256)
    ap.add_argument("--lr", type=float, default=3e-4); ap.add_argument("--eval_every", type=int, default=1000)
    ap.add_argument("--max_steps", type=int, default=10 ** 9); ap.add_argument("--small", action="store_true")
    a = ap.parse_args()
    torch.manual_seed(a.seed); rng = np.random.default_rng(a.seed)
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    g = torch.Generator(device=dev); g.manual_seed(a.seed)
    voc = vocabulary(); t0 = time.time(); log = open(out / "log.jsonl", "a", encoding="utf-8")

    def write_log(**k):
        k["t"] = round(time.time() - t0, 1); log.write(json.dumps(k, ensure_ascii=False) + "\n"); log.flush(); print(k, flush=True)

    store = Store(a.shard)
    write_log(event="start", variant=a.variant, seed=a.seed, n_mixtures=store.n, gpu=torch.cuda.get_device_name(0) if dev.type == "cuda" else None)
    library = None
    if a.variant == "lib_input":
        from library_baseline import LibraryBaseline
        library = LibraryBaseline(ComponentStore.from_store("train"), voc["sc"])
    set_ = {}
    for name in ["sim_val", "dev"]:
        ds, xs, lib = prepare_set(name, "main", voc, library)
        if a.small:
            ds, xs, lib = ds[:300], xs[:300], lib[:300]
        set_[name] = (label_matrix(ds, voc["sc"]), xs, lib)
    write_log(event="load_set_done")
    n_lib = len(voc["sc"]) if a.variant == "lib_input" else 0
    model = ScafScanNet(len(voc["sc"]), len(voc["pw"]), len(voc["cl"]), n_lib).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=0.01)
    scaler = torch.amp.GradScaler(enabled=dev.type == "cuda")
    f = ((2.0 ** torch.arange(NF, device=dev)) * math.pi)
    total = a.hours * 3600; step, best, losses = 0, -1.0, []
    while True:
        idx = rng.integers(0, store.n, a.bs)
        X, M, solv, LIB, ysc, ypw, ycl, share = [t.to(dev, non_blocking=True) for t in store.batch(idx)]
        X, M = augment(X, M, g)
        frac = min(1.0, (time.time() - t0) / total)
        lr = a.lr * min(1.0, (step + 1) / 1000) * (0.5 * (1 + math.cos(math.pi * frac)) * 0.95 + 0.05)
        for pg in opt.param_groups:
            pg["lr"] = lr
        with torch.autocast(dev.type, enabled=dev.type == "cuda"):
            s, p, c, d = model(encode_peaks_gpu(X, solv, f), M, LIB if n_lib else None)
        s, p, c, d = s.float(), p.float(), c.float(), d.float()
        loss = (F.binary_cross_entropy_with_logits(s, ysc) + 0.5 * F.binary_cross_entropy_with_logits(p, ypw)
                + 0.5 * F.binary_cross_entropy_with_logits(c, ycl) + 0.3 * F.kl_div(F.log_softmax(d, -1), share, reduction="batchmean"))
        opt.zero_grad(set_to_none=True); scaler.scale(loss).backward(); scaler.unscale_(opt)
        nn.utils.clip_grad_norm_(model.parameters(), 1.0); scaler.step(opt); scaler.update()
        losses.append(loss.item()); step += 1
        done = time.time() - t0 > total or step >= a.max_steps
        if step % a.eval_every == 0 or done:
            res = {}
            for name, (Y, xs, lib) in set_.items():
                S = predict(model, xs, lib, dev)[0]
                v = auprc(Y, S, voc["sc"], min_positive=20 if name == "sim_val" else 10)
                res[name] = round(float(np.mean(list(v.values()))), 4) if v else None
            write_log(event="eval", step=step, losses=round(float(np.mean(losses[-a.eval_every:])), 4), lr=round(lr, 6), **res)
            if res["sim_val"] is not None and res["sim_val"] > best:
                best = res["sim_val"]
                torch.save({"model": model.state_dict(), "variant": a.variant, "seed": a.seed, "step": step, "sim_val": best, "vocabulary": voc,
                            "cfg": {"n_lib": n_lib}}, out / "best.pt")
        if done:
            break
    ck = torch.load(out / "best.pt", map_location=dev, weights_only=False); model.load_state_dict(ck["model"])
    saved = {}
    for name, (Y, xs, lib) in set_.items():
        s, p, c = predict(model, xs, lib, dev)
        saved[f"{name}_sc"], saved[f"{name}_pw"], saved[f"{name}_cl"] = s, p, c
    np.savez_compressed(out / "logit_best.npz", **saved)
    write_log(event="done", step=step, best_sim_val=best, best_step=ck["step"])


if __name__ == "__main__":
    main()
