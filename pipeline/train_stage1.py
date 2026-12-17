"""Stage 1: peak encoding, Set Transformer (ScafScanNet) and training on mixtures simulated on the fly.

Variants (--variant): main (literature-derived and predicted components, background, CH2 sign, three heads and intensity share),
lit_only (literature-derived components only), no_background, no_sign, superclass_only, lib_input (library-baseline scores as an
additional input). Each mixture is drawn with domain randomization of the simulator settings. The best checkpoint is selected by
the macro AUPRC over superclasses on the simulated validation set; the development set is monitored only.
Outputs (--out): best.pt, log.jsonl, logit_best.npz.
Example: python -B train_stage1.py --variant main --seed 0 --hours 1.6 --out runs/stage1-main-s0"""
import inputs
inputs.install()
import argparse, json, math, os, time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, IterableDataset, get_worker_info

from evaluation_utils import auprc, label_matrix, load_set, vocabulary
from simulator import SOLVENTS, ComponentStore, Background, simulate_mixture

MAX_PEAKS = 512
NF = 8
FDIM = 4 * NF * 2 // 2 * 1


def encode_peaks(peaks, solv, drop_sign=False):
    d = peaks
    if len(d) > MAX_PEAKS:
        d = d[np.argsort(-d[:, 2])[:MAX_PEAKS]]
    c = d[:, 0:1] / 220.0; h = d[:, 1:2] / 12.0
    f = (2.0 ** np.arange(NF))[None, :] * np.pi
    enc = [np.sin(c * f), np.cos(c * f), np.sin(h * f), np.cos(h * f)]
    li = np.clip(d[:, 2:3], -4, 0) / 4 + 1
    sign = np.zeros((len(d), 2), np.float32) if drop_sign else d[:, 3:5]
    oh = np.zeros((len(d), 3), np.float32); oh[:, SOLVENTS.index(solv) if solv in SOLVENTS else 0] = 1
    return np.concatenate(enc + [li, sign, oh], 1).astype(np.float32)


N_FEATURES = 4 * NF + 1 + 2 + 3


def label_vectors(h, voc):
    sc = {s: i for i, s in enumerate(voc["sc"])}; pw = {s: i for i, s in enumerate(voc["pw"])}; cl = {s: i for i, s in enumerate(voc["cl"])}
    ysc = np.zeros(len(sc), np.float32); ypw = np.zeros(len(pw), np.float32); ycl = np.zeros(len(cl), np.float32)
    for s in h["sc"]:
        if s in sc: ysc[sc[s]] = 1
    for s in h["pw"]:
        if s in pw: ypw[pw[s]] = 1
    for s in h["cl"]:
        if s in cl: ycl[cl[s]] = 1
    share = np.zeros(len(sc) + 2, np.float32)
    for k, v in h["share_sc"].items():
        share[sc[k] if k in sc else (len(sc) if k == "background" else len(sc) + 1)] += v
    share /= max(share.sum(), 1e-6)
    return ysc, ypw, ycl, share


class MixtureStream(IterableDataset):
    def __init__(self, variant, seed, voc):
        self.variant, self.seed, self.voc = variant, seed, voc

    def __iter__(self):
        wi = get_worker_info(); wid = wi.id if wi else 0
        rng = np.random.default_rng([self.seed, wid, int(time.time() * 1000) % 100000])
        store = ComponentStore.from_store("train"); background = Background()
        if self.variant == "lit_only":
            store.ds = [t for t in store.ds if t.lit is not None]
        library = None
        if self.variant == "lib_input":
            from library_baseline import LibraryBaseline
            library = LibraryBaseline(store, self.voc["sc"])
        while True:
            cf = {"p_lit": 1.0 if self.variant == "lit_only" else rng.uniform(0.3, 0.9),
                  "gnn_sd_c": 0.8 * rng.uniform(0.5, 1.5), "gnn_sd_h": 0.12 * rng.uniform(0.5, 1.5),
                  "k_median": rng.uniform(8, 18), "threshold_min": rng.uniform(30, 100), "threshold_max": rng.uniform(300, 1200),
                  "p_background": 0.0 if self.variant == "no_background" else rng.uniform(0.5, 0.9), "background_conc_sd": rng.uniform(0.8, 1.6),
                  "p_split_ch2": rng.uniform(0.05, 0.3), "offset_c": rng.uniform(0.1, 0.5), "offset_h": rng.uniform(0.01, 0.05)}
            h = simulate_mixture(rng, store, background, config=cf)
            x = encode_peaks(h["peaks"], h["solvent"], self.variant == "no_sign")
            lib = library.score(h["peaks"], h["solvent"]) if library else np.zeros(0, np.float32)
            yield (x, lib) + label_vectors(h, self.voc)


def collate(batch):
    n = max(len(b[0]) for b in batch)
    X = np.zeros((len(batch), n, N_FEATURES), np.float32); M = np.ones((len(batch), n), bool)
    for i, b in enumerate(batch):
        X[i, :len(b[0])] = b[0]; M[i, :len(b[0])] = False
    out = [torch.from_numpy(X), torch.from_numpy(M)]
    for k in range(1, 6):
        out.append(torch.from_numpy(np.stack([b[k] for b in batch])))
    return out


class MAB(nn.Module):
    def __init__(self, d, h):
        super().__init__()
        self.ln1 = nn.LayerNorm(d); self.ln2 = nn.LayerNorm(d); self.lnk = nn.LayerNorm(d)
        self.att = nn.MultiheadAttention(d, h, batch_first=True)
        self.ff = nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(), nn.Linear(4 * d, d))

    def forward(self, q, k, mk=None):
        a, _ = self.att(self.ln1(q), self.lnk(k), self.lnk(k), key_padding_mask=mk, need_weights=False)
        q = q + a
        return q + self.ff(self.ln2(q))


class ISAB(nn.Module):
    def __init__(self, d, h, m):
        super().__init__()
        self.I = nn.Parameter(torch.randn(1, m, d) * 0.02); self.m1 = MAB(d, h); self.m2 = MAB(d, h)

    def forward(self, x, mk):
        H = self.m1(self.I.expand(x.size(0), -1, -1), x, mk)
        return self.m2(x, H)


class ScafScanNet(nn.Module):
    def __init__(self, n_sc, n_pw, n_cl, n_lib=0, d=256, h=8, L=4, m=32):
        super().__init__()
        self.encoder = nn.Sequential(nn.Linear(N_FEATURES, d), nn.GELU(), nn.Linear(d, d))
        self.blocks = nn.ModuleList([ISAB(d, h, m) for _ in range(L)])
        self.S = nn.Parameter(torch.randn(1, 1, d) * 0.02); self.pma = MAB(d, h)
        self.lib = nn.Sequential(nn.Linear(n_lib, d), nn.GELU()) if n_lib else None
        self.trunk = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, d), nn.GELU())
        self.sc = nn.Linear(d, n_sc); self.pw = nn.Linear(d, n_pw); self.cl = nn.Linear(d, n_cl); self.share = nn.Linear(d, n_sc + 2)

    def forward(self, x, mk, lib=None):
        z = self.encoder(x)
        for l in self.blocks:
            z = l(z, mk)
        p = self.pma(self.S.expand(z.size(0), -1, -1), z, mk)[:, 0]
        if self.lib is not None:
            p = p + self.lib(lib)
        p = self.trunk(p)
        return self.sc(p), self.pw(p), self.cl(p), self.share(p)


def prepare_set(name, variant, voc, library):
    ds = load_set(name)["ds"]
    xs = [encode_peaks(h["peaks"], h["solvent"], variant == "no_sign") for h in ds]
    lib = [library.score(h["peaks"], h["solvent"]) if library else np.zeros(0, np.float32) for h in ds]
    return ds, xs, lib


@torch.no_grad()
def predict(model, xs, lib, dev, bs=256):
    model.eval(); out = [[], [], []]
    for i in range(0, len(xs), bs):
        batch = [(x, b) + (np.zeros(1, np.float32),) * 4 for x, b in zip(xs[i:i + bs], lib[i:i + bs])]
        X, M, LIB = collate(batch)[:3]
        with torch.autocast(dev.type, enabled=dev.type == "cuda"):
            s, p, c, _ = model(X.to(dev), M.to(dev), LIB.to(dev) if LIB.numel() else None)
        for k, v in enumerate((s, p, c)):
            out[k].append(v.float().cpu().numpy())
    model.train()
    return [np.concatenate(o) for o in out]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", default="main"); ap.add_argument("--seed", type=int, default=0); ap.add_argument("--hours", type=float, default=1.6)
    ap.add_argument("--out", required=True); ap.add_argument("--workers", type=int, default=4); ap.add_argument("--bs", type=int, default=128)
    ap.add_argument("--max_steps", type=int, default=10 ** 9); ap.add_argument("--eval_every", type=int, default=2000)
    ap.add_argument("--lr", type=float, default=3e-4); ap.add_argument("--small", action="store_true", help="test run: evaluation sets of 300 mixtures")
    a = ap.parse_args()
    torch.manual_seed(a.seed); np.random.seed(a.seed)
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    voc = vocabulary(); t0 = time.time()
    log = open(out / "log.jsonl", "a", encoding="utf-8")

    def write_log(**k):
        k["t"] = round(time.time() - t0, 1); log.write(json.dumps(k, ensure_ascii=False) + "\n"); log.flush(); print(k, flush=True)

    write_log(event="start", variant=a.variant, seed=a.seed, dev=str(dev), gpu=torch.cuda.get_device_name(0) if dev.type == "cuda" else None)
    library = None
    if a.variant == "lib_input":
        from library_baseline import LibraryBaseline
        library = LibraryBaseline(ComponentStore.from_store("train"), voc["sc"])
    set_ = {}
    for name in ["sim_val", "dev"]:
        ds, xs, lib = prepare_set(name, a.variant, voc, library)
        if a.small:
            ds, xs, lib = ds[:300], xs[:300], lib[:300]
        set_[name] = (label_matrix(ds, voc["sc"]), xs, lib)
    write_log(event="load_set_done")
    model = ScafScanNet(len(voc["sc"]), len(voc["pw"]), len(voc["cl"]), len(voc["sc"]) if a.variant == "lib_input" else 0).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=0.01)
    scaler = torch.amp.GradScaler(enabled=dev.type == "cuda")
    dl = DataLoader(MixtureStream(a.variant, a.seed, voc), batch_size=a.bs, num_workers=a.workers, collate_fn=collate,
                    persistent_workers=a.workers > 0, prefetch_factor=4 if a.workers else None)
    total_s = a.hours * 3600
    step, best, losses = 0, -1.0, []
    w_pw, w_cl, w_share = (0.0, 0.0, 0.3) if a.variant == "superclass_only" else (0.5, 0.5, 0.3)
    for X, M, LIB, ysc, ypw, ycl, share in dl:
        frac = min(1.0, (time.time() - t0) / total_s)
        lr = a.lr * min(1.0, (step + 1) / 1000) * (0.5 * (1 + math.cos(math.pi * frac)) * 0.95 + 0.05)
        for g in opt.param_groups:
            g["lr"] = lr
        X, M = X.to(dev, non_blocking=True), M.to(dev, non_blocking=True)
        with torch.autocast(dev.type, enabled=dev.type == "cuda"):
            s, p, c, d = model(X, M, LIB.to(dev) if LIB.numel() else None)
        s, p, c, d = s.float(), p.float(), c.float(), d.float()
        loss = F.binary_cross_entropy_with_logits(s, ysc.to(dev))
        if w_pw:
            loss = loss + w_pw * F.binary_cross_entropy_with_logits(p, ypw.to(dev)) + w_cl * F.binary_cross_entropy_with_logits(c, ycl.to(dev))
        loss = loss + w_share * F.kl_div(F.log_softmax(d, -1), share.to(dev), reduction="batchmean")
        opt.zero_grad(set_to_none=True); scaler.scale(loss).backward(); scaler.unscale_(opt)
        nn.utils.clip_grad_norm_(model.parameters(), 1.0); scaler.step(opt); scaler.update()
        losses.append(loss.item()); step += 1
        done = time.time() - t0 > total_s or step >= a.max_steps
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
                            "cfg": {"n_lib": len(voc["sc"]) if a.variant == "lib_input" else 0}}, out / "best.pt")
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
