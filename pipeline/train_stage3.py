"""Stage 3: continues training of the four stage-2 networks on mixtures of the deviation-aware simulator."""
import inputs
inputs.install()
import argparse, json, math, time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from train_stage2 import Store, encode_peaks_gpu, augment
from train_stage1 import NF, ScafScanNet, prepare_set, predict
from evaluation_utils import auprc, label_matrix, vocabulary
from simulator import ComponentStore


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", default="main"); ap.add_argument("--seed", type=int, default=0); ap.add_argument("--shard", required=True)
    ap.add_argument("--init", required=True); ap.add_argument("--max_steps", type=int, required=True); ap.add_argument("--r", required=True)
    ap.add_argument("--hours", type=float, default=1.35); ap.add_argument("--out", required=True); ap.add_argument("--bs", type=int, default=256)
    ap.add_argument("--lr", type=float, default=1e-4); ap.add_argument("--warmup", type=int, default=200)
    ap.add_argument("--eval_every", type=int, default=1000); ap.add_argument("--small", action="store_true")
    a = ap.parse_args()
    torch.manual_seed(a.seed + 1000); rng = np.random.default_rng(a.seed + 1000)
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    g = torch.Generator(device=dev); g.manual_seed(a.seed + 1000)
    voc = vocabulary(); t0 = time.time(); log = open(out / "log.jsonl", "a", encoding="utf-8")

    def write_log(**k):
        k["t"] = round(time.time() - t0, 1); log.write(json.dumps(k, ensure_ascii=False) + "\n"); log.flush(); print(k, flush=True)

    store = Store(a.shard)
    write_log(event="start", variant=a.variant, seed=a.seed, n_mixtures=store.n, init=a.init, max_steps=a.max_steps, lr=a.lr,
        gpu=torch.cuda.get_device_name(0) if dev.type == "cuda" else None)
    library = None
    if a.variant == "lib_input":
        from simulator_deviation import MeasuredStore, library_scafscan
        library = library_scafscan(ComponentStore.from_store("train"), MeasuredStore.from_reference(a.r), voc["sc"])
    set_ = {}
    for name in ["sim_val_deviation", "sim_val", "dev"]:
        ds, xs, lib = prepare_set(name, "main", voc, library)
        if a.small:
            ds, xs, lib = ds[:300], xs[:300], lib[:300]
        set_[name] = (label_matrix(ds, voc["sc"]), xs, lib)
    write_log(event="load_set_done")
    n_lib = len(voc["sc"]) if a.variant == "lib_input" else 0
    model = ScafScanNet(len(voc["sc"]), len(voc["pw"]), len(voc["cl"]), n_lib).to(dev)
    ck0 = torch.load(a.init, map_location=dev, weights_only=False)
    assert ck0.get("variant") == a.variant and ck0.get("vocabulary") == voc, "stage-2 best.pt does not match the variant or vocabulary"
    model.load_state_dict(ck0["model"])
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=0.01)
    scaler = torch.amp.GradScaler(enabled=dev.type == "cuda")
    f = ((2.0 ** torch.arange(NF, device=dev)) * math.pi)
    total = a.hours * 3600; step, best, losses = 0, -1.0, []

    def evaluate():
        res = {}
        for name, (Y, xs, lib) in set_.items():
            S = predict(model, xs, lib, dev)[0]
            v = auprc(Y, S, voc["sc"], min_positive=10 if name == "dev" else 20)
            res[name] = round(float(np.mean(list(v.values()))), 4) if v else None
        return res

    res0 = evaluate(); write_log(event="eval_initial_stage2", step=0, **res0)
    best = res0["sim_val_deviation"]
    torch.save({"model": model.state_dict(), "variant": a.variant, "seed": a.seed, "step": 0, "sim_val_deviation": best, "vocabulary": voc,
                "cfg": {"n_lib": n_lib}, "init": a.init}, out / "best.pt")
    while True:
        idx = rng.integers(0, store.n, a.bs)
        X, M, solv, LIB, ysc, ypw, ycl, share = [t.to(dev, non_blocking=True) for t in store.batch(idx)]
        X, M = augment(X, M, g)
        frac = min(1.0, max((time.time() - t0) / total, step / a.max_steps))
        lr = a.lr * min(1.0, (step + 1) / a.warmup) * (0.5 * (1 + math.cos(math.pi * frac)) * 0.95 + 0.05)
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
            res = evaluate()
            write_log(event="eval", step=step, losses=round(float(np.mean(losses[-a.eval_every:])), 4), lr=round(lr, 7), **res)
            if res["sim_val_deviation"] is not None and res["sim_val_deviation"] > best:
                best = res["sim_val_deviation"]
                torch.save({"model": model.state_dict(), "variant": a.variant, "seed": a.seed, "step": step, "sim_val_deviation": best, "vocabulary": voc,
                            "cfg": {"n_lib": n_lib}, "init": a.init}, out / "best.pt")
        if done:
            break
    ck = torch.load(out / "best.pt", map_location=dev, weights_only=False); model.load_state_dict(ck["model"])
    saved = {}
    for name, (Y, xs, lib) in set_.items():
        s, p, c = predict(model, xs, lib, dev)
        saved[f"{name}_sc"], saved[f"{name}_pw"], saved[f"{name}_cl"] = s, p, c
    np.savez_compressed(out / "logit_best.npz", **saved)
    write_log(event="done", step=step, best_sim_val_deviation=best, best_step=ck["step"])


if __name__ == "__main__":
    main()
