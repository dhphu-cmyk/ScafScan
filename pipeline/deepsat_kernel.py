"""Kaggle kernel that runs the released DeepSAT weights (one weight file, loaded with tf_keras) on the 128 x 128 HSQC images of
the co-isolated and multi-scaffold mixtures and on the DeepSAT test spectra (positive control)."""
import os
os.environ["TF_USE_LEGACY_KERAS"] = "1"
import base64, gzip, hashlib, io, json, subprocess, sys, time, zipfile, urllib.request, atexit
import importlib.metadata as im
import numpy as np

T0 = time.time()
OUT = "/kaggle/working"
PICK = []


def log(*a):
    s = " ".join(str(x) for x in a)
    print(f"[{time.time() - T0:7.1f}s] {s}", flush=True)
    PICK.append(s)


SHA = "e50336bc1574a966c2c7831110cfc99b0e8401a3"
RAW = f"https://raw.githubusercontent.com/mwang87/DeepSAT/{SHA}/"
URL_ZIP = "https://www.dropbox.com/sh/ndtdcs212h7gvwn/AACswt63ScOxrWN6auK3V-Cca?dl=1"
REMOVE, CHANNELS = "__DROP__", "__CHANNEL__"
FILE = {("020321", "1ch"): "(020321)SMART3_v3_1ch_multitask_final.hdf5", ("020321", "2ch"): "(020321)SMART3_v3_2ch_multitask_final.hdf5",
       ("052621", "1ch"): "(052621)SMART3_v3_1ch_final.hdf5", ("052621", "2ch"): "(052621)SMART3_v3_2ch_final.hdf5"}[(REMOVE, CHANNELS)]
INPUT = json.loads(gzip.decompress(base64.b64decode("__INPUTS_B64__")).decode("utf-8"))
RES = {"sha": SHA, "drop": REMOVE, "channel": CHANNELS, "log": PICK}
atexit.register(lambda: json.dump(RES, open(f"{OUT}/deepsat_res_lib_{REMOVE}_{CHANNELS}.json", "w", encoding="utf-8"), ensure_ascii=False))

tfv = im.version("tensorflow")
mm = ".".join(tfv.split(".")[:2])
try:
    tkv = im.version("tf_keras")
except im.PackageNotFoundError:
    tkv = None
log("tensorflow", tfv, "tf_keras available", tkv)
if tkv is None or not tkv.startswith(mm + "."):
    r = subprocess.run([sys.executable, "-m", "pip", "install", "-q", f"tf_keras~={mm}.0"], capture_output=True, text=True)
    log("pip tf_keras", mm, r.returncode, r.stderr[-300:])
    if r.returncode != 0:
        r = subprocess.run([sys.executable, "-m", "pip", "install", "-q", "tf_keras"], capture_output=True, text=True)
        log("pip tf_keras unpinned", r.returncode, r.stderr[-300:])
import tensorflow as tf
import tf_keras
import h5py
RES["tensorflow"], RES["tf_keras"] = tf.__version__, tf_keras.__version__
log("loaded with tf_keras", tf_keras.__version__, "tf", tf.__version__, "tf.keras is", tf.keras.__name__)

zp, p = "/tmp/models.zip", "/tmp/m.hdf5"
r = subprocess.run(["wget", "-q", "-O", zp, URL_ZIP])
log("wget rc", r.returncode, "size", os.path.getsize(zp))
with zipfile.ZipFile(zp) as z:
    name = [i.filename for i in z.infolist() if i.filename.split("/")[-1] == FILE][0]
    with z.open(name) as src, open(p, "wb") as dst:
        while True:
            b = src.read(1 << 22)
            if not b:
                break
            dst.write(b)
os.remove(zp)
h = hashlib.md5()
with open(p, "rb") as f:
    for b in iter(lambda: f.read(1 << 20), b""):
        h.update(b)
RES["md5_weights"] = h.hexdigest()
log("weights", FILE, RES["md5_weights"])

urllib.request.urlretrieve(RAW + "Classifier/superclass.json", "/tmp/superclass.json")
IDX = json.load(open("/tmp/superclass.json", encoding="utf-8"))
NAMES = [None] * len(IDX)
for t, i in IDX.items():
    NAMES[i] = t
RES["class_names"] = NAMES
scale = 128


def img(peaks, channel):
    pk = np.array(peaks, dtype=float).reshape(-1, 3)
    a = (pk[:, 0] * scale // 12).astype(int)
    b = (pk[:, 1] * scale // 240).astype(int)
    t = pk[:, 2]
    ok = (a >= 0) & (a < scale) & (b >= 0) & (b < scale)
    if channel == 2:
        losses = np.zeros((scale, scale, 2), np.float32)
        m0 = ok & (t > 0); m1 = ok & (t < 0)
        losses[b[m0], scale - a[m0] - 1, 0] = 1
        losses[b[m1], scale - a[m1] - 1, 1] = 1
    else:
        losses = np.zeros((scale, scale, 1), np.float32)
        losses[b[ok], scale - a[ok] - 1, 0] = 1
    losses[:, 0, :] = 1
    losses[:, 127, :] = 1
    losses[0, :, :] = 1
    losses[127, :, :] = 1
    return losses


def predict(m, peak_lists, variant):
    cls_name, gly = [], []
    for s in range(0, len(peak_lists), 256):
        X = np.stack([img(q, variant) for q in peak_lists[s:s + 256]])
        out = m.predict(X, verbose=0)
        if isinstance(out, dict):
            out = list(out.values())
        if not isinstance(out, (list, tuple)):
            out = [out]
        oc = [o for o in out if o.shape[1] == len(NAMES)][0]
        og = [o for o in out if o.shape[1] == 2]
        cls_name.append(oc)
        gly.append(og[0][:, 1] if og else np.full(len(oc), np.nan))
    return np.concatenate(cls_name), np.concatenate(gly)


def check_weights(m, p):
    with h5py.File(p, "r") as f:
        comp_info = {k: (v.decode() if isinstance(v, bytes) else str(v))[:1500] for k, v in f.attrs.items() if k != "model_config"}
        g = f["model_weights"] if "model_weights" in f else f
        n_classes = n_networks = n_other = 0
        offset, error = 0.0, []
        for L in m.layers:
            w = L.get_weights()
            if not w:
                continue
            if L.name not in g:
                error.append(f"{L.name}:no_has"); continue
            w_name = [x.decode() if isinstance(x, bytes) else str(x) for x in g[L.name].attrs.get("weight_names", [])]
            if len(w_name) != len(w):
                error.append(f"{L.name}:n_arrays {len(w_name)}/{len(w)}"); continue
            for n, b in zip(w_name, w):
                a = np.asarray(g[L.name][n])
                if a.shape != b.shape:
                    error.append(f"{L.name}:size {a.shape}/{b.shape}"); continue
                if not np.array_equal(a, b):
                    n_other += 1
                    offset = max(offset, float(np.max(np.abs(a - b))))
                n_networks += 1
            n_classes += 1
    return {"attributes_h5": comp_info, "n_classes": n_classes, "n_networks": n_networks, "n_networks_other": n_other, "offset_max": offset,
            "error": error[:30], "n_error": len(error)}


urllib.request.urlretrieve(RAW + "Test_set/Testset.zip", "/tmp/Testset.zip")
urllib.request.urlretrieve(RAW + "Test_set/Test_set_meta.csv", "/tmp/meta.csv")
import pandas as pd
meta = pd.read_csv("/tmp/meta.csv")
pk_test, label_vectors = [], []
with zipfile.ZipFile("/tmp/Testset.zip") as z:
    z_name = {n.split("/")[-1]: n for n in z.namelist()}
    for _, rr in meta.iterrows():
        q = pd.read_csv(io.BytesIO(z.read(z_name[rr["File_name"]]))).dropna()
        pk_test.append(np.stack([q["1H"].values, q["13C"].values, q["Intensity"].values], 1).tolist())
        label_vectors.append(IDX[rr["Superclass"]])

m = tf_keras.models.load_model(p, compile=False)
RES["outputs"] = [str(o.shape) for o in m.outputs]
RES["check_weights"] = check_weights(m, p)
log("weight check", json.dumps({k: v for k, v in RES["check_weights"].items() if k != "attributes_h5"}))
log("h5 keras_version", RES["check_weights"]["attributes_h5"].get("keras_version"), "backend", RES["check_weights"]["attributes_h5"].get("backend"))
variant = 2 if CHANNELS == "2ch" else 1
P, _ = predict(m, pk_test, variant)
top1 = P.argmax(1)
top3 = np.argsort(-P, 1)[:, :3]
acc = float(np.mean(top1 == np.array(label_vectors)))
RES["control"] = {"n": len(label_vectors), "label_vectors": label_vectors, "acc": round(acc, 4), "top1": top1.tolist(), "top3_cls": top3.tolist(),
                   "top3": round(float(np.mean([label_vectors[j] in top3[j] for j in range(len(label_vectors))])), 4), "load_method": "tf_keras"}
log("control", REMOVE, CHANNELS, acc)
RES["predict"] = {}
for removed2, d in INPUT.items():
    ids = sorted(d)
    P_cls, G2 = predict(m, [d[i] for i in ids], variant)
    RES["predict"][removed2] = {i: {"cls_name": [round(float(v), 7) for v in P_cls[j]], "glycoside": round(float(G2[j]), 5)} for j, i in enumerate(ids)}
    log(removed2, "done")
RES["seconds"] = round(time.time() - T0, 1)
log("DONE")
