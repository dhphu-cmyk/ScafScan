"""Verify the released weights against models/scafscan_locked.json.

python verify_weights.py
  checks the MD5 of every weight file and the MD5 of its tensor content (shape, dtype and bytes of every tensor, in state-dict
  order). The tensor-content MD5 equals that of the checkpoint locked before the locked test set was opened (whose file MD5 is
  listed as md5_of_locked_checkpoint); the released files differ from the locked files only in their metadata keys.
"""
import hashlib
import json
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent


def tensor_md5(state_dict):
    h = hashlib.md5()
    for t in state_dict.values():
        t = t.detach().cpu().contiguous()
        h.update(str(tuple(t.shape)).encode()); h.update(str(t.dtype).encode()); h.update(t.numpy().tobytes())
    return h.hexdigest()


def main():
    models = ROOT / "models"
    lock = json.load(open(models / "scafscan_locked.json", encoding="utf-8"))
    ok = True
    for role, info in lock["networks"].items():
        p = models / info["file"]
        f_md5 = hashlib.md5(p.read_bytes()).hexdigest()
        t_md5 = tensor_md5(torch.load(p, map_location="cpu", weights_only=True)["model"])
        good = f_md5 == info["md5"] and t_md5 == info["tensor_content_md5"]
        ok &= good
        print(f"{role}: file MD5 {'OK' if f_md5 == info['md5'] else 'MISMATCH'}, tensor-content MD5 "
              f"{'OK' if t_md5 == info['tensor_content_md5'] else 'MISMATCH'} ({t_md5})")
    print("weights verified" if ok else "verification FAILED")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
