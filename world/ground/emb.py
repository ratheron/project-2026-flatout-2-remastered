# text embeddings of SeedVR2: read the raw tensor bytes out of the .pt zip (no unpickling) and save as safetensors
import zipfile, pickletools, numpy as np, torch
from safetensors.torch import save_file
for n in ("pos_emb", "neg_emb"):
    z = zipfile.ZipFile(f"seedvr2/{n}.pt")
    pk = [x for x in z.namelist() if x.endswith("data.pkl")][0]
    ops = [(o.name, a) for o, a, _ in pickletools.genops(z.read(pk))]
    st = [a for o, a in ops if o == "GLOBAL" or (o.startswith("SHORT_BINUNICODE") or o == "BINUNICODE")]
    ints = [a for o, a in ops if o in ("BININT", "BININT1", "BININT2")]
    dat = [x for x in z.namelist() if "/data/" in x]
    raw = z.read(dat[0]); print(n, st, ints, dat, len(raw))
    dt = {"HalfStorage": torch.float16, "FloatStorage": torch.float32, "BFloat16Storage": torch.bfloat16}[[s.split()[-1] for s in st if "Storage" in s][0]]
    el = 4 if dt == torch.float32 else 2; count = len(raw) // el
    t = torch.frombuffer(bytearray(raw), dtype=dt); w = 5120; assert count % w == 0
    t = t.reshape(count // w, w).clone(); print(t.shape, t.dtype, float(t.float().std()))
    save_file({"emb": t}, f"seedvr2/{n}.safetensors")
