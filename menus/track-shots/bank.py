# bank of small renders all over a layout -> bank/<layout with _>.npz (features + cameras)
# --high: a second bank, <layout>_high.npz, also away from the road and up to 45 m above the ground: the area pictures were taken from there
import sys, os, re, glob, numpy as np
from track import *
import gpu, torch, timm
from fo2.poses import border_lines, centre_and_halfwidth, resample
OUT = W/'menupart/bank'; OUT.mkdir(exist_ok=True); BW, BH, BF = 256, 192, 150.0
_net = None
def embed(ims):
    global _net
    if _net is None: _net = timm.create_model('vit_large_patch16_dinov3.lvd1689m', pretrained=True, num_classes=0).to(gpu.DEV).eval()
    out = []; mean = torch.tensor([0.485,0.456,0.406]).to(gpu.DEV).view(1,3,1,1); std = torch.tensor([0.229,0.224,0.225]).to(gpu.DEV).view(1,3,1,1)
    with torch.no_grad(), torch.autocast('cuda', torch.bfloat16):
        for i in range(0, len(ims), 32):
            x = torch.from_numpy(np.stack(ims[i:i+32])).to(gpu.DEV).permute(0,3,1,2).float()/255; x = (x-mean)/std; t = _net.forward_features(x)[:, 5:].float()
            B, N, C = t.shape; g = t.transpose(1,2).reshape(B, C, BH//16, BW//16); e = torch.nn.functional.adaptive_avg_pool2d(g, (3,4)).flatten(1); e = torch.nn.functional.normalize(e, dim=1); out.append(e.half().cpu())
    return torch.cat(out).numpy()
def places(tr):
    """[(x, y ground, z, heading)]"""
    H = Heights(tr.ground); out = []; txt = None
    p = tr.d/'splines.ai'
    if p.exists() and tr.layout.split('/')[0] not in ('derby', 'stunt'):
        try:
            l, r = border_lines(p.read_text(errors='replace')); c, h = centre_and_halfwidth(l, r)
            for lane in (0.0, -0.8, 0.8):
                line = resample(c + lane*h, 12 if lane == 0 else 24); prev = None
                for i, q in enumerate(line):
                    d = line[(i+1) % len(line)] - line[i-1]; hs = H.at(q[0], q[2])
                    for y in (hs if len(hs) < 4 else hs[[0, 1, -1]]): out.append((q[0], y, q[2], np.arctan2(d[0], d[2])))
        except Exception as e: print('no line:', e)
    if not out:
        q = tr.ground.reshape(-1,3); lo, hi = np.percentile(q[:,[0,2]], 12, axis=0), np.percentile(q[:,[0,2]], 88, axis=0); st = max(12.0, np.sqrt(np.prod(hi-lo)/260))
        for x in np.arange(lo[0], hi[0], st):
            for z in np.arange(lo[1], hi[1], st):
                hs = H.at(x, z)
                if len(hs): out.append((x, hs[0], z, 0.0))
                if len(hs) > 1: out.append((x, hs[-1], z, 0.0))
    return out
def places_high(tr):
    H = Heights(tr.ground); q = tr.ground.reshape(-1,3); lo, hi = np.percentile(q[:,[0,2]], 2, axis=0), np.percentile(q[:,[0,2]], 98, axis=0); st = max(20.0, np.sqrt(np.prod(hi-lo)/900)); out = []
    for x in np.arange(lo[0], hi[0], st):
        for z in np.arange(lo[1], hi[1], st):
            hs = H.at(x, z)
            if len(hs): out.append((x, hs[-1], z, 0.0))
    return out
if __name__ == '__main__':
    high = '--high' in sys.argv; gpu.start(); tr = None
    for lay in [a for a in sys.argv[1:] if a[0] != '-']:
        gpu.tidy()
        o = OUT/(lay.replace('/','_')+('_high' if high else '')+'.npz')
        if o.exists(): continue
        if tr: tr.release()
        tr = Track(lay); pl = places_high(tr) if high else places(tr); cams, ims, embs = [], [], []; free = tr.layout.split('/')[0] in ('derby','stunt','arena')
        for x, y, z, a in pl:
            for h, pitch in ((5.0, 0.0), (15.0, -0.1), (40.0, -0.2)) if high else ((2.2, -0.05), (7.0, -0.22)) if not free else ((2.5, 0.0), (9.0, -0.2)):
                for k in range(8):
                    cams.append(look([x, y+h, z], a + k*np.pi/4, pitch)); ims.append(tr.render(cams[-1], BF, BW, BH, False))
            if len(ims) >= 2048: gpu.tidy(); embs.append(embed(ims)); ims = []
        if ims: embs.append(embed(ims))
        np.savez(o, cams=np.array(cams), emb=np.concatenate(embs)); print(lay, len(pl), 'places', len(cams), 'views', flush=True)
