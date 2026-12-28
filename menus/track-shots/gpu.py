# shares the card with the other jobs: starts only with enough free memory, keeps torch and OpenGL together under a limit
import os, subprocess, sys
DEV = 'cpu' if os.environ.get('MENU_INTEL') else 'cuda'
MIN_FREE, LIMIT, SHARE = 11000, 6500, 0.17        # MiB, MiB, part of the card for torch
def _smi(*a): return subprocess.run(['nvidia-smi', *a, '--format=csv,noheader,nounits'], capture_output=True, text=True, check=True).stdout.split('\n')
def free(): return int(_smi('--query-gpu=memory.free')[0])
def mine():
    """MiB of this process, OpenGL included"""
    return sum(int(l.split(',')[1]) for l in _smi('--query-compute-apps=pid,used_memory') if l.strip() and int(l.split(',')[0]) == os.getpid())
def start(need=MIN_FREE):
    if os.environ.get('MENU_INTEL'): return            # draws on the processor's own graphics, the card is not touched
    f = free()
    if f < need: print(f'only {f} MiB of GPU memory free, {need} needed: not started', flush=True); sys.exit(3)
    import torch; torch.cuda.set_per_process_memory_fraction(SHARE)
def tidy(drop=None):
    """after every picture; drop() frees the caches if the process has grown over the limit"""
    if os.environ.get('MENU_INTEL'): return 0
    import torch; torch.cuda.empty_cache(); m = mine()
    if m > LIMIT and drop: drop(); torch.cuda.empty_cache(); m = mine()
    if m > LIMIT: sys.exit(f'{m} MiB in use, limit {LIMIT}: stopped')
    return m
