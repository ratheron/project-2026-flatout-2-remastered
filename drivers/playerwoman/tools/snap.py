"""the finished head before the nose and the clothes, kept on the lab: driver.py fast='nose' starts there (no clothes), for tests of the last steps. A full build writes it anew"""
import pickle,types,importlib
class Out(pickle.Pickler):
    def persistent_id(self,o): return ('module',o.__name__) if isinstance(o,types.ModuleType) else None
class In(pickle.Unpickler):
    def persistent_load(self,i): return importlib.import_module(i[1])
class Null:
    def write(self,b): return memoryview(b).nbytes
def part(o):
    """the object without the attributes that cannot be kept (functions made inside of functions)"""
    import copy; c=copy.copy(o)
    for k,v in list(vars(o).items()):
        try: Out(Null(),protocol=5).dump(v)
        except Exception as e: delattr(c,k); print('snapshot without',k,repr(e)[:120])
    return c
def save(f,*o):
    try:
        o=[part(x) for x in o]
        with open(f,'wb') as h: Out(h,protocol=5).dump(o)
        print('snapshot',round(f.stat().st_size/1e6),'MB')
    except Exception as e: print('no snapshot:',repr(e)[:200]); f.unlink(missing_ok=True)
def load(f):
    with open(f,'rb') as h: return In(h).load()
