import runpy,sys
from pathlib import Path
sys.dont_write_bytecode=True; sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'tools')); sys.path.insert(0,str(Path(__file__).resolve().parent))
import build_driver; build_driver.main()
