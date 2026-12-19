import os, sys, traceback, ctypes
from pathlib import Path
base=Path(__file__).resolve().parent
os.environ['TCL_LIBRARY']=str(base/'tcl'/'tcl8.6')
os.environ['TK_LIBRARY']=str(base/'tcl'/'tk8.6')
sys.dont_write_bytecode=True
try:
    import merge
    merge.launch()
except Exception:
    ctypes.windll.user32.MessageBoxW(None,traceback.format_exc(),'TARPS startup error',16)
