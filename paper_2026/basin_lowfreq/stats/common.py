from pathlib import Path
import os,sys
HERE=Path(__file__).resolve().parent
DATA=Path(os.environ.get('BASIN_INPUTS',str(HERE/'inputs'))).resolve()
OUT=Path(os.environ.get('BASIN_OUTPUT',str(HERE/'results'))).resolve()

for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[k]='1'
sys.dont_write_bytecode=True
import json,hashlib,numpy as np,pandas as pd
def sha(p):
 with open(p,'rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
