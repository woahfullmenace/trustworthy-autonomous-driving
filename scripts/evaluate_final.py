"""Freeze validation-checked settings, then evaluate the untouched test split."""
import argparse
import os
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1]
os.environ['CUBLAS_WORKSPACE_CONFIG']=':4096:8'
sys.path.insert(0,str(ROOT))
import torch
from scripts.train_concepts import seed_everything
from src.final_evaluation import freeze, run_test

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('phase',choices=['freeze','test'])
    parser.add_argument('--run-dir',default='outputs/final_evaluation/pilot_v1')
    args=parser.parse_args()
    if not torch.cuda.is_available():
        parser.error('CUDA required; no silent CPU fallback')
    seed_everything(42); torch.set_num_threads(4)
    if args.phase=='freeze':
        freeze(ROOT)
    else:
        run_test(ROOT,args.run_dir)
