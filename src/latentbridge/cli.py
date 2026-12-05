import argparse
import json
from pathlib import Path
from .experiment import run


def main():
    p=argparse.ArgumentParser(description='LatentBridge research lab')
    p.add_argument('--seed',type=int,default=42)
    p.add_argument('--dim',type=int,default=64)
    p.add_argument('--rows',type=int,default=256)
    p.add_argument('--output',type=Path)
    p.add_argument('--upstream',action='store_true',help='Execute actual optional SEMQ and PMTP (noncommercial research only)')
    args=p.parse_args()
    result=json.dumps(run(args.seed,args.dim,args.rows,args.upstream),indent=2,allow_nan=False)
    if args.output:
        args.output.parent.mkdir(parents=True,exist_ok=True)
        args.output.write_text(result+'\n',encoding='utf-8')
    else:
        print(result)

if __name__=='__main__':
    main()
