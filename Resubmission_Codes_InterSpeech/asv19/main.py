# nohup python3 main.py lfcc mfcc imfcc cqcc newscale > log.txt 2>&1 &
import sys
from features import FEATS
from pipeline import run

if __name__ == "__main__":
    kinds = sys.argv[1:] or ["lfcc", "mfcc", "imfcc", "cqcc", "newscale"]
    bad = [k for k in kinds if k not in FEATS]
    if bad: sys.exit(f"unknown feature(s) {bad}; available: {list(FEATS)}")
    print(f"{'System':<14}{'Dev min t-DCF':>15}{'Dev EER(%)':>12}{'Eval min t-DCF':>16}{'Eval EER(%)':>13}")
    for k in kinds:
        r = run(k)
        print(f"{k.upper()+'-GMM':<14}{r['dev'][0]:>15.4f}{r['dev'][1]:>12.2f}{r['eval'][0]:>16.4f}{r['eval'][1]:>13.2f}")