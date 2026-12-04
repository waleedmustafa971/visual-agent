"""Generate tests/fixtures/recordings/synthetic_click_drag.jsonl (landmarks only).

Scripted sequence: still open hand -> quick pinch (click) -> pinch-and-move
(drag) -> pointing around without pinching (must produce no presses).
Real recordings (press r in the agent) can be dropped next to it with an
`.expect.json` sidecar to become regression tests.
"""
import json
from pathlib import Path
import numpy as np

def hand(cx=0.5, cy=0.5, pinch=False):
    pts=np.zeros((21,3))
    pts[0]=[cx, cy+0.15, 0]
    for k,x in zip((5,9,13,17),(-0.04,-0.013,0.013,0.04)): pts[k]=[cx+x, cy, 0]
    pts[6]=[cx-0.04, cy-0.06, 0]; pts[8]=[cx-0.04, cy-0.14, 0]
    pts[10]=[cx-0.013, cy-0.03, 0]; pts[12]=[cx-0.013, cy+0.02, 0]
    pts[14]=[cx+0.013, cy-0.03, 0]; pts[16]=[cx+0.013, cy+0.02, 0]
    pts[18]=[cx+0.04, cy-0.03, 0];  pts[20]=[cx+0.04, cy+0.02, 0]
    pts[3]=[cx-0.08, cy+0.05, 0]; pts[4]=[cx-0.12, cy, 0]
    if pinch: pts[4]=pts[8]+[0.005,0,0]
    return pts

def main():
    seq=[]
    seq += [(0.5,0.5,False)]*15                                   # settle
    seq += [(0.5,0.5,True)]*5 + [(0.5,0.5,False)]*12               # quick click
    seq += [(0.5,0.5,True)]*4                                      # press...
    seq += [(0.5+0.01*i,0.5,True) for i in range(1,21)]            # ...drag right
    seq += [(0.7,0.5,False)]*12                                    # release
    seq += [(0.7-0.01*i,0.5+0.004*(i%7),False) for i in range(40)] # point around, no pinch
    seq += [None]*5                                                # hand leaves
    out=Path(__file__).parent/"recordings"/"synthetic_click_drag.jsonl"
    with out.open("w",encoding="utf-8") as fh:
        for i,s in enumerate(seq):
            lm=None if s is None else [[round(v,5) for v in p] for p in hand(*s)]
            fh.write(json.dumps({"t":round(i/30,4),"lm":lm,"world":None,"g":""},separators=(",",":"))+"\n")
    (out.with_suffix(".expect.json")).write_text(json.dumps({"presses":2,"drags":1,"motion":"relative"},indent=2))
    print("wrote", out, len(seq), "frames")

if __name__=="__main__": main()
