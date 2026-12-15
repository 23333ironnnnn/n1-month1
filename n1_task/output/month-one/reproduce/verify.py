"""从项目根目录运行 python output/month-one/reproduce/verify.py --model。"""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import subprocess
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
OUT = ROOT / "output"
def check(ok, name):
    if not ok:
        raise ValueError(name)
def sha(file):
    h = hashlib.sha256()
    with file.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()
def load(path):
    return json.loads(path.read_text(encoding="utf8"))
def log(path):
    with path.open(encoding="utf8") as f:
        return list(csv.DictReader(f))
def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", action="store_true")
    args = p.parse_args()
    manifest = ROOT / "input/tinystories/manifest.json"
    data = load(manifest)
    for split, info in data["splits"].items():
        check(sha(manifest.parent/(split+".bin"))==info["sha256"],split)
    for rel, digest in load(OUT/"base/run.json")["source_hashes"].items():
        check(sha(HERE/"original"/rel)==digest,rel)
    check(load(ROOT/"configs/baseline.json")==load(OUT/"base/run.json")["config"],"config")
    for row in log(HERE.parent/"results/checkpoints.csv"):
        d=OUT/row["folder"]
        logs=log(d/"metrics.csv")
        ev=[r for r in logs if r["val_loss"]]
        check(load(d/"run.json")["data_manifest"]==data,d.name+" dataset")
        check([int(r["step"]) for r in logs]==list(range(2001)),d.name)
        check(len(ev)==21 and ev[-1]["tokens_seen"]=="4096000",d.name)
        best=min(ev,key=lambda r:float(r["val_loss"]))
        check(best["step"]==row["best_eval_step"] and ev[-1]["val_loss"]==row["val_loss"],d.name)
        if args.model:
            import torch
            torch.set_num_threads(4)
            def weights(path):
                return torch.load(path,map_location="cpu",weights_only=True)
            obj=weights(d/"last.pt")
            meta=load(d/"run.json")
            check(obj["config"]==meta["config"] and obj["step"]==2000 and obj['tokens_seen']==4096000,d.name)
            check(obj["source_hashes"]==meta["source_hashes"] and obj["data_manifest"]==data,d.name)
            check("optimizer" in obj,"optimizer")
            if (d/"best.pt").is_file():
                inf=weights(d/"best.pt")
                check(str(inf["step"])==best["step"] and inf["model"].keys()==obj["model"].keys(),d.name)
                for k,v in inf["model"].items():
                    check(torch.equal(v,obj["model"][k]), k)
                del inf
            del obj
        print(d.name, "step 2000 val loss",row["val_loss"],"best evaluation",best["step"])
    if args.model:
        out=subprocess.check_output([sys.executable,"-B","-X","utf8",str(ROOT/"generate.py")])
        print("CPU generation:",out.decode().rstrip())
        print("Matches sample:",out.decode().rstrip()==(OUT/"base/sample.txt").read_text(encoding="utf-8").rstrip())
        check(weights(OUT/"smoke-20/inference.pt")["step"]==20,"smoke")
    print("OK")

if __name__=="__main__":
    main()
