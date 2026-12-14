"""Start this script with -I -S -B. Install the audit hook before project imports."""
import json
from pathlib import Path
import sys


def main():
    root = Path(__file__).resolve().parents[2]
    sys.path.insert(0,str(root))
    negative = sys.argv[1:]==["--negative-test"]
    manifest = {"allowed_files":[]} if negative else json.load(sys.stdin)
    allowed = set(manifest["allowed_files"])
    code = {root/"mk_sim"/(folder+".py") for folder in (
        "__init__", "bounds","schema","v6/__init__", "v6/engine","v6/ir","v6/evidence","v6/work",
        "v6/cost_model","v6/families","v6/routing","track5/__init__","track5/ir",
        "track5/blind_guard","track5/blind","track5/backend","track5/blocks","track5/compiler",
        "track5/memory","track5/catalog","track5/fitter","track5/benchmark","track5/risk",
        "track5/optimizers","track5/rich","track5/micro")}
    stdlib = Path(sys.base_prefix).resolve()/"Lib"
    opened,denied,modules = [],[],set()
    def audit(event,args):
        if event!="open" or isinstance(args[0],int):
            return
        p = Path(args[0]).resolve()
        if args[1] in ("r","rb"):
            if p in code or (p.is_relative_to(stdlib) and "site-packages" not in p.parts
                             and p.suffix in (".py",".pyc",".pyd")):
                modules.add(p.name)
                return
            # importlib probes the bytecode cache before reading the approved source.
            if p.suffix==".pyc" and p.parent.parent/(p.name.split(".")[0]+".py") in code:
                raise FileNotFoundError(str(p))
            if str(p) in allowed and p.suffix==".json":
                opened.append(str(p))
                return
        denied.append(str(p))
        raise PermissionError(p)
    sys.addaudithook(audit)
    if negative:
        for item in ("reference.plan","owners.json","counter.json","queue_offsets.json"):
            try:
                (root/item).read_bytes()
            except PermissionError:
                continue
            raise AssertionError("unexpected access")
        if len(denied)!=4 or opened:
            raise AssertionError("negative read audit")
        return
    from mk_sim.track5.blind import build
    result = build(manifest)
    if denied or sorted(opened)!=sorted(allowed):
        raise RuntimeError("unexpected construction IO")
    result["read_audit"].update(approved_opens=opened,denied=denied,modules=sorted(modules),
                                forbidden_reads=0,isolated=sys.flags.isolated,no_site=sys.flags.no_site)
    json.dump(result,sys.stdout,allow_nan=False,sort_keys=True)


if __name__=="__main__":
    main()
