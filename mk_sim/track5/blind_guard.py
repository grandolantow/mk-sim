"""Input receipts for staged JSON. Audit hooks belong in a dedicated child only."""
import hashlib
import json
from pathlib import Path
import sys
from mk_sim.v6.cost_model import FrozenParams

ROOT = Path(__file__).resolve().parents[4]
OUT = ROOT/"outputs/mk-sim-track5-20261212"
SEAL = "ba17e02185bce5d51aee93817f4e330fe9522ce8552b5d6c153edced8b99f76b"


def digest(data):
    return hashlib.sha256(data).hexdigest()


def seal(obj):
    return digest(json.dumps(obj, sort_keys=True, separators=(",",":"), allow_nan=False).encode())


def approved(path, manifest, receipts):
    key = str(Path(path).resolve())
    if key not in manifest["allowed_files"]:
        raise PermissionError(key)
    data = Path(key).read_bytes()
    if digest(data) != manifest["allowed_sha256"][key]:
        raise PermissionError("changed evidence")
    obj = json.loads(data)
    selected = {k:obj[k] for k in manifest["allowed_data_fields"][key]}
    receipts.append((key,digest(data),seal(selected)))
    return selected


def install_audit(manifest):
    allowed = frozenset(manifest["allowed_files"])
    def audit(event, args):
        if event == "open" and not isinstance(args[0],int):
            if args[1] not in ("r","rb") or str(Path(args[0]).resolve()) not in allowed:
                raise PermissionError(args[0])
    sys.addaudithook(audit)


def calibration():
    """Stage A adapter. Never pass the source file into a blind child process."""
    path = ROOT/"outputs/mk-sim-v6-archive-20261211/v6_sim_results_wave32/frozen_params.json"
    p = FrozenParams.from_payload(json.loads(path.read_bytes())["payload"])
    if p.sha256 != SEAL:
        raise ValueError("Wave seal")
    return FrozenParams(p.physical, {}, {k:v for k,v in p.anchors.items() if "k14" in k},
                        {k:p.provenance[k] for k in ("wake_per_lane_us","poll_us")}, p.boundary)


def staged_payload(mode):
    """Parent-side derivative for a future isolated construction run."""
    if mode not in ("RECONSTRUCTION","DAY0_TRANSFER"):
        raise ValueError(mode)
    p = calibration().payload()
    fields = ("value","is_pure_body","tile_count","measurement","l2_flushed")
    p["anchors"] = {k:{x:v[x] for x in fields} for k,v in p["anchors"].items()
                    if v.get("is_pure_body") and mode=="RECONSTRUCTION"}
    return {"mode":mode,"source_sha256":SEAL,"payload":p,"payload_sha256":seal(p)}
