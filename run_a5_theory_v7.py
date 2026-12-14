"""Generate only the two Track 1 v7 deliverables."""
import hashlib
import json

from mk_sim.a5_theory_v7.certificate import OUT, REPORT, build_certificate
from mk_sim.a5_theory_v7.evidence import encode
from mk_sim.a5_theory_v7.report import render


def main():
    cert = build_certificate()
    payload = (json.dumps(cert, default=encode, ensure_ascii=False, indent=2,
                          sort_keys=True, allow_nan=False)+"\n").encode("utf8")
    sha = hashlib.sha256(payload).hexdigest()
    document = render(cert, sha).encode("utf8")
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_bytes(payload)
    REPORT.write_bytes(document)
    print(f"{OUT}\nSHA256 {sha}\n{REPORT}")
    print("P9-B", cert["p9b"]["tiers"]["A_ABI"]["lower_ms"], "ms", cert["p9b"]["conditional_comparison"]["status"])


if __name__ == "__main__":
    main()
