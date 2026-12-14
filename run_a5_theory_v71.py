"""Generate the two Track 1 v7.1 deliverables (JSON certificate and Markdown report)."""
import hashlib
import json

from mk_sim.a5_theory_v7.evidence import encode
from mk_sim.a5_theory_v7.v71 import OUT, REPORT, build_certificate_v71, render_v71


def main():
    cert = build_certificate_v71()
    payload = (
        json.dumps(
            cert,
            default=encode,
            ensure_ascii=False,
            indent=2,
            sort_keys=True,
            allow_nan=False,
        )
        + "\n"
    ).encode("utf8")
    sha = hashlib.sha256(payload).hexdigest()
    document = render_v71(cert, sha).encode("utf8")
    OUT.parent.mkdir(parents=True, exist_ok=True)
    REPORT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_bytes(payload)
    REPORT.write_bytes(document)
    inst = cert["p9b"]["p9b_instance"]
    cw = inst["trial1_unprofiled"]["summary_cold_weights"]
    fc = inst["trial1_unprofiled"]["summary_full_cold_read"]
    print(f"{OUT}\nSHA256 {sha}\n{REPORT}")
    print(
        f"P9-B v7.1 {inst['status']} / {cw['status']} | "
        f"cold_w median L={float(cw['median_L_ms']):.9f} ms (<= {float(cw['ratio_of_medians_ceil_2dp']):.2f}x) | "
        f"full_cold median L={float(fc['median_L_ms']):.9f} ms (<= {float(fc['ratio_of_medians_ceil_2dp']):.2f}x)"
    )


if __name__ == "__main__":
    main()
