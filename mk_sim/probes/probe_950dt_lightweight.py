"""One visible physical 950DT card (0), no model, service or distributed runtime."""
import argparse
import ctypes
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time

if __package__:
    from . import probe_schema as schema
else:  # Executed by the isolated supervisor, independent of v5_sim.physics.
    import probe_schema as schema

START = time.monotonic()
CACHE_KEYS = ("HOME", "TMPDIR", "TMP", "TEMP", "XDG_CACHE_HOME", "ASCEND_CACHE_PATH",
              "ASCEND_PROCESS_LOG_PATH", "ASCEND_WORK_PATH", "ACL_OP_COMPILER_CACHE_DIR",
              "TORCH_EXTENSIONS_DIR", "TRITON_CACHE_DIR", "PYTHONPYCACHEPREFIX", "TORCH_HOME")


def _header(dtype):
    return dict(schema_version=schema.SCHEMA, soc="950DT", device="npu:0",
                pool_bytes=schema.POOL_BYTES, p1=[], p3={},
                p2=dict(shape=[32, 4096, 8192], banks=8 if dtype == "bf16" else 16, dtype=dtype),
                p4=dict(k1=schema.K1, k2=schema.K2),
                protocol="read_only_ring/ABBA", parameter_sources={
                    "cold_bw_tbs": "P1 large-segment effective reduction read",
                    "c_eff_l2_ratio": "P2 paired cold/same, minimum 1",
                    "t_issue_us": "P4 tiny-op proxy, not S0 tile ticks",
                    "t_graph_floor_ms": "P4 wall intercept proxy, no counters",
                    "kappa_route": "prior only, no collective"})


def _abba(run_a, run_b):
    """Two matched leg means per block. Each leg returns one or more times."""
    a, b = [], []
    for _ in range(schema.REPS):
        a1, b1, b2, a2 = run_a(), run_b(), run_b(), run_a()
        for group, left, right in ((a, a1, a2), (b, b1, b2)):
            group.append([(x + y) / 2 for x, y in zip(left, right)])
    return list(zip(*a)), list(zip(*b))


def dry_run(dtype="bf16"):
    """Deterministic plumbing fixture, never a hardware measurement."""
    p = _header(dtype)
    p.update(mode="dry_run", measured=False, runtime="synthetic", elapsed_s=1.,
             peak_bytes=schema.POOL_BYTES, golden=False, physical_id=None, visible_count=0)
    for size in schema.SIZES:
        for strip in schema.STRIPS:
            us = schema.POOL_BYTES / (3e6 * size / (size + 2))
            p["p1"].append(dict(size_mib=size, strip_kib=strip, ring_us=[us] * schema.REPS))
    p["p2"].update(same_us=[16.] * schema.REPS, rotating_us=[24.] * schema.REPS)
    p["p3"] = {str(m): [20. + m / 8] * schema.REPS for m in schema.ROWS}
    p["p4"].update(short_us=[10.] * schema.REPS, long_us=[22.] * schema.REPS,
                   short_wall_us=[20.] * schema.REPS, long_wall_us=[32.] * schema.REPS,
                   sync_us=[2.] * schema.REPS)
    return schema.finalize_probe(p)


def _guard(env):
    if env.get("ASCEND_RT_VISIBLE_DEVICES", "0") != "0" or env.get("ASCEND_VISIBLE_DEVICES", "0") != "0":
        raise RuntimeError("refusing conflicting physical device visibility")
    if any(k in env for k in ("RANK", "LOCAL_RANK", "RANK_TABLE_FILE", "WORLD_SIZE", "RANK_SIZE")):
        raise RuntimeError("distributed environment refused")


def _environment(root):
    _guard(os.environ)
    env = dict(os.environ, ASCEND_RT_VISIBLE_DEVICES="0", PYTHONDONTWRITEBYTECODE="1")
    for key in CACHE_KEYS:
        directory = root / key.lower()
        directory.mkdir(mode=0o700)
        env[key] = str(directory)
    return env


def _device(torch):
    npu = torch.npu
    if npu.device_count() != 1:
        raise RuntimeError("require exactly one visible NPU")
    npu.init()
    physical = ctypes.c_int(-1)
    acl = ctypes.CDLL("libascendcl.so")
    rc = acl.aclrtGetPhyDevIdByLogicDevId(0, ctypes.byref(physical))
    if rc or physical.value != 0:
        raise RuntimeError("cannot verify logical 0 -> physical 0")
    props = npu.get_device_properties(0)
    if "950DT" not in props.name.upper().replace(" ", "").replace("-", ""):
        raise RuntimeError(f"unexpected device: {props.name}")
    npu.set_device(0)
    return npu


def _start_budget(npu):
    free_before, total = npu.mem_get_info(0)
    if free_before < 2_000_000_000:
        raise RuntimeError("card 0 requires at least 2 GB free")
    # Leave room for allocations outside the torch allocator. Resident system
    # memory is already accounted for in free_before.
    npu.set_per_process_memory_fraction((schema.MAX_BYTES - (256 << 20)) / total, 0)
    return total - free_before


def _peak_bytes(npu, initial_used, previous_peak):
    free, total = npu.mem_get_info(0)
    peak = max(previous_peak, total - free - initial_used, npu.max_memory_reserved(0))
    if peak >= schema.MAX_BYTES:
        raise RuntimeError("incremental card-0 HBM budget exceeded")
    return peak


def _silicon(dtype):
    # Only called in the supervised child with caches already redirected.
    import torch
    import torch_npu

    npu = _device(torch)
    p = _header(dtype)
    p.update(mode="silicon", measured=True, physical_id=0, visible_count=1,
             runtime=dict(torch=str(torch.__version__), torch_npu=str(torch_npu.__version__)))
    initial = _start_budget(npu)
    peak = 0

    def check():
        nonlocal peak
        peak = _peak_bytes(npu, initial, peak)
        if time.monotonic() - START >= 51:
            raise RuntimeError("resource budget exceeded")

    stream = npu.Stream()
    start, stop = (npu.Event(enable_timing=True) for _ in range(2))

    def capture(body):
        # Warm the allocator and operator binaries outside all timed intervals.
        for _ in range(3):
            body()
        stream.synchronize()
        graph = npu.NPUGraph()
        graph.capture_begin()
        body()
        graph.capture_end()
        graph.replay()
        stream.synchronize()
        check()
        return graph

    def timed(graph, prime=False):
        if prime:
            graph.replay()
            stream.synchronize()
        t0 = time.perf_counter_ns()
        start.record()
        graph.replay()
        stop.record()
        stop.synchronize()
        wall = (time.perf_counter_ns() - t0) / 1000.
        return start.elapsed_time(stop) * 1000., wall

    with torch.inference_mode(), npu.stream(stream):
        pool = torch.empty(schema.POOL_BYTES // 2, device="npu:0", dtype=torch.bfloat16)
        for i, segment in enumerate(pool.chunk(64)):
            segment.fill_(i + 1)
        stream.synchronize()
        check()

        # P1. No eviction writes. Only tiny reduction outputs outside the ring.
        for size in schema.SIZES:
            for strip in schema.STRIPS:
                chunks = [x.view(-1, strip * 512) for x in pool.split(size << 19)]
                outputs = [torch.empty(x.shape[0], device=x.device, dtype=x.dtype) for x in chunks]

                def read_ring():
                    for x, out in zip(chunks, outputs):
                        torch.amax(x, dim=1, out=out)

                graph = capture(read_ring)
                samples = [timed(graph)[0] for _ in range(schema.REPS)]
                observed = torch.cat([out.cpu() for out in outputs]).view(64, -1)
                if not torch.all(observed == torch.arange(1, 65).view(-1, 1)).item():
                    raise RuntimeError("P1 reduction mismatch")
                p["p1"].append(dict(size_mib=size, strip_kib=strip, ring_us=samples))
                del graph, chunks, outputs
                check()

        # P2/P3. Reuse the exact allocation. Different constant banks allow a
        # cheap full-output golden check, including the final rotated address.
        banks = p["p2"]["banks"]
        fmt = torch.bfloat16 if dtype == "bf16" else torch.float8_e4m3fn
        weights = pool.view(fmt).view(banks, 8192, 4096).unbind()
        for i, w in enumerate(weights):
            if dtype == "bf16":
                w.fill_(i + 1)
            else:
                # Avoid requiring FP8 scalar fill support. Keep conversion
                # staging below 2 MiB and outside capture.
                for part in w.split(128):
                    part.copy_(torch.full(part.shape, i + 1, device=pool.device,
                                          dtype=torch.bfloat16).to(fmt))
        scale = torch.ones(8192, dtype=torch.float32, device=pool.device)
        for m in schema.ROWS:
            a = torch.ones((m, 4096), device=pool.device, dtype=torch.bfloat16).to(fmt)
            token_scale = torch.ones(m, dtype=torch.float32, device=pool.device)
            results = []

            def panel(rotate):
                results.clear()
                for i in range(banks):
                    w = weights[i if rotate else 0]
                    if dtype == "bf16":
                        y = torch.mm(a, w.T)
                    else:
                        y = torch_npu.npu_quant_matmul(a, w.T, scale, pertoken_scale=token_scale,
                                                      output_dtype=torch.bfloat16)
                    results.append(y)

            def checked_graph(rotate):
                graph = capture(lambda: panel(rotate))
                for i, y in enumerate(results):
                    expected = (i + 1 if rotate else 1) * 4096
                    if not torch.all(y.cpu().float() == expected).item():
                        raise RuntimeError("panel golden mismatch")
                # Hold captured outputs until replay finishes.
                return graph, list(results)

            rot, rot_out = checked_graph(True)
            if m == 32:
                same, same_out = checked_graph(False)
                hot, cold = _abba(lambda: timed(same, True), lambda: timed(rot, True))
                p["p2"].update(same_us=[x / banks for x in hot[0]],
                               rotating_us=[x / banks for x in cold[0]])
                del same, same_out
            p["p3"][str(m)] = [timed(rot, True)[0] / banks for _ in range(schema.REPS)]
            del rot, rot_out
            results.clear()
            check()

        # P4. One fixed wrapper per replay, K distinct tiny dependent launches.
        # The scalar update is an issue proxy, not a direct kernel idle timestamp.
        flag = torch.zeros(1, device=pool.device, dtype=torch.float32)

        def small(k):
            for _ in range(k):
                flag.add_(1.)

        short = capture(lambda: small(schema.K1))
        long = capture(lambda: small(schema.K2))
        flag.zero_()
        s, l = _abba(lambda: timed(short), lambda: timed(long))
        if flag.item() != 2 * schema.REPS * (schema.K1 + schema.K2):
            raise RuntimeError("missing graph launches")
        sync = []
        for _ in range(schema.REPS):
            t0 = time.perf_counter_ns()
            stop.synchronize()
            sync.append((time.perf_counter_ns() - t0) / 1000.)
        p["p4"].update(short_us=list(s[0]), long_us=list(l[0]), short_wall_us=list(s[1]),
                       long_wall_us=list(l[1]), sync_us=sync)
        stream.synchronize()
        check()
    p.update(golden=True, elapsed_s=time.monotonic() - START, peak_bytes=peak)
    return schema.finalize_probe(p)


def _supervise(root, dtype):
    if not root.is_absolute() or root.resolve() != root or not root.is_dir() or root == Path(root.anchor):
        raise ValueError("use an existing absolute, non-symlink private scratch directory")
    run = Path(tempfile.mkdtemp(prefix="probe950-", dir=root))
    env = _environment(run)
    cmd = [sys.executable, "-B", str(Path(__file__).resolve()), "--device", "npu:0",
           "--dtype", dtype, "--worker"]
    with (run / "run.log").open("xb") as log:
        try:
            subprocess.run(cmd, cwd=run, env=env, check=True, stdout=log, stderr=subprocess.STDOUT,
                           timeout=max(.01, 58 - (time.monotonic() - START)))
        except (subprocess.TimeoutExpired, subprocess.CalledProcessError) as exc:
            raise RuntimeError(f"probe failed, see {run / 'run.log'}") from exc
    p = schema.validate_probe(run / "worker.json")
    p.pop("source_sha256")
    p["elapsed_s"] = time.monotonic() - START
    return schema.finalize_probe(p), run


def _save(path, result):
    with path.open("x", encoding="utf-8") as f:
        json.dump(result, f, sort_keys=True, allow_nan=False, indent=2)
    schema.validate_probe(path)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--dry-run", action="store_true", help="synthetic CPU-only pipeline check")
    mode.add_argument("--device", choices=["npu:0"], help="only on an authorized, idle physical card 0")
    parser.add_argument("--run-root", type=Path, help="required private scratch root for device run")
    parser.add_argument("--output", type=Path, help="new JSON file for dry run, default stdout")
    parser.add_argument("--dtype", choices=["bf16", "fp8"], default="bf16")
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    if args.worker:
        _guard(os.environ)
        if (not args.device or not Path.cwd().name.startswith("probe950-")
                or os.environ.get("ASCEND_RT_VISIBLE_DEVICES") != "0"
                or any(os.environ.get(k) != str(Path.cwd() / k.lower()) for k in CACHE_KEYS)):
            parser.error("worker requires isolated supervisor")
        _save(Path("worker.json"), _silicon(args.dtype))
        return
    if args.dry_run:
        result = dry_run(args.dtype)
        output = args.output
    else:
        if not args.run_root or args.output:
            parser.error("use --run-root for hardware output")
        result, run = _supervise(args.run_root, args.dtype)
        output = run / "hw_probe_950dt.json"
    values = schema.probe_to_tier1_params(result, allow_synthetic_dry_run=args.dry_run)
    if output:
        _save(output, result)
    if not args.dry_run and time.monotonic() - START >= 55:
        if output:
            output.rename(output.with_suffix(".invalid"))
        raise RuntimeError("55 s end-to-end gate failed")
    if output:
        print(json.dumps({"path": str(output), "values": values, "measured": result["measured"]}))
    else:
        print(json.dumps(result, sort_keys=True, allow_nan=False))


if __name__ == "__main__":
    main()
