"""Read-only adapter extracting structured OpRecords from simulator/llm-sim."""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from mk_sim.schema import HardwareSpec, OpRecord

REPO_ROOT = Path(__file__).resolve().parents[3]
LLMSIM_ROOT = REPO_ROOT / "simulator" / "llm-sim"

# Ops that genuinely execute as Ascend MIX kernels (occupying 1 AIC + 2 AIV core-group).
MIX_OP_NAMES = {
    "dsv32_index_score",
    "dsv32_FA_obs",
    "dsv32_fa_obs",
    "dsv32_fa_obs_hit",
    "dsv32_fa_obs_miss",
    "mqa_window",
    "mqa128",
    "mqa4",
    "csa2_attn",
    "csa2_index_score",
    "index_score_mask",
    "two_bank_sparse_mla",
    "gqa_flash_attn",
    "sgqa_flash_attn",
}

# Pure inter-op elementwise / norm / routing ops whose HBM traffic is primarily
# intermediate activations (eligible for UB/L2 fusion inside MegaKernel).
# NOTE: `hc_pre` is intentionally EXCLUDED here because it reads a mandatory
# FP32 projection weight `[hc*(2+hc), hc*d]` (e.g., 156 x 2.25 MiB = 351 MiB on 10T).
INTERMEDIATE_ACT_OPS = {
    "hc_post",
    "x_norm",
    "qk_rope",
    "dsv32_index_topk",
    "dsv32_index_kpool",
    "la_conv_silu",
    "la_in_alpha_beta",
    "la_rsnorm",
    "la_gate_silu",
    "e_topk_weight",
    "mla_linear_gate",
    "softmax",
}


def ensure_llmsim_importable() -> None:
    sim_str = str(LLMSIM_ROOT)
    if sim_str not in sys.path:
        sys.path.insert(0, sim_str)


def _load_ns(path: Path) -> SimpleNamespace:
    return json.loads(
        path.read_text(encoding="utf-8"),
        object_hook=lambda d: SimpleNamespace(**d),
    )


def resolve_llmsim_path(path_like: str | Path) -> Path:
    p = Path(path_like)
    if p.is_absolute() and p.exists():
        return p
    for base in (REPO_ROOT, LLMSIM_ROOT, LLMSIM_ROOT / "config"):
        cand = base / p
        if cand.exists():
            return cand
    raise FileNotFoundError(f"Cannot locate config path: {path_like}")


# Lazy registry mirroring simulator/llm-sim/decode_opt.py without requiring pandas.
_DECODE_CLASS_MAP: dict[str, tuple[str, str]] = {
    "dsv4_flash": ("inference.decode_dsv4", "DecodeDSV4"),
    "dsv4_pro": ("inference.decode_dsv4_pro", "DecodeDSV4_Pro"),
    "dsv5_pro": ("inference.decode_dsv4_pro", "DecodeDSV4_Pro"),
    "dsv41_flash": ("inference.decode_dsv41", "DecodeDSV41"),
    "qwen3_next": ("inference.decode_qwen3_next", "DecodeQwen3Next"),
    "qwen3_5_moe": ("inference.decode_qwen3_5", "DecodeQwen3_5"),
    "glm_moe_dsa": ("inference.decode_glm5", "DecodeGLM5"),
    "kimi_k3": ("inference.decode_k3", "DecodeK3"),
    "kimi_k3.1": ("inference.decode_k31", "DecodeK31"),
    "glm5.3-flash": ("inference.decode_glm53_flash", "DecodeGLM53Flash"),
    "hunyuan4": ("inference.decode_hunyuan4", "DecodeHunyuan4"),
    "hy_v4": ("inference.decode_hy_v4", "DecodeHyV4"),
    "glm5.4": ("inference.decode_glm54", "DecodeGLM54"),
}


def _resolve_decode_cls(model_type: str) -> Any:
    import importlib

    entry = _DECODE_CLASS_MAP.get(model_type)
    if entry is None:
        raise ValueError(f"Unsupported llm-sim model_type: {model_type}")
    mod_name, cls_name = entry
    mod = importlib.import_module(mod_name)
    return getattr(mod, cls_name)


def build_llmsim_decoder(
    model_path: str | Path,
    hardware_path: str | Path,
    quant_path: str | Path,
    offload_path: str | Path = "offload/no_offload.json",
    inf_overrides: dict[str, Any] | None = None,
    model_overrides: dict[str, Any] | None = None,
) -> tuple[Any, HardwareSpec]:
    """Instantiate an llm-sim DecodeBase model without modifying llm-sim state."""
    ensure_llmsim_importable()

    hw_ns = _load_ns(resolve_llmsim_path(hardware_path))
    model_ns = _load_ns(resolve_llmsim_path(model_path))
    quant_ns = _load_ns(resolve_llmsim_path(quant_path))
    offload_ns = _load_ns(resolve_llmsim_path(offload_path))
    inf_ns = _load_ns(LLMSIM_ROOT / "config" / "inference" / "inference.json")

    # Apply model overrides (e.g., E56 n_routed_experts=56, num_experts_per_tok=16)
    if model_overrides:
        target = getattr(model_ns, "text_config", model_ns)
        for k, v in model_overrides.items():
            setattr(target, k, v)

    # Apply inference/deployment overrides
    defaults = {
        "megamoe_ratio": 0.0,
        "enable_deepEP": False,
        "decode_kv_offload": False,
    }
    for k, v in defaults.items():
        setattr(inf_ns, k, v)
    if inf_overrides:
        for k, v in inf_overrides.items():
            setattr(inf_ns, k, v)
    inf_ns.quant_config = quant_ns
    inf_ns.offload_config = offload_ns

    decode_cls = _resolve_decode_cls(model_ns.model_type)
    decoder = decode_cls(model_ns, hw_ns, inf_ns)

    hw_spec = HardwareSpec(
        name=getattr(hw_ns, "name", "unknown"),
        num_aic=getattr(hw_ns, "num_aic", 32),
        num_aiv=getattr(hw_ns, "num_aiv", 64),
        cube_fp32_tflops=float(getattr(hw_ns, "cube_fp32", 243.5)),
        cube_fp16_tflops=float(getattr(hw_ns, "cube_fp16", 487.0)),
        cube_fp8_tflops=float(getattr(hw_ns, "cube_fp8", 974.0)),
        cube_fp4_tflops=float(getattr(hw_ns, "cube_fp4", 1948.0)),
        vector_fp32_tflops=float(getattr(hw_ns, "vector_fp32", 30.0)),
        vector_fp16_tflops=float(getattr(hw_ns, "vector_fp16", 60.0)),
        mem_bw_tbs=float(getattr(hw_ns, "mem_bw", 4.0)),
        cube_ratio=float(getattr(hw_ns, "cube_ratio", 0.75)),
        vector_ratio=float(getattr(hw_ns, "vector_ratio", 0.60)),
        mem_bw_ratio=float(getattr(hw_ns, "mem_bw_ratio", 0.70)),
        intra_bw_gbs=float(getattr(hw_ns, "intra_bw_8p", getattr(hw_ns, "intra_bw", 350.0))),
        intra_bw_ratio=float(getattr(hw_ns, "intra_bw_ratio", 0.85)),
        head_time_us=float(getattr(hw_ns, "head_time", 3.0)),
        rtt_us=float(getattr(hw_ns, "rtt", 1.0)),
        vector_cost_ratio=float(getattr(hw_ns, "vector_cost_ratio", 1.125)),
    )
    return decoder, hw_spec


def _parse_module_position(module_name: str, num_layers: int) -> tuple[int, str, str, int, bool]:
    """Map an llm-sim module name to (layer_idx, stage, layer_kind, order_in_stage, in_backbone)."""
    if module_name in ("embedding", "p2p"):
        return -1, "pre_backbone", "boundary", 0 if module_name == "embedding" else 1, False
    if module_name in ("lm_head", "sampling") or module_name.startswith("mtp"):
        order = 0 if module_name == "lm_head" else (1 if module_name == "sampling" else 2)
        return num_layers, "post_backbone", "boundary", order, False

    m_hc = re.fullmatch(r"(hc_pre|hc_post|x_norm)_(\d+)", module_name)
    if m_hc:
        kind, idx_s = m_hc.group(1), int(m_hc.group(2))
        layer_idx = idx_s // 2
        stage = "attn" if idx_s % 2 == 0 else "ffn"
        order = {"hc_pre": 0, "x_norm": 1, "hc_post": 9}[kind]
        return layer_idx, stage, "boundary", order, True

    m_idx = re.fullmatch(r"(.+)_(\d+)", module_name)
    if m_idx:
        prefix, layer_idx = m_idx.group(1), int(m_idx.group(2))
        if prefix == "attn_allgather_tp":
            return layer_idx, "attn", "boundary", 2, True
        if prefix == "attn_kda":
            return layer_idx, "attn", "kda", 3, True
        if prefix in ("attn_dsa", "attn_mla", "attn_gqa", "attn_swa", "attn"):
            return layer_idx, "attn", "dsa", 3, True
        if prefix == "dsa_kv_load":
            return layer_idx, "attn", "dsa", 4, True
        if prefix == "attn_reduce_scatter":
            return layer_idx, "attn", "boundary", 8, True
        if prefix == "dense_ffn":
            return layer_idx, "ffn", "dense", 3, True
        if prefix == "moe":
            return layer_idx, "ffn", "moe", 3, True
        if prefix == "ffn_load":
            return layer_idx, "ffn", "moe", 4, True
        return layer_idx, "ffn" if "ffn" in prefix or "moe" in prefix else "attn", prefix, 5, True

    # Fallback for single-instance backbone modules (e.g. non-indexed models)
    return 0, "attn" if "attn" in module_name else "ffn", module_name, 5, True


def _classify_family(module_name: str, op_name: str, is_comm: bool) -> str:
    """Assign each operator to a clean, engineering-meaningful family."""
    if op_name in ("hc_pre", "hc_post", "x_norm"):
        return "mhc_norm"
    if op_name in ("embedding", "p2p", "lm_head", "lm_head_allgather", "lm_head_all2all", "softmax", "sampling"):
        return "post_backbone"
    if module_name.startswith("mtp"):
        return "mtp"
    if is_comm:
        if op_name in ("dispatch", "dispatch_comp", "combine"):
            return "ep_comm"
        return "tp_comm"
    if op_name in ("dsv32_index_score", "dsv32_index_topk", "dsv32_index_kpool", "csa2_index_score", "index_score_mask"):
        return "li"
    if op_name in ("dsv32_FA_obs", "dsv32_fa_obs", "dsv32_fa_obs_hit", "dsv32_fa_obs_miss", "two_bank_sparse_mla", "csa2_attn", "gqa_flash_attn", "sgqa_flash_attn"):
        return "sfa"
    if module_name.startswith("attn_kda_") or op_name.startswith("la_"):
        if op_name in ("la_in_proj", "la_out_proj"):
            return "kda_proj"
        return "kda_vec"
    if module_name.startswith("attn_dsa_") or op_name in (
        "qkv_down", "q_up_linear", "qk_rope", "dsv32_kv_up_obsorb_proj",
        "dsv32_index_linear1", "dsv32_index_linear2", "dsv32_o_proj", "mla_linear_gate",
    ):
        return "attn_proj"
    if module_name.startswith("dense_ffn_") or op_name in ("dense_ffn_up", "dense_ffn_down"):
        return "dense_ffn"
    if op_name in ("moe_up", "moe_down"):
        return "moe_routed"
    if op_name in ("share_up", "share_down"):
        return "moe_shared"
    if op_name in ("gate_proj_act", "e_topk_weight"):
        return "moe_router"
    return "other"


def _classify_role(op_name: str, is_comm: bool, cube_flops: float, vec_flops: float) -> str:
    if is_comm:
        return "COMM"
    if op_name in MIX_OP_NAMES:
        return "MIX"
    if cube_flops > 0:
        return "AIC"
    return "AIV"


def _estimate_mandatory_vs_act_bytes(op: Any, op_name: str, mem_bytes: float) -> tuple[float, float]:
    """Split HBM bytes into mandatory (weights/KV/state) vs fusable intermediate activations."""
    if mem_bytes <= 0:
        return 0.0, 0.0
    if op_name == "hc_pre":
        # Real mHC split-K projection reads mandatory FP32 weight [hc*(2+hc), hc*d]
        # (2.25 MiB/op on 10T -> 351 MiB total; 1.50 MiB/op on 45L -> 135 MiB total).
        hc = float(getattr(op, "hc", 4))
        d = float(getattr(op, "d", 4096))
        mem_dtype = float(getattr(op, "mem_dtype", 4.0))
        weight_bytes = hc * d * (2.0 + hc) * hc * mem_dtype
        mandatory = min(mem_bytes, weight_bytes)
        return mandatory, max(0.0, mem_bytes - mandatory)
    if op_name in INTERMEDIATE_ACT_OPS:
        # Elementwise/norm/mHC-post/topk ops: almost all traffic is intermediate activations
        # (retain exact norm weights as mandatory).
        d = float(getattr(op, "d", 4096))
        tiny_weight = 2.0 * d if op_name in ("x_norm", "la_rsnorm") else 0.0
        mandatory = min(mem_bytes, tiny_weight)
        return mandatory, max(0.0, mem_bytes - mandatory)

    # For GEMM / MoE / Attention ops, estimate the input/output activation bytes in HBM.
    bs = float(getattr(op, "mBS", 1))
    s = float(getattr(op, "S", 1))
    d = float(getattr(op, "d", 4096))
    mid = float(getattr(op, "mid", 2048))
    ke = float(getattr(op, "Ke", 8))
    moe_tp = float(getattr(op, "moe_tp", 1))
    moe_bs = float(getattr(op, "moe_bs", bs))
    in_dtype = float(getattr(op, "input_active_dtype", 2.0))

    if op_name == "moe_up":
        act = moe_bs * s * (d * in_dtype + (mid / moe_tp) * 2.0 * 2.0) * ke
    elif op_name == "moe_down":
        act = moe_bs * s * (d * 2.0 + (mid / moe_tp) * in_dtype) * ke
    elif op_name in ("share_up", "share_down", "dense_ffn_up", "dense_ffn_down"):
        act = bs * s * (d + mid / moe_tp) * 2.0
    elif op_name in ("dsv32_index_score", "dsv32_FA_obs", "dsv32_fa_obs", "la_gdn_vector_all"):
        # KV cache / pooled keys / KDA recurrent state are mandatory; only Q + O are activations
        act = min(mem_bytes * 0.05, bs * s * d * 4.0)
    else:
        # General projection: input + output activations ~ 2 * bs * s * d * 2B
        act = bs * s * d * 4.0

    act = min(act, mem_bytes)
    mandatory = max(0.0, mem_bytes - act)
    return mandatory, act


def _raw_unhidden_dispatch_comm_s(op: Any, hw_spec: HardwareSpec) -> tuple[float, float]:
    """Recover raw dispatch comm_time (s) before Op_dispatch subtracts shared_expert."""
    vol = op.comm_volume()
    if vol <= 0:
        return 0.0, 0.0
    raw_comm = op.get_moe_all2all_cost(vol) * op.inf_config.ep_ratio + (op.hardware_config.pre_post_cost / 1e6)
    llmsim_comm = op.comm_time()
    hidden = max(0.0, raw_comm - llmsim_comm)
    return raw_comm, hidden


def extract_op_records(
    decoder: Any,
    hw_spec: HardwareSpec,
    *,
    scope: str = "backbone",
    unhide_dispatch: bool = True,
) -> list[OpRecord]:
    """Extract an ordered list of OpRecords from an instantiated llm-sim decoder."""
    ensure_llmsim_importable()
    from inference.expert_offload import prepare_expert_offload  # type: ignore

    prepare_expert_offload(decoder)
    tc = getattr(decoder.model_config, "text_config", decoder.model_config)
    num_layers = int(getattr(tc, "num_hidden_layers", 1))

    # Determine dominant layer_kind (kda/dsa for attn, dense/moe for ffn) per (layer_idx, stage)
    stage_kind: dict[tuple[int, str], str] = {}
    parsed_modules: list[tuple[tuple[int, int, int, str], str, Any, int, str, bool]] = []
    stage_rank = {"pre_backbone": 0, "attn": 1, "ffn": 2, "post_backbone": 3}

    for mod_name, module in decoder.modules.items():
        layer_idx, stage, lkind, order_in_stage, in_backbone = _parse_module_position(mod_name, num_layers)
        if lkind != "boundary":
            stage_kind[(layer_idx, stage)] = lkind
        parsed_modules.append(
            ((layer_idx, stage_rank.get(stage, 9), order_in_stage, mod_name), mod_name, module, layer_idx, stage, in_backbone)
        )

    parsed_modules.sort(key=lambda item: item[0])

    # Assign contiguous sync_segment_id per (layer_idx, stage)
    seg_ids: dict[tuple[int, str], int] = {}
    records: list[OpRecord] = []
    op_id = 0

    for _, mod_name, module, layer_idx, stage, in_backbone in parsed_modules:
        if scope == "backbone" and not in_backbone:
            continue
        seg_key = (layer_idx, stage)
        if seg_key not in seg_ids:
            seg_ids[seg_key] = len(seg_ids)
        seg_id = seg_ids[seg_key]
        lkind = stage_kind.get(seg_key, "boundary")

        for op_name, op in module.layers.items():
            is_comm = bool(op.is_comm_op)
            llmsim_cost_s = float(op.get_cost_time())
            # Skip zero-cost inactive comm ops (e.g. TP=1 allgather/reduce_scatter)
            if is_comm and llmsim_cost_s == 0.0 and float(op.comm_volume()) == 0.0:
                continue

            cube_flops = float(op.cube_flops())
            vec_flops = float(op.vector_flops())
            mem_bytes = float(op.mem_access())
            comm_bytes = float(op.comm_volume())
            mandatory_bytes, act_bytes = _estimate_mandatory_vs_act_bytes(op, op_name, mem_bytes)

            ep_scale = float(op.inf_config.ep_ratio) if (
                op_name in ("moe_up", "moe_down") and getattr(op.inf_config, "ep", 1) > 1
            ) else 1.0

            cube_us = float(op.cube_time()) * ep_scale * 1e6
            vec_us = float(op.vector_time()) * ep_scale * 1e6
            mem_us = float(op.mem_time()) * ep_scale * 1e6
            rtt_us = float(op.rtt_time()) * 1e6 if is_comm else 0.0
            hidden_us = 0.0

            if is_comm:
                head_us = 0.0
                if unhide_dispatch and op_name == "dispatch":
                    raw_comm_s, hidden_s = _raw_unhidden_dispatch_comm_s(op, hw_spec)
                    comm_us = raw_comm_s * 1e6
                    hidden_us = hidden_s * 1e6
                else:
                    comm_us = float(op.comm_time()) * 1e6
                exec_us = comm_us + rtt_us
            else:
                comm_us = 0.0
                # Note: some special ops (like sampling) add fixed host/sampling overhead inside get_cost_time().
                base_head_us = float(op.head_time) * 1e6
                exec_us = max(0.0, llmsim_cost_s * 1e6 - base_head_us)
                head_us = min(base_head_us, llmsim_cost_s * 1e6)

            role = _classify_role(op_name, is_comm, cube_flops, vec_flops)
            family = _classify_family(mod_name, op_name, is_comm)

            # Current-operator core occupancy pools (at current kernel efficiency):
            # - AIC op holds AIC cores during exec_us (and uses vec_us on AIV if any fused epilogue).
            # - AIV op holds AIV cores during exec_us.
            # - MIX op holds BOTH AIC and AIV core-groups during exec_us.
            # - COMM op runs on interconnect engine (comm_occ_us), leaving AIC/AIV free to overlap.
            if role == "COMM":
                aic_occ_us, aiv_occ_us, hbm_us, comm_occ_us = 0.0, 0.0, 0.0, exec_us
            elif role == "MIX":
                aic_occ_us, aiv_occ_us, hbm_us, comm_occ_us = exec_us, exec_us, mem_us, 0.0
            elif role == "AIC":
                aic_occ_us, aiv_occ_us, hbm_us, comm_occ_us = exec_us, vec_us, mem_us, 0.0
            else:  # AIV
                aic_occ_us, aiv_occ_us, hbm_us, comm_occ_us = 0.0, exec_us, mem_us, 0.0

            # Pure 100%-hardware-peak reference times using strict SI decimal units
            # (1 TB/s = 1e12 B/s, 1 GB/s = 1e9 B/s; avoids llm-sim's 1024^4 TiB/s inflation).
            peak_cube_us = cube_us * hw_spec.cube_ratio
            peak_vec_us = vec_us * hw_spec.vector_ratio
            peak_mem_us = ((mem_bytes * ep_scale) / (hw_spec.mem_bw_tbs * 1e12)) * 1e6 if mem_bytes > 0 else 0.0
            peak_comm_us = (comm_bytes / (hw_spec.intra_bw_gbs * 1e9)) * 1e6 if comm_bytes > 0 else 0.0

            records.append(
                OpRecord(
                    op_id=op_id,
                    module_name=mod_name,
                    op_name=op_name,
                    family=family,
                    layer_idx=layer_idx,
                    stage=stage,
                    layer_kind=lkind,
                    sync_segment_id=seg_id,
                    op_role=role,
                    is_comm=is_comm,
                    in_backbone=in_backbone,
                    cube_flops=cube_flops,
                    vector_flops=vec_flops,
                    mem_bytes=mem_bytes,
                    mandatory_mem_bytes=mandatory_bytes,
                    intermediate_act_bytes=act_bytes,
                    comm_bytes=comm_bytes,
                    head_us=head_us,
                    cube_us=cube_us,
                    vector_us=vec_us,
                    mem_us=mem_us,
                    comm_us=comm_us,
                    rtt_us=rtt_us,
                    llmsim_cost_us=llmsim_cost_s * 1e6,
                    exec_us=exec_us,
                    aic_occ_us=aic_occ_us,
                    aiv_occ_us=aiv_occ_us,
                    hbm_us=hbm_us,
                    comm_occ_us=comm_occ_us,
                    peak_cube_us=peak_cube_us,
                    peak_vector_us=peak_vec_us,
                    peak_mem_us=peak_mem_us,
                    peak_comm_us=peak_comm_us,
                    ep_scale=ep_scale,
                    llmsim_dispatch_hidden_us=hidden_us,
                )
            )
            op_id += 1

    return records
