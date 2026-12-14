"""Core Ascend A5 (dav-3510) layout rewrite contracts and byte-accounting primitives.

Pure standard-library module with zero edits to frozen simulator modules.
Defines:
  - QuantSpec: bf16 / fp16 / fp32 / fp8_e4m3 (32x32 ue8m0, 128x128) / mxfp4_e2m1 (1x32 e8m0)
    with exact payload + scale + padding + metadata byte accounting.
  - CarrierViewSpec: physical view (contiguous_nd / strided_view / fractal_nz / panel_nz),
    strides, alignment requirements (32B / 64B / 512B), and horizontal-merge slice metadata.
  - TapOutSpec: edge data handoff path (gm_l2 vs on-chip l0c_to_ub / ub_to_l1 / l1_to_ub / ...),
    GM spill policy, double-buffering factor, and peak UB / L1 residency bytes.
  - EdgeContract: immutable edge contract with canonical SHA-256 digest and Ascend A5 3510
    hardware legality validation (path legality + L0A/B 512B, L0C 64B, L1/UB 32B alignment +
    UB/L1 budget bounds).
"""
from __future__ import annotations

from dataclasses import dataclass, replace
import hashlib
import json
import math
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple


A5_3510_DEFAULT_UB_BUDGET_BYTES: int = 216 * 1024
A5_3510_DEFAULT_L1_BUDGET_BYTES: int = 512 * 1024

VALID_EVIDENCE_GRADES = frozenset({"M", "D", "S", "E", "U"})
VALID_LAYOUTS = frozenset({"contiguous_nd", "strided_view", "fractal_nz", "panel_nz"})
VALID_ALIGNMENTS = frozenset({32, 64, 512})
VALID_MEM_TIERS = frozenset({"GM", "L1", "L0A", "L0B", "L0C", "UB"})

A5_3510_MEM_ALIGNMENT_BYTES: Dict[str, int] = {
    "GM": 32,
    "L1": 32,
    "UB": 32,
    "L0C": 64,
    "L0A": 512,
    "L0B": 512,
}

# Ascend A5 (dav-3510) legal single-hop physical data movement paths.
# Notably prohibited: GM->L0A, GM->L0B, GM->L0C, L1->GM, L0C->L1, L0C->L0A/B, UB->L0A/B.
A5_3510_LEGAL_HOPS: Dict[Tuple[str, str], str] = {
    ("GM", "L1"): "MTE2",
    ("GM", "UB"): "MTE2",
    ("UB", "GM"): "MTE3",
    ("L0C", "GM"): "FIXPIPE",
    ("L1", "L0A"): "MTE1",
    ("L1", "L0B"): "MTE1",
    ("L1", "UB"): "MTE1",
    ("L0C", "UB"): "FIXPIPE",
    ("UB", "L1"): "MTE3",
    ("UB", "UB"): "VECTOR",
    ("GM", "GM"): "GM_VIEW",
}

ONCHIP_DIRECT_PATHS = frozenset({
    "l0c_to_ub",
    "ub_to_l1",
    "l1_to_ub",
    "l1_to_l0a",
    "l1_to_l0b",
    "ub_resident",
})

_DTYPE_ELEMENT_BITS: Dict[str, int] = {
    "bf16": 16,
    "fp16": 16,
    "fp32": 32,
    "fp8_e4m3": 8,
    "mxfp4_e2m1": 4,
}

_SCALE_DTYPE_BYTES: Dict[str, int] = {
    "ue8m0": 1,
    "e8m0": 1,
    "fp16": 2,
    "bf16": 2,
    "fp32": 4,
}


class ContractViolationError(ValueError):
    """Raised when an EdgeContract violates Ascend A5 3510 legality or schema constraints."""


def canonical_json(obj: Any) -> str:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False)


def canonical_sha256(obj: Any) -> str:
    return hashlib.sha256(canonical_json(obj).encode("utf-8")).hexdigest()


def _validate_positive_shape(shape: Sequence[int], label: str = "shape") -> Tuple[int, ...]:
    if not shape:
        raise ValueError(f"{label} must be a non-empty sequence of positive ints")
    out: List[int] = []
    for dim in shape:
        if isinstance(dim, bool) or not isinstance(dim, int) or dim <= 0:
            raise ValueError(f"{label} dimensions must be positive ints, got {shape!r}")
        out.append(dim)
    return tuple(out)


def _pad_to(value: int, alignment: int) -> int:
    if alignment <= 1:
        return 0
    return (-value) % alignment


@dataclass(frozen=True)
class StorageBreakdown:
    """Exact storage byte accounting split into payload, scale, padding, and metadata."""

    payload_bytes: int
    scale_bytes: int
    padding_bytes: int
    metadata_bytes: int

    def __post_init__(self) -> None:
        for name, val in (
            ("payload_bytes", self.payload_bytes),
            ("scale_bytes", self.scale_bytes),
            ("padding_bytes", self.padding_bytes),
            ("metadata_bytes", self.metadata_bytes),
        ):
            if isinstance(val, bool) or not isinstance(val, int) or val < 0:
                raise ValueError(f"{name} must be a non-negative int, got {val!r}")

    @property
    def total_bytes(self) -> int:
        return self.payload_bytes + self.scale_bytes + self.padding_bytes + self.metadata_bytes

    def __int__(self) -> int:
        return self.total_bytes

    def to_dict(self) -> Dict[str, int]:
        return {
            "payload_bytes": self.payload_bytes,
            "scale_bytes": self.scale_bytes,
            "padding_bytes": self.padding_bytes,
            "metadata_bytes": self.metadata_bytes,
            "total_bytes": self.total_bytes,
        }


@dataclass(frozen=True)
class QuantSpec:
    """Quantization & numeric storage specification with exact byte-accounting."""

    dtype: str
    block_shape: Optional[Tuple[int, int]] = None
    scale_dtype: Optional[str] = None
    metadata_bytes: int = 0

    def __post_init__(self) -> None:
        if self.dtype not in _DTYPE_ELEMENT_BITS:
            raise ValueError(
                f"unsupported QuantSpec.dtype {self.dtype!r}; "
                f"expected one of {sorted(_DTYPE_ELEMENT_BITS)}"
            )
        if isinstance(self.metadata_bytes, bool) or not isinstance(self.metadata_bytes, int) or self.metadata_bytes < 0:
            raise ValueError(f"metadata_bytes must be a non-negative int, got {self.metadata_bytes!r}")

        if self.dtype in ("bf16", "fp16", "fp32"):
            if self.block_shape is not None or self.scale_dtype is not None:
                raise ValueError(
                    f"unquantized dtype {self.dtype!r} must not set block_shape or scale_dtype"
                )
        elif self.dtype == "fp8_e4m3":
            if self.block_shape is None:
                object.__setattr__(self, "block_shape", (32, 32))
            if self.scale_dtype is None:
                default_scale = "ue8m0" if self.block_shape == (32, 32) else "fp32"
                object.__setattr__(self, "scale_dtype", default_scale)
            bs = self.block_shape
            if (
                not isinstance(bs, tuple)
                or len(bs) != 2
                or any(isinstance(x, bool) or not isinstance(x, int) or x <= 0 for x in bs)
            ):
                raise ValueError(f"fp8_e4m3 block_shape must be a pair of positive ints, got {bs!r}")
            if self.scale_dtype not in _SCALE_DTYPE_BYTES:
                raise ValueError(f"unsupported scale_dtype {self.scale_dtype!r}")
        elif self.dtype == "mxfp4_e2m1":
            if self.block_shape is None:
                object.__setattr__(self, "block_shape", (1, 32))
            if self.scale_dtype is None:
                object.__setattr__(self, "scale_dtype", "e8m0")
            if self.block_shape != (1, 32):
                raise ValueError(f"mxfp4_e2m1 requires block_shape=(1, 32), got {self.block_shape!r}")
            if self.scale_dtype not in ("e8m0", "ue8m0"):
                raise ValueError(f"mxfp4_e2m1 requires e8m0/ue8m0 scale_dtype, got {self.scale_dtype!r}")

    @classmethod
    def bf16(cls, *, metadata_bytes: int = 0) -> "QuantSpec":
        return cls(dtype="bf16", metadata_bytes=metadata_bytes)

    @classmethod
    def fp16(cls, *, metadata_bytes: int = 0) -> "QuantSpec":
        return cls(dtype="fp16", metadata_bytes=metadata_bytes)

    @classmethod
    def fp32(cls, *, metadata_bytes: int = 0) -> "QuantSpec":
        return cls(dtype="fp32", metadata_bytes=metadata_bytes)

    @classmethod
    def fp8_e4m3_32x32(cls, *, scale_dtype: str = "ue8m0", metadata_bytes: int = 0) -> "QuantSpec":
        return cls(dtype="fp8_e4m3", block_shape=(32, 32), scale_dtype=scale_dtype, metadata_bytes=metadata_bytes)

    @classmethod
    def fp8_e4m3_128x128(cls, *, scale_dtype: str = "fp32", metadata_bytes: int = 0) -> "QuantSpec":
        return cls(dtype="fp8_e4m3", block_shape=(128, 128), scale_dtype=scale_dtype, metadata_bytes=metadata_bytes)

    @classmethod
    def mxfp4_e2m1(cls, *, scale_dtype: str = "e8m0", metadata_bytes: int = 0) -> "QuantSpec":
        return cls(dtype="mxfp4_e2m1", block_shape=(1, 32), scale_dtype=scale_dtype, metadata_bytes=metadata_bytes)

    @property
    def element_bits(self) -> int:
        return _DTYPE_ELEMENT_BITS[self.dtype]

    @property
    def scale_element_bytes(self) -> int:
        if self.scale_dtype is None:
            return 0
        return _SCALE_DTYPE_BYTES[self.scale_dtype]

    @property
    def is_quantized(self) -> bool:
        return self.block_shape is not None and self.scale_dtype is not None

    def storage_bytes(
        self,
        shape: Sequence[int],
        *,
        alignment_bytes: int = 32,
        scale_alignment_bytes: int = 32,
        metadata_bytes: Optional[int] = None,
    ) -> StorageBreakdown:
        """Compute exact payload + scale + padding + metadata bytes for `shape`."""
        dims = _validate_positive_shape(shape)
        if isinstance(alignment_bytes, bool) or not isinstance(alignment_bytes, int) or alignment_bytes <= 0:
            raise ValueError(f"alignment_bytes must be a positive int, got {alignment_bytes!r}")
        if (
            isinstance(scale_alignment_bytes, bool)
            or not isinstance(scale_alignment_bytes, int)
            or scale_alignment_bytes <= 0
        ):
            raise ValueError(f"scale_alignment_bytes must be a positive int, got {scale_alignment_bytes!r}")

        meta = self.metadata_bytes if metadata_bytes is None else metadata_bytes
        if isinstance(meta, bool) or not isinstance(meta, int) or meta < 0:
            raise ValueError(f"metadata_bytes must be a non-negative int, got {meta!r}")

        leading = math.prod(dims[:-1]) if len(dims) > 1 else 1
        row_payload_bytes = (dims[-1] * self.element_bits + 7) // 8
        payload_bytes = leading * row_payload_bytes

        scale_bytes = 0
        if self.block_shape is not None and self.scale_dtype is not None:
            bm, bn = self.block_shape
            if len(dims) == 1:
                batch_elems, rows, cols = 1, 1, dims[0]
            else:
                batch_elems = math.prod(dims[:-2]) if len(dims) > 2 else 1
                rows, cols = dims[-2], dims[-1]
            scale_blocks = batch_elems * math.ceil(rows / bm) * math.ceil(cols / bn)
            scale_bytes = scale_blocks * self.scale_element_bytes

        payload_pad = _pad_to(payload_bytes, alignment_bytes)
        scale_pad = _pad_to(scale_bytes, scale_alignment_bytes) if scale_bytes > 0 else 0
        subtotal = payload_bytes + payload_pad + scale_bytes + scale_pad + meta
        tail_pad = _pad_to(subtotal, alignment_bytes)
        padding_bytes = payload_pad + scale_pad + tail_pad

        return StorageBreakdown(
            payload_bytes=payload_bytes,
            scale_bytes=scale_bytes,
            padding_bytes=padding_bytes,
            metadata_bytes=meta,
        )

    def to_dict(self) -> Dict[str, Any]:
        return {
            "dtype": self.dtype,
            "element_bits": self.element_bits,
            "block_shape": list(self.block_shape) if self.block_shape is not None else None,
            "scale_dtype": self.scale_dtype,
            "metadata_bytes": self.metadata_bytes,
        }

    def canonical_digest(self) -> str:
        return canonical_sha256(self.to_dict())


@dataclass(frozen=True)
class CarrierViewSpec:
    """Physical tensor carrier view with stride, alignment, and horizontal-merge slice support."""

    layout: str = "contiguous_nd"
    strides: Optional[Tuple[int, ...]] = None
    alignment_bytes: int = 32
    slice_offset: Optional[Tuple[int, ...]] = None
    slice_extent: Optional[Tuple[int, ...]] = None
    carrier_shape: Optional[Tuple[int, ...]] = None
    carrier_id: Optional[str] = None
    fractal_block: Optional[Tuple[int, int]] = None

    def __post_init__(self) -> None:
        if self.layout not in VALID_LAYOUTS:
            raise ValueError(f"unsupported CarrierViewSpec.layout {self.layout!r}; expected {sorted(VALID_LAYOUTS)}")
        if (
            isinstance(self.alignment_bytes, bool)
            or not isinstance(self.alignment_bytes, int)
            or self.alignment_bytes not in VALID_ALIGNMENTS
        ):
            raise ValueError(
                f"CarrierViewSpec.alignment_bytes must be one of {sorted(VALID_ALIGNMENTS)}, "
                f"got {self.alignment_bytes!r}"
            )
        if self.strides is not None:
            if not self.strides or any(isinstance(s, bool) or not isinstance(s, int) or s <= 0 for s in self.strides):
                raise ValueError(f"strides must be a non-empty tuple of positive ints, got {self.strides!r}")
        if self.slice_offset is not None:
            if not self.slice_offset or any(
                isinstance(o, bool) or not isinstance(o, int) or o < 0 for o in self.slice_offset
            ):
                raise ValueError(f"slice_offset must be non-negative ints, got {self.slice_offset!r}")
        if self.slice_extent is not None:
            _validate_positive_shape(self.slice_extent, "slice_extent")
        if self.carrier_shape is not None:
            _validate_positive_shape(self.carrier_shape, "carrier_shape")
        if (self.slice_offset is None) != (self.slice_extent is None):
            raise ValueError("slice_offset and slice_extent must either both be set or both be None")
        if self.slice_offset is not None and self.slice_extent is not None:
            if len(self.slice_offset) != len(self.slice_extent):
                raise ValueError("slice_offset and slice_extent rank mismatch")
        if self.fractal_block is not None:
            if (
                len(self.fractal_block) != 2
                or any(isinstance(x, bool) or not isinstance(x, int) or x <= 0 for x in self.fractal_block)
            ):
                raise ValueError(f"fractal_block must be a pair of positive ints, got {self.fractal_block!r}")

    @classmethod
    def contiguous(cls, *, alignment_bytes: int = 32, carrier_id: Optional[str] = None) -> "CarrierViewSpec":
        return cls(layout="contiguous_nd", alignment_bytes=alignment_bytes, carrier_id=carrier_id)

    @classmethod
    def strided(
        cls,
        *,
        strides: Tuple[int, ...],
        slice_offset: Tuple[int, ...],
        slice_extent: Tuple[int, ...],
        carrier_shape: Optional[Tuple[int, ...]] = None,
        alignment_bytes: int = 32,
        carrier_id: Optional[str] = None,
    ) -> "CarrierViewSpec":
        return cls(
            layout="strided_view",
            strides=tuple(strides),
            alignment_bytes=alignment_bytes,
            slice_offset=tuple(slice_offset),
            slice_extent=tuple(slice_extent),
            carrier_shape=tuple(carrier_shape) if carrier_shape is not None else None,
            carrier_id=carrier_id,
        )

    @classmethod
    def fractal(
        cls,
        *,
        layout: str = "fractal_nz",
        alignment_bytes: int = 512,
        fractal_block: Tuple[int, int] = (16, 16),
        carrier_id: Optional[str] = None,
    ) -> "CarrierViewSpec":
        if layout not in ("fractal_nz", "panel_nz"):
            raise ValueError(f"expected fractal_nz or panel_nz, got {layout!r}")
        return cls(
            layout=layout,
            alignment_bytes=alignment_bytes,
            fractal_block=fractal_block,
            carrier_id=carrier_id,
        )

    def is_strided_horizontal_slice(self) -> bool:
        return (
            self.layout == "strided_view"
            and self.slice_offset is not None
            and self.slice_extent is not None
        )

    def effective_strides(self, shape: Sequence[int]) -> Tuple[int, ...]:
        dims = _validate_positive_shape(shape)
        if self.strides is not None:
            return self.strides
        base = self.carrier_shape if self.carrier_shape is not None else dims
        acc = 1
        rev: List[int] = []
        for d in reversed(base):
            rev.append(acc)
            acc *= d
        return tuple(reversed(rev))

    def slice_start_element_offset(self, shape: Sequence[int]) -> int:
        if self.slice_offset is None:
            return 0
        eff = self.effective_strides(shape)
        if len(eff) != len(self.slice_offset):
            return 0
        return sum(o * s for o, s in zip(self.slice_offset, eff))

    def validate_for_shape(self, shape: Sequence[int], quant: QuantSpec) -> List[str]:
        """Validate layout, strides, slice bounds, and byte alignment for `(shape, quant)`."""
        dims = _validate_positive_shape(shape)
        violations: List[str] = []

        if self.strides is not None and len(self.strides) != len(dims):
            violations.append(
                f"CARRIER_RANK_MISMATCH: strides rank {len(self.strides)} != shape rank {len(dims)}"
            )

        if self.layout == "strided_view" and self.strides is None:
            violations.append("STRIDED_VIEW_MISSING_STRIDES: strided_view requires explicit strides")

        if self.slice_offset is not None and self.slice_extent is not None:
            if tuple(self.slice_extent) != dims:
                violations.append(
                    f"SLICE_EXTENT_MISMATCH: slice_extent {self.slice_extent} != edge shape {dims}"
                )
            if self.carrier_shape is not None:
                if len(self.carrier_shape) != len(dims):
                    violations.append(
                        f"CARRIER_SHAPE_RANK_MISMATCH: carrier_shape rank {len(self.carrier_shape)} != {len(dims)}"
                    )
                else:
                    for ax, (off, ext, full) in enumerate(
                        zip(self.slice_offset, self.slice_extent, self.carrier_shape)
                    ):
                        if off + ext > full:
                            violations.append(
                                f"SLICE_OUT_OF_BOUNDS: axis {ax} offset({off})+extent({ext}) > carrier({full})"
                            )

            # Verify horizontal slice byte offset and row stride satisfy alignment_bytes.
            if self.strides is None or len(self.strides) == len(dims):
                start_elems = self.slice_start_element_offset(dims)
                start_bits = start_elems * quant.element_bits
                if start_bits % 8 != 0:
                    violations.append(
                        f"SLICE_SUBBYTE_MISALIGNED: slice start {start_elems} elems ({start_bits} bits) not byte-aligned"
                    )
                else:
                    start_bytes = start_bits // 8
                    if start_bytes % self.alignment_bytes != 0:
                        violations.append(
                            f"SLICE_OFFSET_MISALIGNED: slice start {start_bytes}B not aligned to "
                            f"{self.alignment_bytes}B"
                        )
                if len(dims) >= 2:
                    eff = self.effective_strides(dims)
                    row_bits = eff[-2] * quant.element_bits
                    if row_bits % 8 != 0 or (row_bits // 8) % self.alignment_bytes != 0:
                        violations.append(
                            f"STRIDE_ALIGNMENT_VIOLATION: row stride {eff[-2]} elems "
                            f"({row_bits / 8:.2f}B) not aligned to {self.alignment_bytes}B"
                        )

        if self.layout in ("fractal_nz", "panel_nz"):
            if len(dims) < 2:
                violations.append(f"FRACTAL_RANK_TOO_SMALL: {self.layout} requires rank >= 2, got {dims}")
            else:
                fb_m, fb_n = self.fractal_block if self.fractal_block is not None else (16, 16)
                if dims[-2] % fb_m != 0 or dims[-1] % fb_n != 0:
                    violations.append(
                        f"FRACTAL_DIM_MISALIGNED: last two dims {dims[-2:]} not multiples of "
                        f"fractal block {(fb_m, fb_n)}"
                    )

        return violations

    def to_dict(self) -> Dict[str, Any]:
        return {
            "layout": self.layout,
            "strides": list(self.strides) if self.strides is not None else None,
            "alignment_bytes": self.alignment_bytes,
            "slice_offset": list(self.slice_offset) if self.slice_offset is not None else None,
            "slice_extent": list(self.slice_extent) if self.slice_extent is not None else None,
            "carrier_shape": list(self.carrier_shape) if self.carrier_shape is not None else None,
            "carrier_id": self.carrier_id,
            "fractal_block": list(self.fractal_block) if self.fractal_block is not None else None,
        }


def _parse_path_endpoints(path: str) -> Optional[Tuple[str, str]]:
    """Parse `<src>_to_<dst>` or known path shorthands into `(src_mem, dst_mem)`."""
    low = path.strip().lower()
    if low == "ub_resident":
        return ("UB", "UB")
    if "_to_" in low:
        parts = low.split("_to_")
        if len(parts) == 2:
            src = parts[0].upper()
            dst = parts[1].upper()
            return (src, dst)
    return None


@dataclass(frozen=True)
class TapOutSpec:
    """Edge-level data handoff path and on-chip residency budget specification."""

    path: str
    allow_gm_spill: bool = True
    double_buffer_factor: int = 1
    peak_ub_bytes: int = 0
    peak_l1_bytes: int = 0
    producer_mem: Optional[str] = None
    consumer_mem: Optional[str] = None

    def __post_init__(self) -> None:
        if not isinstance(self.path, str) or not self.path.strip():
            raise ValueError("TapOutSpec.path must be a non-empty string")
        norm_path = self.path.strip().lower()
        object.__setattr__(self, "path", norm_path)
        if not isinstance(self.allow_gm_spill, bool):
            raise ValueError(f"allow_gm_spill must be bool, got {self.allow_gm_spill!r}")
        if (
            isinstance(self.double_buffer_factor, bool)
            or not isinstance(self.double_buffer_factor, int)
            or self.double_buffer_factor < 1
        ):
            raise ValueError(f"double_buffer_factor must be int >= 1, got {self.double_buffer_factor!r}")
        for name, val in (("peak_ub_bytes", self.peak_ub_bytes), ("peak_l1_bytes", self.peak_l1_bytes)):
            if isinstance(val, bool) or not isinstance(val, int) or val < 0:
                raise ValueError(f"{name} must be non-negative int, got {val!r}")

        if self.producer_mem is not None:
            object.__setattr__(self, "producer_mem", self.producer_mem.strip().upper())
        if self.consumer_mem is not None:
            object.__setattr__(self, "consumer_mem", self.consumer_mem.strip().upper())

        parsed = _parse_path_endpoints(norm_path)
        if parsed is not None:
            p_mem, c_mem = parsed
            if self.producer_mem is None:
                object.__setattr__(self, "producer_mem", p_mem)
            if self.consumer_mem is None:
                object.__setattr__(self, "consumer_mem", c_mem)

    @classmethod
    def gm_l2(
        cls,
        *,
        producer_mem: str = "L0C",
        consumer_mem: str = "UB",
        double_buffer_factor: int = 1,
        peak_ub_bytes: int = 0,
        peak_l1_bytes: int = 0,
    ) -> "TapOutSpec":
        return cls(
            path="gm_l2",
            allow_gm_spill=True,
            double_buffer_factor=double_buffer_factor,
            peak_ub_bytes=peak_ub_bytes,
            peak_l1_bytes=peak_l1_bytes,
            producer_mem=producer_mem,
            consumer_mem=consumer_mem,
        )

    @classmethod
    def onchip(
        cls,
        path: str,
        *,
        allow_gm_spill: bool = False,
        double_buffer_factor: int = 1,
        peak_ub_bytes: int = 0,
        peak_l1_bytes: int = 0,
    ) -> "TapOutSpec":
        return cls(
            path=path,
            allow_gm_spill=allow_gm_spill,
            double_buffer_factor=double_buffer_factor,
            peak_ub_bytes=peak_ub_bytes,
            peak_l1_bytes=peak_l1_bytes,
        )

    def resolved_endpoints(self) -> Tuple[str, str]:
        if self.path == "gm_l2":
            return (self.producer_mem or "UB", self.consumer_mem or "UB")
        parsed = _parse_path_endpoints(self.path)
        if parsed is not None:
            return (self.producer_mem or parsed[0], self.consumer_mem or parsed[1])
        return (self.producer_mem or "UNKNOWN", self.consumer_mem or "UNKNOWN")

    def hops(self) -> Tuple[Tuple[str, str], ...]:
        """Return concrete physical memory hops traversed by this TapOutSpec."""
        src, dst = self.resolved_endpoints()
        if self.path == "gm_l2":
            hops: List[Tuple[str, str]] = []
            if src != "GM":
                hops.append((src, "GM"))
            if dst != "GM":
                hops.append(("GM", dst))
            if not hops:
                hops.append(("GM", "GM"))
            return tuple(hops)
        return ((src, dst),)

    def is_gm_spill(self) -> bool:
        if self.path == "gm_l2":
            return True
        return any(src == "GM" or dst == "GM" for src, dst in self.hops())

    def is_onchip_direct(self) -> bool:
        return self.path in ONCHIP_DIRECT_PATHS and not self.is_gm_spill()

    def touches_ub(self) -> bool:
        return any(src == "UB" or dst == "UB" for src, dst in self.hops())

    def touches_l1(self) -> bool:
        return any(src == "L1" or dst == "L1" for src, dst in self.hops())

    def effective_ub_bytes(self, tensor_bytes: int) -> int:
        inferred = tensor_bytes * self.double_buffer_factor if (self.is_onchip_direct() and self.touches_ub()) else 0
        return max(self.peak_ub_bytes, inferred)

    def effective_l1_bytes(self, tensor_bytes: int) -> int:
        inferred = tensor_bytes * self.double_buffer_factor if (self.is_onchip_direct() and self.touches_l1()) else 0
        return max(self.peak_l1_bytes, inferred)

    def to_dict(self) -> Dict[str, Any]:
        src, dst = self.resolved_endpoints()
        return {
            "path": self.path,
            "producer_mem": src,
            "consumer_mem": dst,
            "hops": [f"{a}->{b}" for a, b in self.hops()],
            "allow_gm_spill": self.allow_gm_spill,
            "double_buffer_factor": self.double_buffer_factor,
            "peak_ub_bytes": self.peak_ub_bytes,
            "peak_l1_bytes": self.peak_l1_bytes,
        }


@dataclass(frozen=True)
class EdgeContract:
    """Immutable edge-level contract binding shape, quant, carrier view, and tap-out path."""

    edge_id: str
    producer: str
    consumer: str
    shape: Tuple[int, ...]
    quant: QuantSpec
    carrier: CarrierViewSpec
    tap_out: TapOutSpec
    evidence_grade: str = "S"

    def __post_init__(self) -> None:
        for name, val in (("edge_id", self.edge_id), ("producer", self.producer), ("consumer", self.consumer)):
            if not isinstance(val, str) or not val.strip():
                raise ValueError(f"EdgeContract.{name} must be a non-empty string")
        object.__setattr__(self, "shape", _validate_positive_shape(self.shape, "EdgeContract.shape"))
        if not isinstance(self.quant, QuantSpec):
            raise TypeError("EdgeContract.quant must be a QuantSpec")
        if not isinstance(self.carrier, CarrierViewSpec):
            raise TypeError("EdgeContract.carrier must be a CarrierViewSpec")
        if not isinstance(self.tap_out, TapOutSpec):
            raise TypeError("EdgeContract.tap_out must be a TapOutSpec")
        if self.evidence_grade not in VALID_EVIDENCE_GRADES:
            raise ValueError(
                f"EdgeContract.evidence_grade must be one of {sorted(VALID_EVIDENCE_GRADES)}, "
                f"got {self.evidence_grade!r}"
            )

    def storage_breakdown(self) -> StorageBreakdown:
        return self.quant.storage_bytes(self.shape, alignment_bytes=self.carrier.alignment_bytes)

    def required_alignment_bytes(self) -> int:
        """Strictest Ascend A5 3510 alignment across all memory tiers touched by this edge."""
        req = 32
        for src, dst in self.tap_out.hops():
            req = max(req, A5_3510_MEM_ALIGNMENT_BYTES.get(src, 32))
            req = max(req, A5_3510_MEM_ALIGNMENT_BYTES.get(dst, 32))
        return req

    def validate(
        self,
        *,
        ub_budget_bytes: int = A5_3510_DEFAULT_UB_BUDGET_BYTES,
        l1_budget_bytes: int = A5_3510_DEFAULT_L1_BUDGET_BYTES,
    ) -> List[str]:
        """Validate Ascend A5 3510 data-path legality, alignment, carrier view, and buffer budgets."""
        violations: List[str] = []

        # 1. Ascend A5 3510 physical hop legality (forbids GM->L0A/B, L1->GM, L0C->L1, etc.)
        hops = self.tap_out.hops()
        for src, dst in hops:
            if src not in VALID_MEM_TIERS or dst not in VALID_MEM_TIERS:
                violations.append(
                    f"UNKNOWN_MEM_TIER[{self.edge_id}]: hop {src}->{dst} references unknown memory tier"
                )
            elif (src, dst) not in A5_3510_LEGAL_HOPS:
                violations.append(
                    f"ILLEGAL_A5_3510_PATH[{self.edge_id}]: direct hop {src}->{dst} is prohibited on Ascend A5 3510"
                )

        if self.tap_out.is_gm_spill() and not self.tap_out.allow_gm_spill:
            violations.append(
                f"GM_SPILL_FORBIDDEN[{self.edge_id}]: path {self.tap_out.path!r} spills to GM "
                f"with allow_gm_spill=False"
            )

        # 2. Ascend A5 3510 hardware alignment checks (L0A/B=512B, L0C=64B, L1/UB=32B)
        req_align = self.required_alignment_bytes()
        if self.carrier.alignment_bytes < req_align or (self.carrier.alignment_bytes % req_align) != 0:
            violations.append(
                f"A5_ALIGNMENT_VIOLATION[{self.edge_id}]: carrier alignment {self.carrier.alignment_bytes}B "
                f"violates Ascend A5 3510 minimum {req_align}B for hops {[f'{a}->{b}' for a, b in hops]}"
            )

        # 3. Carrier view structural and slice alignment validation
        for msg in self.carrier.validate_for_shape(self.shape, self.quant):
            violations.append(f"{msg}[{self.edge_id}]")

        # 4. UB and L1 peak capacity bounds
        total_bytes = self.storage_breakdown().total_bytes
        eff_ub = self.tap_out.effective_ub_bytes(total_bytes)
        eff_l1 = self.tap_out.effective_l1_bytes(total_bytes)
        if eff_ub > ub_budget_bytes:
            violations.append(
                f"UB_BUDGET_EXCEEDED[{self.edge_id}]: peak UB {eff_ub}B > budget {ub_budget_bytes}B"
            )
        if eff_l1 > l1_budget_bytes:
            violations.append(
                f"L1_BUDGET_EXCEEDED[{self.edge_id}]: peak L1 {eff_l1}B > budget {l1_budget_bytes}B"
            )

        return violations

    def is_valid(
        self,
        *,
        ub_budget_bytes: int = A5_3510_DEFAULT_UB_BUDGET_BYTES,
        l1_budget_bytes: int = A5_3510_DEFAULT_L1_BUDGET_BYTES,
    ) -> bool:
        return not self.validate(ub_budget_bytes=ub_budget_bytes, l1_budget_bytes=l1_budget_bytes)

    def assert_valid(
        self,
        *,
        ub_budget_bytes: int = A5_3510_DEFAULT_UB_BUDGET_BYTES,
        l1_budget_bytes: int = A5_3510_DEFAULT_L1_BUDGET_BYTES,
    ) -> None:
        violations = self.validate(ub_budget_bytes=ub_budget_bytes, l1_budget_bytes=l1_budget_bytes)
        if violations:
            raise ContractViolationError("; ".join(violations))

    def with_tap_out(self, tap_out: TapOutSpec) -> "EdgeContract":
        return replace(self, tap_out=tap_out)

    def with_carrier(self, carrier: CarrierViewSpec) -> "EdgeContract":
        return replace(self, carrier=carrier)

    def with_quant(self, quant: QuantSpec) -> "EdgeContract":
        return replace(self, quant=quant)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "edge_id": self.edge_id,
            "producer": self.producer,
            "consumer": self.consumer,
            "shape": list(self.shape),
            "quant": self.quant.to_dict(),
            "carrier": self.carrier.to_dict(),
            "tap_out": self.tap_out.to_dict(),
            "storage": self.storage_breakdown().to_dict(),
            "required_alignment_bytes": self.required_alignment_bytes(),
            "evidence_grade": self.evidence_grade,
        }

    def canonical_digest(self) -> str:
        return canonical_sha256(self.to_dict())
