"""Storage feasibility at the selected execution mode, in bytes."""
from dataclasses import dataclass
from typing import TypedDict


class numerical_contract(TypedDict):
    acc_dtype: str
    rounding_boundaries: tuple[str, ...]
    residual_order: tuple[str, ...]


@dataclass(frozen=True)
class HardwareCapabilityManifest:
    sku: str = "Ascend950DT_9582"
    aic: int = 32
    aiv: int = 64
    physical_ub_bytes: int = 256*1024
    user_ub_bytes: int = 248*1024
    dcache_kib: int | None = None
    l1_bytes: int = 512*1024
    l2_bytes: int = 128*1024**2

    ub_mode: str = "reserved"

    def __post_init__(self):
        if self.ub_mode not in ("reserved","platform","direct_localtensor_verified"):
            raise ValueError("unknown UB mode")
        if self.dcache_kib is None:
            object.__setattr__(self,"dcache_kib",32 if self.ub_mode=="reserved" else 0)
        if not 0<=self.user_ub_bytes<=self.physical_ub_bytes:
            raise ValueError("invalid UB capacity")
        if self.ub_mode!="reserved" and self.dcache_kib!=0:
            raise ValueError("incompatible UB reservation")
        if self.ub_mode=="direct_localtensor_verified":
            if self.physical_ub_bytes!=262144 or self.sku!="Ascend950DT_9582":
                raise ValueError("unverified direct UB geometry")
            return
        if not (isinstance(self.dcache_kib,int) and 0<=self.usable_ub_bytes<=self.user_ub_bytes
                <=self.physical_ub_bytes):
            raise ValueError("invalid UB reservation")

    @property
    def usable_ub_bytes(self):
        if self.ub_mode=="direct_localtensor_verified":
            return 262144
        return self.user_ub_bytes-self.dcache_kib*1024

    def validate_storage_plan(self, ub_bytes=0, l1_bytes=0, l2_bytes=0):
        requested = dict(UB=ub_bytes,L1=l1_bytes,L2=l2_bytes)
        if any(type(x) is not int or x<0 for x in requested.values()):
            raise ValueError("invalid peak live bytes")
        caps = dict(UB=self.usable_ub_bytes,L1=self.l1_bytes,L2=self.l2_bytes)
        free = {k:caps[k]-n for k,n in requested.items()}
        return dict(valid=min(free.values())>=0,headroom_B=free,dcache_kib=self.dcache_kib)


def validate_storage_plan(ub_bytes=0,l1_bytes=0,l2_bytes=0,*,dcache_kib=None,ub_mode="reserved"):
    return HardwareCapabilityManifest(dcache_kib=dcache_kib,ub_mode=ub_mode).validate_storage_plan(ub_bytes,l1_bytes,l2_bytes)
