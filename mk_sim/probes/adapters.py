"""Validate each wire format before projecting its supported capabilities."""
from mk_sim import hardware_probe_profile as full
from . import probe_schema as light


def adapt_probe(data, *, allow_synthetic_dry_run=False):
    version = data.get("schema_version")
    if version == full.HARDWARE_PROFILE_SCHEMA_VERSION:
        profile = full.validate_hardware_probe_profile(data)
        return {"onchip": full.to_track1_onchip_bounds(profile),
                "bus": full.to_route2_bus_params(profile)}
    if version == light.SCHEMA:
        return light.probe_to_tier1_params(data, allow_synthetic_dry_run=allow_synthetic_dry_run)
    raise ValueError(f"Unknown probe schema {version!r}")
