"""Package CLI. Keep the original top-level runner frozen."""
import argparse
from run_a5_theory_v8 import calibrate
from .certificate import write, write_v81, write_v82, write_v83


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    version = parser.add_mutually_exclusive_group()
    version.add_argument("--v81",action="store_true")
    version.add_argument("--v82",action="store_true")
    version.add_argument("--v83",action="store_true")
    args = parser.parse_args()
    if args.v83:
        write_v83(calibrate)
    elif args.v82:
        write_v82(calibrate)
    elif args.v81:
        write_v81(calibrate)
    else:
        write()
