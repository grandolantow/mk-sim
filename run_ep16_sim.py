"""CPU-only EP16 driver."""
import sys
sys.dont_write_bytecode = True

from mk_sim.ep16.run import main

if __name__ == "__main__":
    main()
