import argparse
from mk_sim.a5_theory_v8.certificate import write, write_v81

def calibrate(a,b):
    from dataclasses import asdict
    from mk_sim.route2.counters import CounterPhysicsV2, POLICIES, cap11
    from mk_sim.route2.bus_physics import BusPhysicsV2, transition, L2
    c,bus = CounterPhysicsV2(),BusPhysicsV2()
    extra = cap11()["extra"]
    return dict(counter=dict(parameters=asdict(c),score=c.score(a),policies={k:asdict(v) for k,v in POLICIES.items()},
                             cap11_extra=extra,cap11_serial_port_us=c.publisher_port(extra)),
                bus=dict(parameters_GB_s=asdict(bus),score=bus.score(b),transition=transition(L2,4*L2)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--v81",action="store_true")
    if parser.parse_args().v81:
        write_v81(calibrate)
    else:
        write()
