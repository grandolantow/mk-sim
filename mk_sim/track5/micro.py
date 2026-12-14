"""Complete finite domains for the four micro-DAGs."""
from itertools import permutations, product
from dataclasses import replace
from .catalog import Builder, service
from .ir import MacroOp, TensorSpec, Slice, KernelChoice


def domain(name):
    if name == "E3":
        return [("AB",),("BA",),("Parallel",)]
    if name == "E1":
        result = []
        for a,b,c in product(range(1,4),range(1,3),range(1,3)):
            for x,y,z in product(permutations(range(3),a),permutations(range(3),b),
                                 permutations((32,33),c)):
                shared = sorted(set(x)&set(y))
                for mask in range(1<<len(shared)):
                    result.append((x,y,z,tuple(l for i,l in enumerate(shared) if mask>>i&1)))
        return result
    if name == "E2":
        return list(product((1,2,4),range(4),range(2),range(2),range(2)))
    # Side work maps to either paired vector lane. Shared consumer has four placements.
    result = []
    for x,y,v,w,h,policy in product(range(2),range(2),range(2),range(2),range(32,36),range(2)):
        key = (x,y,v,w,h,policy)
        c = diamond(key)
        # Entry/exit bound the DAG. Enumerate every linear order of the interior
        # on each queue, eliminating local inversions of mandatory precedence.
        from .compiler import derive_dependencies
        deps = derive_dependencies(c)
        ancestors = []
        for ps in deps:
            ancestors.append(set(ps).union(*(ancestors[p] for p in ps)))
        options = []
        for q in c.lane_queues[:2]+c.lane_queues[32:36]:
            options.append([p for p in permutations(q)
                            if all(not ancestors[u].intersection(p[i+1:]) for i,u in enumerate(p))])
        result.extend(key+(queues,) for queues in product(*options))
    return result


def diamond(key):
    x,y,v,w,h,policy = key[:6]
    b = Builder()
    b.task("Entry",[0],1)
    b.task("A",[0],8,["Entry"])
    b.task("B",[1],5,["Entry"])
    b.task("X",[x],6,["A"],"MIX")
    b.task("Y",[y],7,["B"],"MIX")
    b.task("V0",[32+2*x+v],5,["X","Y"] if policy else ["X"],"AIV")
    b.task("V1",[32+2*y+w],3,["X","Y"] if policy else ["Y"],"AIV")
    b.task("shared",[h],2,["X","Y"],"AIV")
    b.task("Exit",[0],1,["V0","V1","shared"])
    c = b.finish()
    if len(key)==6:
        return c
    q = key[-1]
    return replace(c,lane_queues=q[:2]+((),)*30+q[2:]+((),)*60)


def decode(name,key):
    if name=="E4":
        return diamond(key)
    b = Builder()
    b.task("Entry",[0],1)
    if name=="E3":
        b.task("A",range(16),0,["Entry"],read=1400000,layout="NZ")
        start = 16 if key[0]=="Parallel" else 0
        b.task("B",range(start,start+16),0,["Entry"],read=1960000,layout="NZ")
        if key[0]=="BA":
            for q in b.lanes[:16]:
                q[-2:] = reversed(q[-2:])
        b.task("Tail",[32],13,["A"],"AIV")
        b.task("Exit",[31],1,["B","Tail"])
    elif name=="E1":
        x,y,z,reverse = key
        b.task("A",x,18/len(x)+.8*(len(x)-1),["Entry"])
        b.task("B",y,9/len(y)+.5*(len(y)-1),["Entry"])
        for lane in reverse:
            q = b.lanes[lane]
            q[-2:] = reversed(q[-2:])
        b.task("C",z,6/len(z)+.4*(len(z)-1),["A","B"],"AIV")
        b.task("Exit",[0],1,["C"])
    else:
        s,group,swap,order,coarse = key
        lanes = ((0,1),(1,0),(0,1,2,3),(3,2,1,0))[group]
        ids = list(range(2*s))
        if order:
            ids.sort(key=lambda i:(i%s,i//s))
        mapping = [lanes[ids.index(i)%len(lanes)] for i in range(2*s)]
        size = 65536
        b.tensors.append(TensorSpec("partials",(2*s,size),"u8"))
        b.add(MacroOp("G","gemm",outputs=("partials",),after=("Entry",)),
              KernelChoice("split","AIC",2*s,len(set(mapping)),split_k=s),mapping,
              [service(20/s+.6,524288//s,size)]*(2*s),
              writes=lambda i:[Slice("partials",size*i,size*(i+1))])
        for lane in lanes:
            q = b.lanes[lane]
            q.sort(key=lambda u: -1 if not u else ids.index(u-1))
        if s>1:
            b.add(MacroOp("R","reduce",inputs=("partials",)),KernelChoice("sum","AIV",2,2),
                  [32+swap,33-swap],[service(.4+.7*s,size*s)]*2,
                  reads=lambda i:[Slice("partials",size*s*i,size*s*(i+1))])
        b.task("Exit",[0],1,["R" if s>1 else "G"])
        return b.finish("COARSE_UNION" if coarse else "EXACT_SET",workspace_limit=524288)
    return b.finish()
