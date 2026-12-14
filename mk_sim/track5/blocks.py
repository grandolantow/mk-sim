"""W8 closed-block research catalog. Control edges model full publication fences.
Only measured geometry is anchored. Non-GEMM service priors and routing are synthetic.
"""
from dataclasses import replace
from functools import lru_cache
from itertools import product
from math import ceil
from .catalog import Builder, add_attention, k14, service
from .ir import EffectSpec, KernelChoice, MacroOp, Slice, TensorSpec
from .backend import prepare, evaluate
from .fitter import load_observations


@lru_cache(None)
def observations():
    return load_observations()[0]


def configs(name):
    return [x for x in observations() if x.name==name]


def change(p, delta):
    # Common family perturbation of compute only. No traffic or layout scaling.
    costs = []
    for op,c in zip(p.graph.ops,p.costs):
        if op.name.endswith(".stress"):
            workers = tuple(replace(w,compute_us=w.compute_us+delta) for w in c.workers)
            c = replace(c,workers=workers)
        costs.append(c)
    return tuple(costs)


@lru_cache(None)
def calibrate(o, extra=0):
    """Invert isolated L1 body span. Treat the ABBA time as a transfer prior."""
    n = o.tiles
    b = Builder()
    _,width,k = o.shape
    b.task(o.name+".stress",[i%32 for i in range(n)],0,read=k*width*33//32//n,
           write=16*width//n,layout=o.layout)
    p = prepare(b.finish())
    def time(t):
        return evaluate(p,costs=change(p,t)).us
    lo,hi = 0.,2*o.us
    floor = time(0)
    if not floor<=time(hi/2)<=time(hi):
        raise ValueError("non-monotone service")
    target = max(floor,o.us)+extra
    for _ in range(30):
        mid = (lo+hi)/2
        if time(mid)<target:
            lo = mid
        else:
            hi = mid
    return hi,floor,"MODEL_CONFLICT" if floor>o.us else "TRANSFER"


def projection(b,name,family,variant,after,group=None,stress=False):
    o = configs(family)[variant]
    group = group or range(32)
    lanes = [group[i%len(group)] for i in range(o.tiles)]
    _,n,k = o.shape
    compute,_,status = calibrate(o)
    choice = KernelChoice(family+(".stress" if stress else ""),"AIC",o.tiles,len(set(lanes)),
                          o.layout,"HYPOTHETICAL",o.tn,o.tk)
    costs = [service(compute,n*k*33//32//o.tiles,16*n//o.tiles,status)]*o.tiles
    b.add(MacroOp(name,family,after=tuple(after),numerical_contract="MXFP8/32 -> BF16"),
          choice,lanes,costs)


def domain(name):
    if name=="B1":
        return list(product(range(8),range(3)))
    if name=="B5":
        return [(0,),(1,)]
    if name=="B2":
        return list(product(range(4),range(6),range(3),range(2)))
    if name=="B3":
        return list(product(range(3),range(3),range(2),range(3),range(2)))
    if name=="B10":
        return list(product((1,0,2),repeat=4))
    if name=="B11":
        return list(product(range(4),range(4),range(3)))
    if name=="B12":
        return list(product(range(2),repeat=4))
    return list(product(range(4),range(3),range(2),range(2),range(2)))


def vector(b,name,after,us,tiles=8,start=32,effect=None):
    b.task(name,range(start,start+tiles),us,after,"AIV")
    if effect:
        b.ops[-1] = replace(b.ops[-1],effects=(effect,))


def state(name,i,mode):
    return EffectSpec(name,i,i+1,mode,"order."+name)


def kda(b,i,prev,key):
    variant,allocation,out,joint = key
    def k(j):
        return f"{i}.K{j:02d}"
    vector(b,k(0),prev,1.6)
    width,f,g = ((32,32,32),(24,4,4),(20,6,6),(16,8,8),(16,12,4),(16,4,12))[allocation]
    if joint:
        partial = k(2)+".partial"
        b.tensors.append(TensorSpec(partial,(6,8,320),"fp32"))
        size = 6*8*320*4//30
        b.add(MacroOp(k(2),"K02-04 joint",outputs=(partial,),after=(k(0),)),
              KernelChoice("FGB","AIC",30,30,split_k=6),range(30),
              [service(2.5,6144*320*33//32//30,size)]*30,
              writes=lambda j:[Slice(partial,j*size,(j+1)*size)])
        b.add(MacroOp(k(5),"K05-06 epilogue",inputs=(partial,)),KernelChoice("reduce","AIV",3,3),
              range(32,35),[service(2.75,size*10)]*3,
              reads=lambda j:[Slice(partial,j*10*size,(j+1)*10*size)])
        beta = fa = ga = k(5)
    else:
        for j,n in ((2,64),(3,128),(4,128)):
            b.task(k(j),range((j-2)*8,(j-1)*8),2.6,[k(0)],read=n*6144*33//32//8)
        vector(b,k(5),[k(3)],1.2)
        vector(b,k(6),[k(4)],1.2,start=40)
        beta,fa,ga = k(2),k(5),k(6)
    projection(b,k(1),"kda_qkv",variant,[k(0)],range(width))
    for j,start,count,dep in ((7,width,f,fa),(8,width+f,g,ga)):
        lanes = [(start+t%count)%32 for t in range(32)]
        b.task(k(j),lanes,1.6,[dep],read=33792,write=4096,layout="PanelNZ" if joint else "ND")
    vector(b,k(9),[k(1)],3.6,effect=state("conv",i,"STATE_UPDATE"))
    vector(b,k(10),[k(9),beta,k(7)],2.5)
    vector(b,k(11),[k(10)],5.4,effect=state("recurrent",i,"STATE_UPDATE"))
    vector(b,k(12),[k(11),k(8)],2.9)
    vector(b,k(13),[k(12)],1.4)
    projection(b,k(14),"kda_o",out,[k(13)])
    vector(b,k(15),[k(9),k(11)],2.1,start=48,effect=state("publication",i,"WRITE"))
    return [k(14),k(15)]


def c8(b,i,prev,key,fan=False,side=False,bias=None):
    qb,kv,qa,out,priority = key
    def c(j):
        return f"{i}.C{j:02d}"
    vector(b,c(0),prev,1.6)
    projection(b,c(1),"c8_q_a",qa,[c(0)])
    vector(b,c(2),[c(1)],1.2)
    vector(b,c(3),[c(2)],1.1)
    def query():
        projection(b,c(4),"c8_q_b",qb,[c(3)],stress=bias=="qb" and qb==2)
        b.task(c(5),range(32),5,[c(4)],read=524288)
    if not priority:
        query()
    projection(b,c(6),"c8_kv_a",kv,[c(0)],stress=bias=="kv" and kv==0)
    vector(b,c(7),[c(6)],2,effect=state("kv",i,"CACHE_SCATTER"))
    b.task(c(8),range(16),4,[c(2)],read=131072)
    vector(b,c(9),[c(0)],2.4,start=48)
    vector(b,c(10),[c(9)],1.2,start=48,effect=state("idx",i,"CACHE_SCATTER"))
    vector(b,c(11),[c(8),c(10)],1.4,start=48)
    if priority:
        query()
    b.task(c(12),range(32),7,[c(11)],read=8960*128//4,layout="NZ")
    vector(b,c(13),[c(12)],4.5,64 if fan else 16)
    vector(b,c(14),[c(13)],3.1)
    end = add_attention(b,c(15),after=[c(5),c(7),c(14)],shift=priority)
    if side:
        vector(b,c(15)+".side",[c(7)],9,16)
    b.task(c(16),range(32),5,[end],read=524288)
    vector(b,c(17),[c(16)],1.6)
    projection(b,c(18),"c8_o",out,[c(17)])
    return [c(18)]+([c(15)+".side"] if side else [])


def expert(b,i,prev,gate,router,down,stress=False):
    prefix = str(i)+"."
    projection(b,prefix+"shared","shared_gate_up",gate,prev,stress=stress and gate>0)
    projection(b,prefix+"down","shared_down",down,[prefix+"shared"])
    o = configs("router")[router]
    b.task(prefix+"route",range(o.tiles),o.us,prev)
    # Synthetic two-rank max-load envelope, explicit per-worker imbalance.
    loads = [11+i%3,5-i%3]
    b.add(MacroOp(prefix+"routed","routed",after=(prefix+"route",)),
          KernelChoice("routed.stress" if stress and router else "routed","AIC",2,2),[0,1],
          [service(n*.85,131072*n) for n in loads])
    vector(b,prefix+"combine",[prefix+"routed",prefix+"down"],2)
    vector(b,prefix+"collective",[prefix+"combine"],3,2,
           effect=state("TP",i,"COLLECTIVE"))
    return [prefix+"collective"]


def decode(name,key):
    if name=="B1":
        return replace(k14(shift=key[0]),counter_policy=("EXACT_SET","COARSE_UNION","FACTORED")[key[1]])
    b = Builder()
    prev = []
    if name=="B2":
        kda(b,0,prev,key)
    elif name=="B3":
        c8(b,0,prev,key)
    elif name=="B5":
        # TK512 vs TK256. Every occurrence of TK256 shares one scenario.
        for i in range(19):
            prev = c8(b,i,prev,(1+key[0],0,1,1,1),bias="qb")
    elif name=="B10":
        for i,v in enumerate(key):
            prev = c8(b,i,prev,(2,v,1,1,1),bias="kv")
    elif name=="B11":
        for i in range(4):
            prev = expert(b,i,prev,*key,stress=True)
    else:
        layers = {"B4":2,"B9":8,"B12":8}.get(name,4)
        for i in range(layers):
            if i:
                vector(b,str(i)+".boundary",prev,1.1)
                prev = [str(i)+".boundary"]
            if i%2:
                prev = c8(b,i//2,prev,(key[1],key[2],key[3],key[1],key[-1]),
                          name=="B7",name=="B8")
            else:
                prev = kda(b,i//2,prev,(key[0],key[1]*2,key[2],key[3]))
            if name in ("B9","B12"):
                prev = expert(b,i,prev,key[0],key[1],key[2],name=="B12")
    policy = "COARSE_UNION" if name=="B7" and key[-1] else "EXACT_SET"
    candidate = b.finish(policy,reuse=name not in ("B2","B3","B4"))
    if name=="B8" and key[0]==3 and key[-1]:
        # Cross-paired side FIFO inversion: LI -> MIX, but MIX waits ahead of LI.
        queues = list(candidate.lane_queues)
        q = list(queues[32])
        mix = b.ids["1.C15.split"][0]
        q.remove(mix)
        q.insert(q.index(b.ids["1.C14"][0]),mix)
        queues[32] = tuple(q)
        candidate = replace(candidate,lane_queues=tuple(queues))
    return candidate


def stress_delta(name,level):
    if name=="B5":
        o = configs("c8_q_b")[2]
        return calibrate(o,level)[0]-calibrate(o)[0]
    return level
