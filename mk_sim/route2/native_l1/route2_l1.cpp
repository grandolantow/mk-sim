// ABI v1. Trusted flat buffers are constructed by native_l1_bridge.pack.
// No fast-math: read then write then local event on equal virtual clocks.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <functional>
#include <limits>
#include <memory>
#include <map>

#include <queue>
#include <tuple>

#include <utility>
#include <vector>

namespace {
using namespace std;
using I = int32_t;
using Event = tuple<double,I,I,I>; // wall, phase, tile, child
using Burst = tuple<double,I,I,double>; // virtual completion, tile, region, size
template<class T> using Heap = priority_queue<T,vector<T>,greater<T>>;
constexpr double inf = numeric_limits<double>::infinity();

// T7-A bytes, cold/default/dirty x default/disable, then disable -> default.
// State 3 has no measured disable -> disable arm.
double transition22(double size,int state,bool bypass) {
    static constexpr double knots[7][8]={
        {4194304, 1.471, 1.4015, 0.9175, 1.633, 0.968, 1.857, 1.435},
        {16777216, 4.586, 5.311, 3.2965, 6.6335, 3.3485, 7.0155, 4.634},
        {33554432, 9.0125, 8.737, 6.477, 13.208, 6.5275, 13.762, 8.681},
        {67108864, 17.0525, 17.0935, 13.217, 26.6795, 13.2845, 27.159, 17.0745},
        {100663296, 25.393, 25.3485, 25.215, 34.506, 52.799, 35.029, 25.6315},
        {134217728, 33.8005, 33.768, 33.841, 42.9685, 62.8615, 43.239, 33.877},
        {237895680, 59.9515, 59.744, 58.2945, 73.1905, 86.094, 73.568, 59.9845}
    };
    if(size<knots[0][0] || size>knots[6][0] || (state==3 && bypass)) return -1.;
    int col=1+2*state+int(bypass);
    for(int i=1;i<7;++i) {
        auto lo=knots[i-1],hi=knots[i];
        if(size<=hi[0]) return lo[col]+(hi[col]-lo[col])*(size-lo[0])/(hi[0]-lo[0]);
    }
    return -1.;
}

// T7-D short and sustained (TB/s, overlap, paired multiplier) per mode/load.
double slowdown22(I mode,I load,double h,double overlap) {
    static constexpr double knots[4][6]={
        {3.5047923416041975, 0.6698972319419514, 1.0813041397323944, 3.6822020639803617, 0.9999486540272928, 1.325551569440911},
        {3.06566478367409, 0.4533682816823089, 1.351753655185359, 3.1686420028805635, 0.9999563231635114, 1.495984863049967},
        {3.032496534111865, 0.6777527224585659, 1.1256309754989264, 3.546321898377421, 0.9999648244148525, 1.6613500735476896},
        {2.9216649714775866, 0.4146566363267855, 1.4366557118620997, 3.1140247878417973, 0.9999685129084421, 1.7725888518026784}
    };
    if(!load) return 1.;
    auto row=knots[2*mode+load-1];
    constexpr double h0=2.606602855;
    double x=0.,y=0.;
    for(int j: {0,3}) {
        double d=(row[j+2]-1)*clamp((h-h0)/(row[j]-h0),0.,1.);
        if(overlap<=row[j+1]) return 1+y+(d-y)*(overlap-x)/(row[j+1]-x);
        x=row[j+1];
        y=d;
    }
    return 1+y;
}

struct LruNode {
    I prev=0, next=0;
    double bytes=0;
    bool live=false, dirty=false;
};

struct Cache {
    // Region zero denotes bypass and also anchors the intrusive list.
    vector<LruNode> nodes;
    double used=0, capacity;
    Cache(double n,I keys):nodes(keys+1),capacity(n){}
    void detach(I key) {
        auto &v=nodes[key];
        nodes[v.prev].next=v.next;
        nodes[v.next].prev=v.prev;
    }
    void append(I key) {
        auto &v=nodes[key];
        v.prev=nodes[0].prev;
        v.next=0;
        nodes[v.prev].next=key;
        nodes[0].prev=key;
    }
    bool hit(I key) {
        if(!nodes[key].live) return false;
        detach(key);
        append(key);
        return true;
    }
    double install(I key,double bytes,bool dirty=false) {
        if(!key || bytes>capacity) return 0;
        if(hit(key)) { nodes[key].dirty |= dirty; return 0; }
        double evicted=0;
        while(used+bytes>capacity && nodes[0].next) {
            I victim=nodes[0].next;
            if(nodes[victim].dirty) evicted+=nodes[victim].bytes;
            used-=nodes[victim].bytes;
            detach(victim);
            nodes[victim].live=false;
        }
        used+=bytes;
        nodes[key]={0,0,bytes,true,dirty};
        append(key);
        return evicted;
    }
};

// Tile columns: physical, endpoints, compute, serial, writes, efficiency,
// side mode, sides[2], dependent tail, IO range, sparse range, strip range,
// barrier, return rank, return tile, delay. Ranges are half-open row indices.
// Recover the low bits of x*x+y*y and of the rounded square root.
// A single libm hypot ulp can survive thousands of events on the critical path.
double service_norm(double x,double y) {
    x=abs(x); y=abs(y);
    if(x<y) swap(x,y);
    if(!y) return x;
    double a=x*x,b=y*y,sum=a+b;
    if(!isnormal(sum)) return hypot(x,y);
    double residual=(a-sum)+b;
    residual+=fma(x,x,-a)+fma(y,y,-b);
    double root=sqrt(sum);
    return root+(fma(-root,root,sum)+residual)/(2*root);
}

struct Input {
    I nr,n;
    const double *p,*tiles;
    const I *offset,*edge;
    const double *io,*sfa,*strip;
    I keys=0;
    bool calibrated=false;
    bool v22=false;
    double *traffic=nullptr;
    const I *families=nullptr;
    const double *scales=nullptr;
    const I *clusters=nullptr;
    const double *edge_wake_us=nullptr;
    const double *tile_counter_us=nullptr;
    bool v23=false;
};
struct State {
    double start=0,arrival=0,visible=0,cache=0,worker=0;
    I pending=0,cursor=0,remaining=0;
};
struct Next {
    double time,read_rate,write_rate;
    I kind;
};

struct Rank {
    Input a;
    I id,waiting=0,completed=0;
    double wall=0,rc=0,wc=0,port=0,first=inf,last=0;
    vector<State> state;
    Heap<Event> events;
    Heap<Burst> reads,writes;
    vector<vector<I>> shared;
    vector<double> available;
    array<int,32> readers{};
    I active_clusters=0;
    void reading(I u,int change) {
        if(!a.calibrated) return;
        auto &count=readers[a.clusters ? a.clusters[u] : u%32];
        if(!count) ++active_clusters;
        count+=change;
        if(!count) --active_clusters;
    }
    vector<unsigned char> early;
    Cache cache;
    vector<unsigned char> previous;

    const double* tile(I u) const { return a.tiles+(size_t(id)*a.n+u)*20; }
    Rank(Input in,I r):a(in),id(r),state(a.n),shared(a.keys+1),early(a.offset[a.n]),cache(a.p[8],a.keys),previous(a.v22?a.keys+1:0) {
        for(I i=0;i<a.offset[a.n];++i) ++state[a.edge[3*i]].pending;
        for(I u=0;u<a.n;++u)
            if(!state[u].pending) events.emplace(tile(u)[0]*a.p[0]+tile(u)[19],0,u,0);
    }
    void release(I v,I width,I edge_idx) {
        auto &s=state[v];
        if(a.v23 && a.edge_wake_us) {
            double delay=edge_idx<0 ? -1. : a.edge_wake_us[edge_idx];
            if(delay<0) s.arrival=max(s.arrival,wall);
            else s.visible=max(s.visible,wall+a.p[2]+delay);
        } else if(width) {
            // v2 uses T2-A controlled fanout deltas above four waiters.
            // Negative v22 wake parameter means the lowered ledger already priced it.
            double delay=a.v22 ? (a.p[3]<0 ? 0. : .050779803092*max(0,width-5)) :
                         a.calibrated ? .0423*max(0,width-4) : a.p[3]*width;
            s.visible=max(s.visible,wall+a.p[2]+delay);
        }
        else s.arrival=max(s.arrival,wall);
        if(--s.pending) return;
        double t=s.arrival+tile(v)[0]*a.p[0];
        if(s.visible>t)
            t=a.p[4]>0 ? t+ceil((s.visible-t)/a.p[4])*a.p[4] : s.visible;
        events.emplace(max(wall,t)+tile(v)[19],0,v,0);
    }
    void publish(I u) {
        ++completed;
        for(I i=a.offset[u];i<a.offset[u+1];++i)
            if(!early[i]) release(a.edge[3*i],a.edge[3*i+1],i);
    }
    void end(I u) {
        if(I(tile(u)[1])&2) last=max(last,wall);
        events.emplace(wall+a.p[1],1,u,0);
    }
    void compute(I u) {
        auto t=tile(u);
        auto &s=state[u];
        double data=max(wall,s.cache)-s.start;
        double scale=a.scales && a.families[u]>=0 ? a.scales[a.families[u]] : 1.;
        double service=service_norm(data,t[2]*scale);
        if(t[12]<t[13]) {
            double cube=0,vec=0;
            for(I i=t[12];i<t[13];++i) {
                auto z=a.sfa+4*i;
                double ready=data*(i+1-t[12])/(t[13]-t[12]);
                double gather=max(vec,ready)+z[0];
                vec=max(cube,gather)+z[1]+z[2];
                cube=vec+z[3];
            }
            service=cube;
        }
        double serial=t[3]*scale;
        if(a.v23 && a.tile_counter_us) serial+=a.tile_counter_us[id*a.n+u];
        double when=s.start+service+serial;
        if(t[14]<t[15] || t[6]) {
            double left=s.start,right=s.start;
            if(t[14]<t[15]) {
                double produced=s.start,work=0;
                
                for(I i=t[14];i<t[15];++i) {
                    auto z=a.strip+4*i;
                    
                    double ready=available[i]<0?wall:available[i];
                    work+=z[1];
                    produced=max(produced+z[1],s.start+service_norm(ready-s.start,work));
                    left=max(left,produced)+z[2];
                    right=max(right,produced)+z[3];
                }
                
            } else if(t[6]==2) {
                left=when+min(t[7],t[9])*scale;
                right=when+min(t[8],t[9])*scale;
            } else {
                left=max(wall,s.start+t[7]*scale);
                right=max(wall,s.start+t[8]*scale);
            }
            when=max({when,left,right});
            for(I i=a.offset[u];i<a.offset[u+1];++i) {
                I mask=a.edge[3*i+2];
                if(!mask) continue;
                double side=mask==2?left:(mask==4?right:max(left,right));
                if(side<when) {
                    early[i]=1;
                    events.emplace(side+a.p[1],2,u,a.edge[3*i]);
                }
            }
        }
        events.emplace(when,3,u,0);
    }
    void remember(I u,I key,double time) {
        for(I i=tile(u)[14];i<tile(u)[15];++i)
            if(I(a.strip[4*i])==key) available[i]=time;
    }
    void enqueue(I u) {
        auto &s=state[u];
        auto t=tile(u);
        while(s.cursor<t[11]) {
            auto z=a.io+3*s.cursor++;
            if(z[2]==2) continue;
            I key=z[0];
            if(a.v22 && key && z[2]!=1) {
                bool bypass=z[2]==3;
                int prior=previous[key];
                if(z[1]<=cache.capacity && !cache.nodes[key].live && prior!=3) prior=0;
                double duration=transition22(z[1],prior,bypass);
                if(duration>=0.) {
                    // Complete the measured read before publishing its new cache state.
                    events.emplace(max(wall,s.cache)+duration,6,u,s.cursor-1);
                    return;
                }
            }
            if(z[2]==3) {
                // Inspect without refreshing LRU. Never merge or allocate a bypass.
                // Only the measured whole 64 MiB probe has a timing anchor.
                if(!a.v22 && key && cache.nodes[key].live && z[1]==67108864.)
                    s.cache=max(s.cache,wall+17.076+9.3505);
                key=0;
            } else if(z[2]==1 || cache.hit(key)) {
                port=max(wall,port)+z[1]/(32*a.p[5]);
                s.worker=max(wall,s.worker)+z[1]/a.p[5];
                s.cache=max(port,s.worker);
                remember(u,key,s.cache);
                --s.remaining;
                continue;
            }
            if(key) {
                auto &users=shared[key];
                users.push_back(u);
                if(users.size()>1) continue;
            }
            reading(u,1);
            reads.emplace(rc+z[1]/t[5],u,key,z[1]);
            break;
        }
    }
    Next next() const {
        double nr=reads.size(),nw=writes.size(),r=a.p[6],w=a.p[7];
        double br=min(r,nr*a.p[5]),bw=min(w,nw*a.p[5]);
        if(a.calibrated) {
            br=min(3880000.,165000.*active_clusters);
            bw=min({3650000.,211000.*nw, 340000.+63000.*nw});
            if(nr && nw) {
                // Without a fixed byte ratio, estimate offered load from
                // active ports. Enforce the same partial-occupancy penalties.
                double pressure=clamp((min(double(active_clusters),nw)-1)/7,0.,1.);
                double share=bw/(br+bw);
                br/=1+pressure*share*share;
                bw/=1+.2*pressure;
                double ceiling=3130000./(1+.32*pressure*max(0.,1.-active_clusters/24.));
                double scale=min(1.,ceiling/(br+bw));
                br*=scale;
                bw*=scale;
            }
        } else if(nr && nw) {
            double x=br/r,y=bw/w,alpha=clamp((r+w)/4000000.-1.,0.,1.);
            double load=max({1.,max(x,y)+alpha*min(x,y),(br+bw)/4000000.});
            br/=load;
            bw/=load;
        }
        if(a.traffic) {
            // Per-rank peak logical B/us and concurrent read clusters/write streams.
            auto out=a.traffic+4*id;
            out[0]=max(out[0],br);
            out[1]=max(out[1],bw);
            out[2]=max(out[2],double(active_clusters));
            out[3]=max(out[3],nw);
        }
        double rr=nr?br/nr:0,wr=nw?bw/nw:0;
        double rt=nr?wall+max(0.,get<0>(reads.top())-rc)/rr:inf;
        double wt=nw?wall+max(0.,get<0>(writes.top())-wc)/wr:inf;
        double et=events.empty()?inf:get<0>(events.top());
        return {min({rt,wt,et}),rr,wr,rt<=min(wt,et)?0:(wt<=et?1:2)};
    }
    bool sync(Next n) const {
        if(!a.p[9] || n.kind!=2) return false;
        auto [time,phase,u,child]=events.top();
        return (phase==0 && tile(u)[16]) || (phase==3 && tile(u)[17]>=0);
    }
    void advance(Next n) {
        rc+=(n.time-wall)*n.read_rate;
        wc+=(n.time-wall)*n.write_rate;
        wall=n.time;
    }
    void local(Next n) {
        advance(n);
        if(n.kind==0) {
            auto [time,u,key,size]=reads.top();
            reads.pop();
            reading(u,-1);
            double dirty=cache.install(key,size);
            if(a.calibrated && dirty) writes.emplace(wc+dirty,-1,0,0.);
            vector<I> users;
            if(key) {
                users.swap(shared[key]);
            }
            enqueue(u);
            auto consume=[&](I v) {
                remember(v,key,wall);
                if(--state[v].remaining==0) compute(v);
            };
            if(key) for(I v:users) consume(v);
            else consume(u);
            return;
        }
        if(n.kind==1) {
            I u=get<1>(writes.top());
            writes.pop();
            if(u<0) return;
            for(I i=tile(u)[10];i<tile(u)[11];++i) {
                auto z=a.io+3*i;
                if(z[2]==2) {
                    if(a.v22 && z[0]) previous[I(z[0])]=2;
                    double dirty=cache.install(I(z[0]),z[1],a.calibrated);
                    if(dirty) writes.emplace(wc+dirty,-1,0,0.);
                }
            }
            end(u);
            return;
        }
        auto [time,phase,u,child]=events.top();
        events.pop();
        auto t=tile(u);
        auto &s=state[u];
        if(phase==0 || phase==4) {
            s.start=wall;
            if(!t[0]) { publish(u); return; }
            if(I(t[1])&1) first=min(first,wall-t[19]);
            if(t[15]>available.size()) available.resize(I(t[15]),-1.);
            s.cursor=t[10];
            for(I i=s.cursor;i<t[11];++i) s.remaining+=a.io[3*i+2]!=2;
            enqueue(u);
            if(!s.remaining) compute(u);
        } else if(phase==6) {
            auto z=a.io+3*child;
            I key=I(z[0]);
            previous[key]=z[2]==3?3:1;
            if(z[2]!=3) cache.install(key,z[1]);
            remember(u,key,wall);
            --s.remaining;
            enqueue(u);
            if(!s.remaining) compute(u);
        } else if(phase==2) release(child,0,-1);
        else if(phase==3 || phase==5) {
            if(t[4]) writes.emplace(wc+t[4],u,0,0.);
            else end(u);
        } else publish(u);
    }
};
using Party = pair<I,I>;
void index_keys(Input &a) {
    I end=0;
    for(I u=0;u<a.nr*a.n;++u) end=max(end,I(a.tiles[20*u+11]));
    for(I i=0;i<end;++i) a.keys=max(a.keys,I(a.io[3*i]));
}
int replay(Input a,double* output) {
    if(!a.keys) index_keys(a);
    vector<Rank> ranks;
    ranks.reserve(a.nr);
    for(I i=0;i<a.nr;++i) ranks.emplace_back(a,i);
    // Only peer tiles need slots. A key is the lower rank/tile of a pair.
    vector<I> slots(a.n*(a.nr+1),-1);
    vector<vector<Party>> arrivals;
    I pending=0;
    vector<Next> heads(a.nr);
    // Advance independent domains to their next barrier or return. A
    // waiting domain may receive an earlier release, so compete by time
    // and rank until the last outstanding rendezvous has resolved.
    auto chunk=[&](I i) {
        Rank &r=ranks[i];
        Next n=r.next();
        while(n.time<inf && !r.waiting && !r.sync(n)) {
            r.local(n);
            n=r.next();
        }
        heads[i]=n;
    };
    for(I i=0;i<a.nr;++i) chunk(i);
    for(;;) {
        I i=0;
        for(I j=1;j<a.nr;++j) if(heads[j].time<heads[i].time) i=j;
        auto n=heads[i];
        if(n.time==inf) break;
        Rank &r=ranks[i];
        if(!r.sync(n)) { r.local(n); chunk(i); continue; }
        r.advance(n);
        auto [time,phase,u,child]=r.events.top();
        r.events.pop();
        ++r.waiting;
        Party here{i,u},there{I(r.tile(u)[17]),I(r.tile(u)[18])};
        I key=phase==0 ? a.nr*a.n+u : min(i*a.n+u,there.first*a.n+there.second);
        if(slots[key]<0) {
            slots[key]=I(arrivals.size());
            arrivals.emplace_back();
            ++pending;
        }
        auto &group=arrivals[slots[key]];
        group.push_back(here);
        if(I(group.size())==(phase==0?a.nr:2)) {
            for(auto [j,v]:group) {
                ranks[j].events.emplace(time,phase==0?4:5,v,0);
                --ranks[j].waiting;
            }
            for(auto party:group) chunk(party.first);
            --pending;
        } else chunk(i);
    }
    if(pending) return 2;
    for(auto &r:ranks) {
        if(r.completed!=a.n || !isfinite(r.first)) return 3;
        output[r.id]=r.last-r.first;
    }
    return 0;
}
} // namespace

extern "C" int32_t route2_l1_v1(int32_t ranks,int32_t nodes,const double* params,
    const double* tiles,const int32_t* offsets,const int32_t* edges,const double* accesses,
    const double* stages,const double* strips,double* output) noexcept {
    if(ranks<=0 || nodes<=0 || !params || !tiles || !offsets || !output) return 1;
    try { return replay({ranks,nodes,params,tiles,offsets,edges,accesses,stages,strips},output); }
    catch(...) { return 4; }
}

// Python pins all borrowed arrays for the lifetime of their handle.
// Mutations are synchronous and occur only between batches.
struct PreparedNative {
    Input input;
    I nf;
};
extern "C" PreparedNative* route2_init(I nr,I n,const double* p,const double* t,
    const I* offsets,const I* edges,const double* io,const double* sparse,const double* strips,
    const I* families,I nf,const I* clusters,I calibrated) noexcept {
    if(nr<=0 || n<=0 || !p || !t || !offsets || nf<0) return nullptr;
    Input a{nr,n,p,t,offsets,edges,io,sparse,strips};
    index_keys(a);
    a.calibrated=calibrated;
    a.families=families;
    a.clusters=clusters;
    return new(nothrow) PreparedNative{a,nf};
}
extern "C" void route2_destroy(PreparedNative* h) { delete h; }
extern "C" void update_edges(PreparedNative* h,const I* off,const I* edges) {
    h->input.offset=off;
    h->input.edge=edges;
}
extern "C" void update_tile_costs(PreparedNative* h,const double* tiles,const double* io,
                                   const double* sparse,const double* strips) {
    auto &a=h->input;
    a.tiles=tiles; a.io=io; a.sfa=sparse; a.strip=strips;
    a.keys=0;
    index_keys(a);
}
extern "C" I eval_coupled_batch(PreparedNative** handles,I count,double* output) noexcept {
    I failure=0;
    #ifdef _OPENMP
    #pragma omp parallel for schedule(static) reduction(max:failure)
    #endif
    for(I i=0;i<count;++i) {
        try {
            auto a=handles[i]->input;
            failure=max(failure,replay(a,output+i*a.nr));
        } catch(...) { failure=4; }
    }
    return failure;
}
extern "C" I eval_stress_batch(PreparedNative* h,I count,const double* scales,double* output) noexcept {
    I failure=0;
    #ifdef _OPENMP
    #pragma omp parallel for schedule(dynamic,1) reduction(max:failure)
    #endif
    for(I i=0;i<count;++i) {
        try {
            auto a=h->input;
            a.scales=scales+i*h->nf;
            failure=max(failure,replay(a,output+i*a.nr));
        } catch(...) { failure=4; }
    }
    return failure;
}


// Additional entry point. No change to the v1 buffer layout or collective replay.
// IDs: src, dst, worker, generation. Phase 0 publishes ready, phase 1 returns ACK.
// Times: release, pre-dispatch delay, put, quiet, receiver release, ACK service.
extern "C" int32_t route2_mailboxes_v21(int32_t count,const int32_t* ids,
                                       const double* times,double* output) noexcept {
    if(count<=0 || !ids || !times || !output) return 1;
    try {
        using Key=std::array<int32_t,5>;
        std::map<Key,double> mailbox;
        for(int32_t i=0;i<count;++i) {
            auto k=ids+4*i;
            auto t=times+6*i;
            for(int j=0;j<6;++j) if(t[j]<0 || !std::isfinite(t[j])) return 1;
            Key ready{k[0],k[1],k[2],k[3],0};
            if(!mailbox.emplace(ready,t[0]+t[1]+t[2]+t[3]).second) return 2;
        }
        for(int32_t i=0;i<count;++i) {
            auto k=ids+4*i;
            auto t=times+6*i;
            Key ready{k[0],k[1],k[2],k[3],0},ack{k[1],k[0],k[2],k[3],1};
            output[2*i]=mailbox.at(ready);
            mailbox[ack]=std::max(t[4],output[2*i])+t[5];
            output[2*i+1]=mailbox.at(ack);
        }
        return 0;
    } catch(...) { return 4; }
}


// Final consumer join for a directed chain and an independent compute branch.
// Output order: arrival from rank zero, unrelated arrival, ACK drain, join.
extern "C" int32_t route2_chain_v21(int32_t count,const int32_t* ids,const double* times,
                                    double branch,double* output) noexcept {
    if(!output || count<=0 || !std::isfinite(branch) || branch<0) return 1;
    try {
        std::vector<double> events(2*std::size_t(count));
        int32_t code=route2_mailboxes_v21(count,ids,times,events.data());
        if(code) return code;
        std::fill(output,output+4,0.);
        for(int32_t i=0;i<count;++i) {
            auto k=ids+4*i;
            if(k[1]!=0) {
                int index=k[0]==0 ? 0 : 1;
                output[index]=std::max(output[index],events[2*i]);
            }
            output[2]=std::max(output[2],events[2*i+1]);
        }
        output[3]=std::max(branch,output[2]);
        return 0;
    } catch(...) { return 4; }
}


// Separate entry point keeps the legacy packed ABI and resident handles unchanged.
extern "C" I route2_l1_v22(I nr,I n,const double* p,const double* tiles,
    const I* offsets,const I* edges,const double* io,const double* sparse,const double* strips,
    const I* clusters,double* traffic,double* output) noexcept {
    if(nr<=0 || n<=0 || !p || !tiles || !offsets || !clusters || !traffic || !output) return 1;
    try {
        Input a{nr,n,p,tiles,offsets,edges,io,sparse,strips};
        a.v22=a.calibrated=true;
        a.clusters=clusters;
        a.traffic=traffic;
        std::fill_n(traffic,4*std::size_t(nr),0.);
        return replay(a,output);
    } catch(...) { return 4; }
}

// Scenario supplied by the caller. Only intra-node peer service is coupled.
extern "C" I route2_mailboxes_v22(I count,const I* ids,const double* times,
    I mode,I load,double h,double overlap,I aic,I aiv,double* output) noexcept {
    if(count<=0 || !ids || !times || !output || mode<0 || mode>1 || load<0 || load>2 ||
       !std::isfinite(h) || h<0 || !std::isfinite(overlap) || overlap<0 || overlap>1 ||
       aic<0 || aic>32 || aiv<0 || aiv>64) return 1;
    try {
        double factor=slowdown22(mode,load,h,overlap);
        std::vector<double> scaled(times,times+6*std::size_t(count));
        for(I i=0;i<count;++i) {
            auto k=ids+4*i;
            if(k[0]!=k[1] && k[0]/8==k[1]/8)
                for(int j: {2,3,5}) scaled[6*i+j]*=factor;
        }
        return route2_mailboxes_v21(count,ids,scaled.data(),output);
    } catch(...) { return 4; }
}


extern "C" I route2_l1_v23(I nr,I n,const double* p,const double* tiles,
    const I* offsets,const I* edges,const double* io,const double* sparse,const double* strips,
    const double* wake,const double* counter,double* output) noexcept {
    if(nr<=0 || n<=0 || !p || !tiles || !offsets || !output || !wake) return 1;
    try {
        Input a{nr,n,p,tiles,offsets,edges,io,sparse,strips};
        a.v23=true;
        a.edge_wake_us=wake;
        a.tile_counter_us=counter;
        return replay(a,output);
    } catch(...) { return 4; }
}

extern "C" PreparedNative* route2_init_v23(I nr,I n,const double* p,const double* tiles,
    const I* offsets,const I* edges,const double* io,const double* sparse,const double* strips,
    const I* families,I nf,const I* clusters,const double* wake,const double* counter) noexcept {
    if(!wake) return nullptr;
    auto h=route2_init(nr,n,p,tiles,offsets,edges,io,sparse,strips,families,nf,clusters,0);
    if(h) {
        h->input.v23=true;
        h->input.edge_wake_us=wake;
        h->input.tile_counter_us=counter;
    }
    return h;
}

extern "C" void update_edges_v23(PreparedNative* h,const I* off,const I* edges,
                                  const double* wake,const double* counter) {
    update_edges(h,off,edges);
    h->input.edge_wake_us=wake;
    h->input.tile_counter_us=counter;
}


// ============================================================================
// IncrementalL0 Native C++ Engine (Additive ABI v1)
// Mirrors mk_sim/route2/incremental_l0.py to < 1e-6 us (exact IEEE-754 order).
// Zero changes to any existing L1/v2.2/v2.3 struct layout or exported symbol.
// ============================================================================

extern "C" {
struct R2IncL0Result {
    double latency_us;
    double makespan_us;
    int32_t topology_nodes;
    int32_t forward_nodes;
    int32_t backward_nodes;
    int32_t status;
};

struct R2IncL0Delta {
    int32_t op;
    int32_t arg0;
    int32_t arg1;
    int32_t arg2;
    double value;
};
} // extern "C"

static_assert(sizeof(R2IncL0Result) == 32, "R2IncL0Result must be 32 bytes");
static_assert(sizeof(R2IncL0Delta) == 24, "R2IncL0Delta must be 24 bytes");

struct R2IncL0Handle {
    static constexpr int32_t STATUS_OK = 0;
    static constexpr int32_t STATUS_ERR_ARG = 1;
    static constexpr int32_t STATUS_ERR_CYCLE = 2;
    static constexpr int32_t STATUS_ERR_RANGE = 3;
    static constexpr int32_t STATUS_ERR_INTERNAL = 4;

    static constexpr int32_t OP_SWAP = 0;
    static constexpr int32_t OP_MOVE = 1;
    static constexpr int32_t OP_SET_DURATION = 2;

    static constexpr int32_t FIELD_SERVICE = 0;
    static constexpr int32_t FIELD_DISPATCH = 1;
    static constexpr int32_t FIELD_NOTIFY = 2;

    struct Adj {
        int32_t node;
        int32_t weight;
        uint8_t fixed;
    };
    struct OwnerPos {
        int32_t lane;
        int32_t pos;
    };
    struct Group {
        std::vector<int32_t> prods;
        std::vector<int32_t> unique_targets;
        std::vector<std::pair<int32_t, int32_t>> pairs;
    };
    struct SavedEdge {
        int32_t u;
        int32_t v;
        int32_t weight;
        uint8_t fixed;
    };

    int32_t n = 0;
    int32_t num_lanes = 0;
    double wake_us = 0.0;
    double wake_per_lane_us = 0.0;

    std::vector<std::vector<int32_t>> queues;
    std::vector<std::vector<OwnerPos>> owners;
    std::vector<int32_t> order;
    std::vector<int32_t> index;

    std::vector<std::vector<Adj>> succ;
    std::vector<std::vector<Adj>> pred;

    std::vector<Group> groups;
    std::vector<std::vector<int32_t>> touch;

    std::vector<double> service;
    std::vector<double> dispatch;
    std::vector<double> notify;
    std::vector<double> start;
    std::vector<double> end;
    std::vector<double> finish;
    std::vector<double> tail;
    std::vector<int32_t> parent;

    std::vector<int32_t> first_nodes;
    std::vector<int32_t> last_nodes;

    std::vector<int32_t> sink_list;
    std::vector<int32_t> sink_pos;

    // Reusable scratch buffers for zero-allocation hot delta paths.
    std::vector<uint32_t> seen_mark;
    uint32_t seen_gen = 1;
    std::vector<uint32_t> rem_mark;
    uint32_t rem_gen = 1;
    std::vector<uint32_t> first_mark;
    std::vector<int32_t> first_pos;
    uint32_t first_gen = 1;
    std::vector<uint32_t> grp_mark;
    uint32_t grp_gen = 1;
    std::vector<uint32_t> src_mark;
    uint32_t src_gen = 1;

    std::vector<int32_t> repair_deg;
    std::vector<int32_t> repair_q;
    std::vector<int32_t> repair_out;
    std::vector<std::pair<int32_t, int32_t>> heap_buf;
    std::vector<int32_t> dirty_fwd;
    std::vector<int32_t> dirty_bwd;
    std::vector<SavedEdge> removed_buf;
    std::vector<std::pair<int32_t, int32_t>> added_buf;
    std::vector<std::pair<int32_t, int32_t>> changed_buf;

    int32_t last_topo_nodes = 0;
    int32_t last_fwd_nodes = 0;
    int32_t last_bwd_nodes = 0;
    bool save_probe_order = false;
    int32_t probe_order_lo = 0;
    std::vector<int32_t> probe_saved_order;

    static uint32_t next_gen(std::vector<uint32_t>& marks, uint32_t& gen) noexcept {
        ++gen;
        if (gen == 0) {
            std::fill(marks.begin(), marks.end(), 0u);
            gen = 1;
        }
        return gen;
    }

    static Adj* find_edge(std::vector<Adj>& adj, int32_t target) noexcept {
        for (auto& e : adj) {
            if (e.node == target) return &e;
        }
        return nullptr;
    }

    static bool erase_edge(std::vector<Adj>& adj, int32_t target) noexcept {
        for (size_t i = 0; i < adj.size(); ++i) {
            if (adj[i].node == target) {
                adj.erase(adj.begin() + static_cast<std::vector<Adj>::difference_type>(i));
                return true;
            }
        }
        return false;
    }

    int32_t find_pos(int32_t u, int32_t lane) const noexcept {
        for (const auto& op : owners[static_cast<size_t>(u)]) {
            if (op.lane == lane) return op.pos;
        }
        return -1;
    }

    void set_pos(int32_t u, int32_t lane, int32_t new_pos) noexcept {
        for (auto& op : owners[static_cast<size_t>(u)]) {
            if (op.lane == lane) {
                op.pos = new_pos;
                return;
            }
        }
    }

    void update_sink(int32_t u) {
        const size_t su = static_cast<size_t>(u);
        const bool should_be_sink = succ[su].empty();
        const int32_t pos = sink_pos[su];
        if (should_be_sink && pos < 0) {
            sink_pos[su] = static_cast<int32_t>(sink_list.size());
            sink_list.push_back(u);
        } else if (!should_be_sink && pos >= 0) {
            const int32_t last_u = sink_list.back();
            sink_list[static_cast<size_t>(pos)] = last_u;
            sink_pos[static_cast<size_t>(last_u)] = pos;
            sink_list.pop_back();
            sink_pos[su] = -1;
        }
    }

    void rebuild_sinks() {
        sink_list.clear();
        sink_pos.assign(static_cast<size_t>(n), -1);
        for (int32_t u = 0; u < n; ++u) {
            if (succ[static_cast<size_t>(u)].empty()) {
                sink_pos[static_cast<size_t>(u)] = static_cast<int32_t>(sink_list.size());
                sink_list.push_back(u);
            }
        }
    }

    bool step_forward(int32_t v) noexcept {
        const size_t sv = static_cast<size_t>(v);
        double plain = 0.0;
        double visible = 0.0;
        int32_t par = -1;
        int32_t pub = -1;
        for (const auto& pe : pred[sv]) {
            const int32_t u = pe.node;
            const double fu = finish[static_cast<size_t>(u)];
            if (pe.weight > 0) {
                const double t = (fu + wake_us) + (wake_per_lane_us * static_cast<double>(pe.weight));
                if (t > visible) {
                    visible = t;
                    pub = u;
                }
            } else if (fu > plain) {
                plain = fu;
                par = u;
            }
        }
        const double ready = plain + dispatch[sv];
        if (visible > ready) {
            parent[sv] = pub;
            start[sv] = visible;
        } else {
            parent[sv] = par;
            start[sv] = ready;
        }
        end[sv] = start[sv] + service[sv];
        const double old_f = finish[sv];
        finish[sv] = end[sv] + notify[sv];
        return old_f != finish[sv];
    }

    bool step_backward(int32_t u) noexcept {
        const size_t su = static_cast<size_t>(u);
        const double old_t = tail[su];
        double rest = 0.0;
        for (const auto& se : succ[su]) {
            const size_t sv = static_cast<size_t>(se.node);
            const double edge_us = se.weight > 0
                ? (wake_us + wake_per_lane_us * static_cast<double>(se.weight))
                : dispatch[sv];
            const double cand = tail[sv] + edge_us;
            if (cand > rest) rest = cand;
        }
        tail[su] = (service[su] + notify[su]) + rest;
        return old_t != tail[su];
    }

    int32_t propagate(const std::vector<int32_t>& dirty, bool reverse) {
        const uint32_t gen = next_gen(seen_mark, seen_gen);
        heap_buf.clear();
        int32_t count = 0;
        const int32_t sign = reverse ? -1 : 1;
        const std::greater<std::pair<int32_t, int32_t>> cmp{};

        auto push_node = [&](int32_t u) {
            const size_t su = static_cast<size_t>(u);
            if (seen_mark[su] != gen) {
                seen_mark[su] = gen;
                ++count;
                heap_buf.emplace_back(sign * index[su], u);
                std::push_heap(heap_buf.begin(), heap_buf.end(), cmp);
            }
        };

        for (int32_t u : dirty) {
            push_node(u);
        }

        while (!heap_buf.empty()) {
            std::pop_heap(heap_buf.begin(), heap_buf.end(), cmp);
            const int32_t u = heap_buf.back().second;
            heap_buf.pop_back();
            if (reverse) {
                if (step_backward(u)) {
                    for (const auto& pe : pred[static_cast<size_t>(u)]) {
                        push_node(pe.node);
                    }
                }
            } else {
                if (step_forward(u)) {
                    for (const auto& se : succ[static_cast<size_t>(u)]) {
                        push_node(se.node);
                    }
                }
            }
        }
        return count;
    }

    bool compute_full_topo(std::vector<int32_t>& out_order) {
        std::vector<int32_t> deg(static_cast<size_t>(n), 0);
        repair_q.clear();
        out_order.clear();
        out_order.reserve(static_cast<size_t>(n));
        for (int32_t v = 0; v < n; ++v) {
            const int32_t d = static_cast<int32_t>(pred[static_cast<size_t>(v)].size());
            deg[static_cast<size_t>(v)] = d;
            if (d == 0) repair_q.push_back(v);
        }
        size_t head = 0;
        while (head < repair_q.size()) {
            const int32_t u = repair_q[head++];
            out_order.push_back(u);
            for (const auto& se : succ[static_cast<size_t>(u)]) {
                int32_t& dv = deg[static_cast<size_t>(se.node)];
                if (--dv == 0) repair_q.push_back(se.node);
            }
        }
        return static_cast<int32_t>(out_order.size()) == n;
    }

    int32_t repair_block(int32_t a, int32_t b) {
        const int32_t lo = index[static_cast<size_t>(a)];
        const int32_t hi = index[static_cast<size_t>(b)];
        if (lo > hi) return -1;
        const int32_t len = hi - lo + 1;
        repair_deg.assign(static_cast<size_t>(len), 0);
        repair_q.clear();
        repair_out.clear();
        repair_out.reserve(static_cast<size_t>(len));

        for (int32_t k = 0; k < len; ++k) {
            const int32_t v = order[static_cast<size_t>(lo + k)];
            int32_t d = 0;
            for (const auto& pe : pred[static_cast<size_t>(v)]) {
                const int32_t idx_u = index[static_cast<size_t>(pe.node)];
                if (idx_u >= lo && idx_u <= hi) ++d;
            }
            repair_deg[static_cast<size_t>(k)] = d;
            if (d == 0) repair_q.push_back(v);
        }

        size_t head = 0;
        while (head < repair_q.size()) {
            const int32_t u = repair_q[head++];
            repair_out.push_back(u);
            for (const auto& se : succ[static_cast<size_t>(u)]) {
                const int32_t v = se.node;
                const int32_t idx_v = index[static_cast<size_t>(v)];
                if (idx_v >= lo && idx_v <= hi) {
                    int32_t& dv = repair_deg[static_cast<size_t>(idx_v - lo)];
                    if (--dv == 0) repair_q.push_back(v);
                }
            }
        }

        if (static_cast<int32_t>(repair_out.size()) != len) return -1;
        if (save_probe_order) {
            probe_order_lo = lo;
            probe_saved_order.assign(order.begin() + lo, order.begin() + hi + 1);
        }
        for (int32_t k = 0; k < len; ++k) {
            const int32_t v = repair_out[static_cast<size_t>(k)];
            order[static_cast<size_t>(lo + k)] = v;
            index[static_cast<size_t>(v)] = lo + k;
        }
        return len;
    }

    void update_group_weights(int32_t gid) {
        const auto& grp = groups[static_cast<size_t>(gid)];
        const uint32_t rgen = next_gen(rem_mark, rem_gen);
        const uint32_t fgen = next_gen(first_mark, first_gen);
        int32_t first_count = 0;

        for (int32_t v : grp.unique_targets) {
            const auto& v_owners = owners[static_cast<size_t>(v)];
            bool covered = false;
            if (!grp.prods.empty() && !v_owners.empty()) {
                covered = true;
                for (const auto& op : v_owners) {
                    const int32_t l = op.lane;
                    const int32_t pv = op.pos;
                    for (int32_t u : grp.prods) {
                        const int32_t pu = find_pos(u, l);
                        if (pu < 0 || pu >= pv) {
                            covered = false;
                            break;
                        }
                    }
                    if (!covered) break;
                }
            }
            if (covered) continue;
            rem_mark[static_cast<size_t>(v)] = rgen;
            for (const auto& op : v_owners) {
                const size_t sl = static_cast<size_t>(op.lane);
                if (first_mark[sl] != fgen) {
                    first_mark[sl] = fgen;
                    first_pos[sl] = op.pos;
                    ++first_count;
                } else if (op.pos < first_pos[sl]) {
                    first_pos[sl] = op.pos;
                }
            }
        }

        const int32_t w_phys = std::min<int32_t>(96, first_count);
        for (const auto& jp : grp.pairs) {
            const int32_t j = jp.first;
            const int32_t v = jp.second;
            bool keep = false;
            if (rem_mark[static_cast<size_t>(v)] == rgen) {
                const auto& v_owners = owners[static_cast<size_t>(v)];
                if (v_owners.empty()) {
                    keep = true;
                } else {
                    for (const auto& op : v_owners) {
                        const size_t sl = static_cast<size_t>(op.lane);
                        if (first_mark[sl] == fgen && first_pos[sl] == op.pos) {
                            keep = true;
                            break;
                        }
                    }
                }
            }
            const int32_t new_w = keep ? w_phys : 0;
            Adj* se = find_edge(succ[static_cast<size_t>(j)], v);
            if (se && se->weight != new_w) {
                se->weight = new_w;
                Adj* pe = find_edge(pred[static_cast<size_t>(v)], j);
                if (pe) pe->weight = new_w;
                changed_buf.emplace_back(j, v);
            }
        }
    }

    double compute_makespan_us() const noexcept {
        double mx = 0.0;
        for (int32_t s : sink_list) {
            const double f = finish[static_cast<size_t>(s)];
            if (f > mx) mx = f;
        }
        return mx;
    }

    double compute_latency_us() const noexcept {
        double max_end = 0.0;
        if (!last_nodes.empty()) {
            max_end = end[static_cast<size_t>(last_nodes[0])];
            for (size_t i = 1; i < last_nodes.size(); ++i) {
                const double e = end[static_cast<size_t>(last_nodes[i])];
                if (e > max_end) max_end = e;
            }
        } else if (n > 0) {
            max_end = end[0];
            for (int32_t u = 1; u < n; ++u) {
                const double e = end[static_cast<size_t>(u)];
                if (e > max_end) max_end = e;
            }
        }
        double min_start = 0.0;
        if (!first_nodes.empty()) {
            min_start = start[static_cast<size_t>(first_nodes[0])];
            for (size_t i = 1; i < first_nodes.size(); ++i) {
                const double s = start[static_cast<size_t>(first_nodes[i])];
                if (s < min_start) min_start = s;
            }
        }
        return max_end - min_start;
    }

    void fill_result(R2IncL0Result* out, int32_t status,
                     int32_t topo_n, int32_t fwd_n, int32_t bwd_n) const noexcept {
        if (!out) return;
        out->latency_us = compute_latency_us();
        out->makespan_us = compute_makespan_us();
        out->topology_nodes = topo_n;
        out->forward_nodes = fwd_n;
        out->backward_nodes = bwd_n;
        out->status = status;
    }

    bool shared_other_lane_adjacent(int32_t u, int32_t v, int32_t skip_lane) const noexcept {
        for (const auto& op : owners[static_cast<size_t>(u)]) {
            if (op.lane != skip_lane) {
                if (find_pos(v, op.lane) == op.pos + 1) return true;
            }
        }
        return false;
    }

    int32_t apply_queue_edges_and_propagate(
        int32_t lane,
        const std::pair<int32_t, int32_t> rem_pairs[3],
        const std::pair<int32_t, int32_t> add_pairs[3],
        int32_t repair_lo_node,
        int32_t repair_hi_node,
        int32_t touched_lo_pos,
        int32_t touched_hi_pos,
        bool is_swap,
        int32_t src_pos,
        int32_t dst_pos,
        R2IncL0Result* out) {
        removed_buf.clear();
        added_buf.clear();
        for (int k = 0; k < 3; ++k) {
            const int32_t u = rem_pairs[k].first;
            const int32_t v = rem_pairs[k].second;
            if (u < 0 || v < 0) continue;
            Adj* se = find_edge(succ[static_cast<size_t>(u)], v);
            if (!se || se->fixed) continue;
            if (shared_other_lane_adjacent(u, v, lane)) continue;
            removed_buf.push_back({u, v, se->weight, se->fixed});
            erase_edge(succ[static_cast<size_t>(u)], v);
            erase_edge(pred[static_cast<size_t>(v)], u);
        }
        for (int k = 0; k < 3; ++k) {
            const int32_t u = add_pairs[k].first;
            const int32_t v = add_pairs[k].second;
            if (u >= 0 && v >= 0 && !find_edge(succ[static_cast<size_t>(u)], v)) {
                succ[static_cast<size_t>(u)].push_back({v, 0, 0});
                pred[static_cast<size_t>(v)].push_back({u, 0, 0});
                added_buf.emplace_back(u, v);
            }
        }

        const int32_t block = repair_block(repair_lo_node, repair_hi_node);
        if (block < 0) {
            for (const auto& e : added_buf) {
                erase_edge(succ[static_cast<size_t>(e.first)], e.second);
                erase_edge(pred[static_cast<size_t>(e.second)], e.first);
            }
            for (const auto& e : removed_buf) {
                succ[static_cast<size_t>(e.u)].push_back({e.v, e.weight, e.fixed});
                pred[static_cast<size_t>(e.v)].push_back({e.u, e.weight, e.fixed});
            }
            fill_result(out, STATUS_ERR_CYCLE, 0, 0, 0);
            return STATUS_ERR_CYCLE;
        }

        auto& q = queues[static_cast<size_t>(lane)];
        if (is_swap) {
            const int32_t a = q[static_cast<size_t>(src_pos)];
            const int32_t b = q[static_cast<size_t>(src_pos + 1)];
            q[static_cast<size_t>(src_pos)] = b;
            q[static_cast<size_t>(src_pos + 1)] = a;
            set_pos(a, lane, src_pos + 1);
            set_pos(b, lane, src_pos);
        } else {
            if (src_pos < dst_pos) {
                std::rotate(q.begin() + src_pos, q.begin() + src_pos + 1, q.begin() + dst_pos + 1);
            } else {
                std::rotate(q.begin() + dst_pos, q.begin() + src_pos, q.begin() + src_pos + 1);
            }
            for (int32_t p = touched_lo_pos; p <= touched_hi_pos; ++p) {
                set_pos(q[static_cast<size_t>(p)], lane, p);
            }
        }

        changed_buf.clear();
        for (const auto& e : removed_buf) changed_buf.emplace_back(e.u, e.v);
        for (const auto& e : added_buf) changed_buf.emplace_back(e.first, e.second);

        if (!groups.empty()) {
            const uint32_t ggen = next_gen(grp_mark, grp_gen);
            for (int32_t p = touched_lo_pos; p <= touched_hi_pos; ++p) {
                const int32_t node = q[static_cast<size_t>(p)];
                for (int32_t gid : touch[static_cast<size_t>(node)]) {
                    if (grp_mark[static_cast<size_t>(gid)] != ggen) {
                        grp_mark[static_cast<size_t>(gid)] = ggen;
                        update_group_weights(gid);
                    }
                }
            }
        }

        dirty_fwd.clear();
        dirty_bwd.clear();
        const uint32_t sgen = next_gen(src_mark, src_gen);
        for (const auto& e : changed_buf) {
            dirty_fwd.push_back(e.second);
            const size_t su = static_cast<size_t>(e.first);
            if (src_mark[su] != sgen) {
                src_mark[su] = sgen;
                dirty_bwd.push_back(e.first);
                update_sink(e.first);
            }
        }

        const int32_t fwd_n = propagate(dirty_fwd, false);
        const int32_t bwd_n = propagate(dirty_bwd, true);
        last_topo_nodes = block;
        last_fwd_nodes = fwd_n;
        last_bwd_nodes = bwd_n;
        fill_result(out, STATUS_OK, block, fwd_n, bwd_n);
        return STATUS_OK;
    }

    int32_t do_swap(int32_t lane, int32_t pos, R2IncL0Result* out) {
        if (lane < 0 || lane >= num_lanes) {
            fill_result(out, STATUS_ERR_RANGE, 0, 0, 0);
            return STATUS_ERR_RANGE;
        }
        const auto& q = queues[static_cast<size_t>(lane)];
        const int32_t qlen = static_cast<int32_t>(q.size());
        if (pos < 0 || pos >= qlen - 1) {
            fill_result(out, STATUS_ERR_RANGE, 0, 0, 0);
            return STATUS_ERR_RANGE;
        }
        const int32_t a = q[static_cast<size_t>(pos)];
        const int32_t b = q[static_cast<size_t>(pos + 1)];
        const int32_t prev = pos > 0 ? q[static_cast<size_t>(pos - 1)] : -1;
        const int32_t next = pos + 2 < qlen ? q[static_cast<size_t>(pos + 2)] : -1;
        const std::pair<int32_t, int32_t> rem_pairs[3] = {{prev, a}, {a, b}, {b, next}};
        const std::pair<int32_t, int32_t> add_pairs[3] = {{prev, b}, {b, a}, {a, next}};
        return apply_queue_edges_and_propagate(
            lane, rem_pairs, add_pairs, a, b, pos, pos + 1, true, pos, pos + 1, out);
    }

    int32_t do_move(int32_t lane, int32_t src, int32_t dst, R2IncL0Result* out) {
        if (lane < 0 || lane >= num_lanes) {
            fill_result(out, STATUS_ERR_RANGE, 0, 0, 0);
            return STATUS_ERR_RANGE;
        }
        const auto& q = queues[static_cast<size_t>(lane)];
        const int32_t qlen = static_cast<int32_t>(q.size());
        if (src < 0 || src >= qlen || dst < 0 || dst >= qlen) {
            fill_result(out, STATUS_ERR_RANGE, 0, 0, 0);
            return STATUS_ERR_RANGE;
        }
        if (src == dst) {
            last_topo_nodes = 0;
            last_fwd_nodes = 0;
            last_bwd_nodes = 0;
            fill_result(out, STATUS_OK, 0, 0, 0);
            return STATUS_OK;
        }
        if (dst == src + 1) return do_swap(lane, src, out);
        if (src == dst + 1) return do_swap(lane, dst, out);

        const int32_t u = q[static_cast<size_t>(src)];
        if (src < dst) {
            const int32_t p = src > 0 ? q[static_cast<size_t>(src - 1)] : -1;
            const int32_t n1 = q[static_cast<size_t>(src + 1)];
            const int32_t d0 = q[static_cast<size_t>(dst)];
            const int32_t d1 = dst + 1 < qlen ? q[static_cast<size_t>(dst + 1)] : -1;
            const std::pair<int32_t, int32_t> rem_pairs[3] = {{p, u}, {u, n1}, {d0, d1}};
            const std::pair<int32_t, int32_t> add_pairs[3] = {{p, n1}, {d0, u}, {u, d1}};
            return apply_queue_edges_and_propagate(
                lane, rem_pairs, add_pairs, u, d0, src, dst, false, src, dst, out);
        } else {
            const int32_t dp = dst > 0 ? q[static_cast<size_t>(dst - 1)] : -1;
            const int32_t d0 = q[static_cast<size_t>(dst)];
            const int32_t p = q[static_cast<size_t>(src - 1)];
            const int32_t n1 = src + 1 < qlen ? q[static_cast<size_t>(src + 1)] : -1;
            const std::pair<int32_t, int32_t> rem_pairs[3] = {{dp, d0}, {p, u}, {u, n1}};
            const std::pair<int32_t, int32_t> add_pairs[3] = {{dp, u}, {u, d0}, {p, n1}};
            return apply_queue_edges_and_propagate(
                lane, rem_pairs, add_pairs, d0, u, dst, src, false, src, dst, out);
        }
    }

    int32_t do_set_duration(int32_t node, int32_t field, double val, R2IncL0Result* out) {
        if (node < 0 || node >= n) {
            fill_result(out, STATUS_ERR_RANGE, 0, 0, 0);
            return STATUS_ERR_RANGE;
        }
        if (field < FIELD_SERVICE || field > FIELD_NOTIFY || !std::isfinite(val) || val < 0.0) {
            fill_result(out, STATUS_ERR_ARG, 0, 0, 0);
            return STATUS_ERR_ARG;
        }
        const size_t sn = static_cast<size_t>(node);
        if (field == FIELD_SERVICE) {
            service[sn] = val;
        } else if (field == FIELD_DISPATCH) {
            dispatch[sn] = val;
        } else {
            notify[sn] = val;
        }
        dirty_fwd.clear();
        dirty_fwd.push_back(node);
        dirty_bwd.clear();
        if (field == FIELD_DISPATCH) {
            for (const auto& pe : pred[sn]) {
                dirty_bwd.push_back(pe.node);
            }
        } else {
            dirty_bwd.push_back(node);
        }
        const int32_t fwd_n = propagate(dirty_fwd, false);
        const int32_t bwd_n = propagate(dirty_bwd, true);
        last_topo_nodes = 0;
        last_fwd_nodes = fwd_n;
        last_bwd_nodes = bwd_n;
        fill_result(out, STATUS_OK, 0, fwd_n, bwd_n);
        return STATUS_OK;
    }

    int32_t do_eval_full(bool rebuild_topo, R2IncL0Result* out) {
        int32_t topo_n = 0;
        if (rebuild_topo) {
            std::vector<int32_t> new_order;
            if (!compute_full_topo(new_order)) {
                fill_result(out, STATUS_ERR_CYCLE, 0, 0, 0);
                return STATUS_ERR_CYCLE;
            }
            order.swap(new_order);
            for (int32_t i = 0; i < n; ++i) {
                index[static_cast<size_t>(order[static_cast<size_t>(i)])] = i;
            }
            topo_n = n;
        }
        for (int32_t i = 0; i < n; ++i) {
            step_forward(order[static_cast<size_t>(i)]);
        }
        for (int32_t i = n - 1; i >= 0; --i) {
            step_backward(order[static_cast<size_t>(i)]);
        }
        rebuild_sinks();
        last_topo_nodes = topo_n;
        last_fwd_nodes = n;
        last_bwd_nodes = n;
        fill_result(out, STATUS_OK, topo_n, n, n);
        return STATUS_OK;
    }
};

extern "C" R2IncL0Handle* r2_inc_l0_create(
    int32_t n,
    int32_t num_lanes,
    const int32_t* lane_offsets,
    const int32_t* lane_nodes,
    const int32_t* order,
    const int32_t* succ_offsets,
    const int32_t* succ_nodes,
    const int32_t* succ_weights,
    const int32_t* succ_fixed,
    int32_t num_groups,
    const int32_t* group_prod_offsets,
    const int32_t* group_prods,
    const int32_t* group_pair_offsets,
    const int32_t* group_pair_joins,
    const int32_t* group_pair_targets,
    const double* service_us,
    const double* dispatch_us,
    const double* notify_us,
    double wake_us,
    double wake_per_lane_us,
    int32_t num_first,
    const int32_t* first_nodes,
    int32_t num_last,
    const int32_t* last_nodes) noexcept {
    if (n <= 0 || num_lanes < 0 || num_groups < 0 || num_first < 0 || num_last < 0) return nullptr;
    if (!succ_offsets || !service_us || !dispatch_us || !notify_us) return nullptr;
    if (num_lanes > 0 && !lane_offsets) return nullptr;
    if (num_first > 0 && !first_nodes) return nullptr;
    if (num_last > 0 && !last_nodes) return nullptr;
    if (!std::isfinite(wake_us) || wake_us < 0.0 ||
        !std::isfinite(wake_per_lane_us) || wake_per_lane_us < 0.0) return nullptr;
    if (num_groups > 0 && (!group_prod_offsets || !group_pair_offsets)) return nullptr;

    try {
        auto h = std::make_unique<R2IncL0Handle>();
        const size_t sn = static_cast<size_t>(n);
        const size_t sl = static_cast<size_t>(num_lanes);
        h->n = n;
        h->num_lanes = num_lanes;
        h->wake_us = wake_us;
        h->wake_per_lane_us = wake_per_lane_us;

        h->queues.resize(sl);
        h->owners.resize(sn);
        if (num_lanes > 0) {
            if (lane_offsets[0] != 0) return nullptr;
            const int32_t total_q = lane_offsets[num_lanes];
            if (total_q < 0 || (total_q > 0 && !lane_nodes)) return nullptr;
            for (int32_t l = 0; l < num_lanes; ++l) {
                const int32_t lo = lane_offsets[l];
                const int32_t hi = lane_offsets[l + 1];
                if (lo < 0 || hi < lo) return nullptr;
                auto& q = h->queues[static_cast<size_t>(l)];
                q.reserve(static_cast<size_t>(hi - lo));
                for (int32_t p = lo; p < hi; ++p) {
                    const int32_t u = lane_nodes[p];
                    if (u < 0 || u >= n) return nullptr;
                    if (h->find_pos(u, l) >= 0) return nullptr;
                    h->owners[static_cast<size_t>(u)].push_back({l, p - lo});
                    q.push_back(u);
                }
            }
        }

        if (succ_offsets[0] != 0) return nullptr;
        const int32_t total_e = succ_offsets[n];
        if (total_e < 0 || (total_e > 0 && !succ_nodes)) return nullptr;
        h->succ.resize(sn);
        h->pred.resize(sn);
        for (int32_t u = 0; u < n; ++u) {
            const int32_t lo = succ_offsets[u];
            const int32_t hi = succ_offsets[u + 1];
            if (lo < 0 || hi < lo) return nullptr;
            auto& su = h->succ[static_cast<size_t>(u)];
            su.reserve(static_cast<size_t>(hi - lo));
            for (int32_t ei = lo; ei < hi; ++ei) {
                const int32_t v = succ_nodes[ei];
                if (v < 0 || v >= n || v == u) return nullptr;
                const int32_t w = succ_weights ? succ_weights[ei] : 0;
                if (w < 0) return nullptr;
                const uint8_t fx = (succ_fixed && succ_fixed[ei] != 0) ? 1u : 0u;
                su.push_back({v, w, fx});
                h->pred[static_cast<size_t>(v)].push_back({u, w, fx});
            }
        }

        h->order.resize(sn);
        h->index.assign(sn, -1);
        if (order) {
            for (int32_t i = 0; i < n; ++i) {
                const int32_t u = order[i];
                if (u < 0 || u >= n || h->index[static_cast<size_t>(u)] >= 0) return nullptr;
                h->order[static_cast<size_t>(i)] = u;
                h->index[static_cast<size_t>(u)] = i;
            }
            for (int32_t u = 0; u < n; ++u) {
                const int32_t iu = h->index[static_cast<size_t>(u)];
                for (const auto& se : h->succ[static_cast<size_t>(u)]) {
                    if (iu >= h->index[static_cast<size_t>(se.node)]) return nullptr;
                }
            }
        } else {
            if (!h->compute_full_topo(h->order)) return nullptr;
            for (int32_t i = 0; i < n; ++i) {
                h->index[static_cast<size_t>(h->order[static_cast<size_t>(i)])] = i;
            }
        }

        h->service.resize(sn);
        h->dispatch.resize(sn);
        h->notify.resize(sn);
        for (int32_t u = 0; u < n; ++u) {
            const size_t su = static_cast<size_t>(u);
            if (!std::isfinite(service_us[u]) || service_us[u] < 0.0 ||
                !std::isfinite(dispatch_us[u]) || dispatch_us[u] < 0.0 ||
                !std::isfinite(notify_us[u]) || notify_us[u] < 0.0) return nullptr;
            h->service[su] = service_us[u];
            h->dispatch[su] = dispatch_us[u];
            h->notify[su] = notify_us[u];
        }

        h->first_nodes.reserve(static_cast<size_t>(num_first));
        for (int32_t i = 0; i < num_first; ++i) {
            if (first_nodes[i] < 0 || first_nodes[i] >= n) return nullptr;
            h->first_nodes.push_back(first_nodes[i]);
        }
        h->last_nodes.reserve(static_cast<size_t>(num_last));
        for (int32_t i = 0; i < num_last; ++i) {
            if (last_nodes[i] < 0 || last_nodes[i] >= n) return nullptr;
            h->last_nodes.push_back(last_nodes[i]);
        }

        h->seen_mark.assign(sn, 0u);
        h->rem_mark.assign(sn, 0u);
        h->src_mark.assign(sn, 0u);
        h->first_mark.assign(sl, 0u);
        h->first_pos.assign(sl, 0);

        h->groups.resize(static_cast<size_t>(num_groups));
        h->touch.resize(sn);
        h->grp_mark.assign(static_cast<size_t>(num_groups), 0u);
        if (num_groups > 0) {
            if (group_prod_offsets[0] != 0 || group_pair_offsets[0] != 0) return nullptr;
            const int32_t tot_p = group_prod_offsets[num_groups];
            const int32_t tot_jp = group_pair_offsets[num_groups];
            if (tot_p < 0 || (tot_p > 0 && !group_prods)) return nullptr;
            if (tot_jp < 0 || (tot_jp > 0 && (!group_pair_joins || !group_pair_targets))) return nullptr;
            for (int32_t g = 0; g < num_groups; ++g) {
                auto& grp = h->groups[static_cast<size_t>(g)];
                const int32_t plo = group_prod_offsets[g];
                const int32_t phi = group_prod_offsets[g + 1];
                const int32_t jlo = group_pair_offsets[g];
                const int32_t jhi = group_pair_offsets[g + 1];
                if (plo < 0 || phi < plo || jlo < 0 || jhi < jlo) return nullptr;
                const uint32_t tgen = R2IncL0Handle::next_gen(h->seen_mark, h->seen_gen);
                const uint32_t ugen = R2IncL0Handle::next_gen(h->rem_mark, h->rem_gen);
                grp.prods.reserve(static_cast<size_t>(phi - plo));
                for (int32_t i = plo; i < phi; ++i) {
                    const int32_t u = group_prods[i];
                    if (u < 0 || u >= n) return nullptr;
                    grp.prods.push_back(u);
                    if (h->seen_mark[static_cast<size_t>(u)] != tgen) {
                        h->seen_mark[static_cast<size_t>(u)] = tgen;
                        h->touch[static_cast<size_t>(u)].push_back(g);
                    }
                }
                grp.pairs.reserve(static_cast<size_t>(jhi - jlo));
                for (int32_t i = jlo; i < jhi; ++i) {
                    const int32_t j = group_pair_joins[i];
                    const int32_t v = group_pair_targets[i];
                    if (j < 0 || j >= n || v < 0 || v >= n) return nullptr;
                    grp.pairs.emplace_back(j, v);
                    if (h->rem_mark[static_cast<size_t>(v)] != ugen) {
                        h->rem_mark[static_cast<size_t>(v)] = ugen;
                        grp.unique_targets.push_back(v);
                    }
                    if (h->seen_mark[static_cast<size_t>(v)] != tgen) {
                        h->seen_mark[static_cast<size_t>(v)] = tgen;
                        h->touch[static_cast<size_t>(v)].push_back(g);
                    }
                }
            }
        }

        h->start.assign(sn, 0.0);
        h->end.assign(sn, 0.0);
        h->finish.assign(sn, 0.0);
        h->tail.assign(sn, 0.0);
        h->parent.assign(sn, -1);

        R2IncL0Result init_res{};
        if (h->do_eval_full(false, &init_res) != R2IncL0Handle::STATUS_OK) return nullptr;
        return h.release();
    } catch (...) {
        return nullptr;
    }
}

extern "C" void r2_inc_l0_destroy(R2IncL0Handle* h) noexcept {
    delete h;
}

extern "C" R2IncL0Handle* r2_inc_l0_clone(const R2IncL0Handle* h) noexcept {
    if (!h) return nullptr;
    try {
        return new R2IncL0Handle(*h);
    } catch (...) {
        return nullptr;
    }
}

extern "C" int32_t r2_inc_l0_eval_full(R2IncL0Handle* h, int32_t rebuild_topo,
                                       R2IncL0Result* out) noexcept {
    if (!h) return R2IncL0Handle::STATUS_ERR_ARG;
    try {
        return h->do_eval_full(rebuild_topo != 0, out);
    } catch (...) {
        if (out) out->status = R2IncL0Handle::STATUS_ERR_INTERNAL;
        return R2IncL0Handle::STATUS_ERR_INTERNAL;
    }
}

extern "C" int32_t r2_inc_l0_eval_delta(R2IncL0Handle* h, int32_t op,
                                        int32_t arg0, int32_t arg1, int32_t arg2,
                                        double value, R2IncL0Result* out) noexcept {
    if (!h) return R2IncL0Handle::STATUS_ERR_ARG;
    try {
        if (op == R2IncL0Handle::OP_SWAP) {
            return h->do_swap(arg0, arg1, out);
        }
        if (op == R2IncL0Handle::OP_MOVE) {
            return h->do_move(arg0, arg1, arg2, out);
        }
        if (op == R2IncL0Handle::OP_SET_DURATION) {
            return h->do_set_duration(arg0, arg1, value, out);
        }
        h->fill_result(out, R2IncL0Handle::STATUS_ERR_ARG, 0, 0, 0);
        return R2IncL0Handle::STATUS_ERR_ARG;
    } catch (...) {
        if (out) out->status = R2IncL0Handle::STATUS_ERR_INTERNAL;
        return R2IncL0Handle::STATUS_ERR_INTERNAL;
    }
}

extern "C" int32_t r2_inc_l0_eval_batch(R2IncL0Handle* h, int32_t count,
                                        const R2IncL0Delta* deltas, int32_t commit_mode,
                                        R2IncL0Result* out) noexcept {
    if (!h || count < 0 || (commit_mode != 0 && commit_mode != 1)) {
        return R2IncL0Handle::STATUS_ERR_ARG;
    }
    if (count > 0 && (!deltas || !out)) return R2IncL0Handle::STATUS_ERR_ARG;
    try {
        for (int32_t i = 0; i < count; ++i) {
            const auto& d = deltas[i];
            if (commit_mode == 1) {
                r2_inc_l0_eval_delta(h, d.op, d.arg0, d.arg1, d.arg2, d.value, &out[i]);
            } else {
                // Speculative probe: evaluate from current base state, then undo if committed.
                double saved_val = 0.0;
                if (d.op == R2IncL0Handle::OP_SET_DURATION && d.arg0 >= 0 && d.arg0 < h->n) {
                    const size_t sn = static_cast<size_t>(d.arg0);
                    if (d.arg1 == R2IncL0Handle::FIELD_SERVICE) saved_val = h->service[sn];
                    else if (d.arg1 == R2IncL0Handle::FIELD_DISPATCH) saved_val = h->dispatch[sn];
                    else if (d.arg1 == R2IncL0Handle::FIELD_NOTIFY) saved_val = h->notify[sn];
                }
                h->probe_saved_order.clear();
                h->save_probe_order = true;
                const int32_t rc = r2_inc_l0_eval_delta(
                    h, d.op, d.arg0, d.arg1, d.arg2, d.value, &out[i]);
                h->save_probe_order = false;
                if (rc == R2IncL0Handle::STATUS_OK) {
                    R2IncL0Result undo_res{};
                    if (d.op == R2IncL0Handle::OP_SWAP) {
                        h->do_swap(d.arg0, d.arg1, &undo_res);
                    } else if (d.op == R2IncL0Handle::OP_MOVE && d.arg1 != d.arg2) {
                        h->do_move(d.arg0, d.arg2, d.arg1, &undo_res);
                    } else if (d.op == R2IncL0Handle::OP_SET_DURATION) {
                        h->do_set_duration(d.arg0, d.arg1, saved_val, &undo_res);
                    }
                    if (!h->probe_saved_order.empty()) {
                        const int32_t lo = h->probe_order_lo;
                        for (size_t k = 0; k < h->probe_saved_order.size(); ++k) {
                            const int32_t v = h->probe_saved_order[k];
                            h->order[static_cast<size_t>(lo) + k] = v;
                            h->index[static_cast<size_t>(v)] = lo + static_cast<int32_t>(k);
                        }
                        h->probe_saved_order.clear();
                    }
                }
            }
        }
        return R2IncL0Handle::STATUS_OK;
    } catch (...) {
        return R2IncL0Handle::STATUS_ERR_INTERNAL;
    }
}

extern "C" int32_t r2_inc_l0_get_times(const R2IncL0Handle* h,
                                       double* start_out,
                                       double* end_out,
                                       double* finish_out,
                                       double* tail_out,
                                       int32_t* parent_out) noexcept {
    if (!h) return R2IncL0Handle::STATUS_ERR_ARG;
    try {
        if (start_out) std::copy(h->start.begin(), h->start.end(), start_out);
        if (end_out) std::copy(h->end.begin(), h->end.end(), end_out);
        if (finish_out) std::copy(h->finish.begin(), h->finish.end(), finish_out);
        if (tail_out) std::copy(h->tail.begin(), h->tail.end(), tail_out);
        if (parent_out) std::copy(h->parent.begin(), h->parent.end(), parent_out);
        return R2IncL0Handle::STATUS_OK;
    } catch (...) {
        return R2IncL0Handle::STATUS_ERR_INTERNAL;
    }
}

extern "C" int32_t r2_inc_l0_get_slacks(const R2IncL0Handle* h,
                                        double* latest_start_out,
                                        double* slack_out) noexcept {
    if (!h) return R2IncL0Handle::STATUS_ERR_ARG;
    try {
        const double max_finish = h->compute_makespan_us();
        for (int32_t u = 0; u < h->n; ++u) {
            const size_t su = static_cast<size_t>(u);
            const double ls = max_finish - h->tail[su];
            if (latest_start_out) latest_start_out[su] = ls;
            if (slack_out) slack_out[su] = ls - h->start[su];
        }
        return R2IncL0Handle::STATUS_OK;
    } catch (...) {
        return R2IncL0Handle::STATUS_ERR_INTERNAL;
    }
}

extern "C" int32_t r2_inc_l0_get_queues(const R2IncL0Handle* h,
                                        int32_t* lane_offsets_out,
                                        int32_t* lane_nodes_out) noexcept {
    if (!h) return R2IncL0Handle::STATUS_ERR_ARG;
    try {
        int32_t cursor = 0;
        if (lane_offsets_out) lane_offsets_out[0] = 0;
        for (int32_t l = 0; l < h->num_lanes; ++l) {
            const auto& q = h->queues[static_cast<size_t>(l)];
            if (lane_nodes_out) {
                std::copy(q.begin(), q.end(), lane_nodes_out + cursor);
            }
            cursor += static_cast<int32_t>(q.size());
            if (lane_offsets_out) lane_offsets_out[l + 1] = cursor;
        }
        return R2IncL0Handle::STATUS_OK;
    } catch (...) {
        return R2IncL0Handle::STATUS_ERR_INTERNAL;
    }
}

extern "C" int32_t r2_inc_l0_get_order(const R2IncL0Handle* h, int32_t* order_out) noexcept {
    if (!h || !order_out) return R2IncL0Handle::STATUS_ERR_ARG;
    try {
        std::copy(h->order.begin(), h->order.end(), order_out);
        return R2IncL0Handle::STATUS_OK;
    } catch (...) {
        return R2IncL0Handle::STATUS_ERR_INTERNAL;
    }
}
