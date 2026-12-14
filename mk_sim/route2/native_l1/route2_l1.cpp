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
