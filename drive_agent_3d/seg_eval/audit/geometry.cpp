// Per-scan primitives. No model-specific logic, no I/O. Compiled by the local indexer.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <vector>
#include <unordered_map>
using namespace std;
using u64=uint64_t;
using i8=int8_t;
struct V { int x,y,z; };
static uint32_t hash3(V p) {
    return uint32_t(p.x)*73856093u ^ uint32_t(p.y)*19349663u ^ uint32_t(p.z)*83492791u;
}
// Exact distance test, including collisions in the cell hash. Ignore unlabeled points.
extern "C" int edge(int n, const double *p, const i8 *gt, const i8 *query, i8 *out) try {
    size_t cap=1;
    while(cap<4u*size_t(n)) cap<<=1;
    vector<int> head(cap,-1), next(n,-1);
    vector<V> cell(n);
    for(int i=0;i<n;i++) if(gt[i]>=0){
        cell[i]={int(floor(p[3*i]*5)),int(floor(p[3*i+1]*5)),int(floor(p[3*i+2]*5))};
        auto k=hash3(cell[i])&(cap-1);
        next[i]=head[k];head[k]=i;
    }
    for(int i=0;i<n;i++) if(gt[i]>=0 && query[i]){
        V a=cell[i];
        for(int dx=-1;dx<=1&&!out[i];dx++)
        for(int dy=-1;dy<=1&&!out[i];dy++)
        for(int dz=-1;dz<=1&&!out[i];dz++){
            auto k=hash3({a.x+dx,a.y+dy,a.z+dz})&(cap-1);
            for(int j=head[k];j>=0;j=next[j]) if(gt[j]!=gt[i]){
                double x=p[3*i]-p[3*j],y=p[3*i+1]-p[3*j+1],z=p[3*i+2]-p[3*j+2];
                if(x*x+y*y+z*z<=0.2*0.2){out[i]=1;break;}
            }
        }
    }
    return 0;
} catch (...) {return -1;}

static u64 key(int x,int y){return (u64(uint32_t(x))<<32)|uint32_t(y);}
// Largest four-connected footprint of missed points per GT class on a 1 m grid.
// Representative cell, occupied cells, points. Resolve ties independently of hash order.
extern "C" int patch(int n,int classes,const double *p,const i8 *gt,const i8 *pred,int *out) try {
    vector<unordered_map<u64,int>> cells(classes);
    for(int i=0;i<n;i++) if(gt[i]>=0 && pred[i]!=gt[i]){
        auto x=int(floor(p[3*i])),y=int(floor(p[3*i+1]));
        ++cells[gt[i]][key(x,y)];
    }
    vector<u64> queue;
    for(int c=0;c<classes;c++){
        auto &m=cells[c];int *best=out+4*c;
        while(!m.empty()){
            queue.clear();auto it=m.begin(); queue.push_back(it->first);int hits=it->second;m.erase(it);
            u64 seed=queue.front();
            for(size_t j=0;j<queue.size();j++){
                u64 v=queue[j];seed=min(seed,v);
                int x=int32_t(v>>32),y=int32_t(v);
                for(auto u:{key(x+1,y),key(x-1,y),key(x,y+1),key(x,y-1)}){
                    auto pos=m.find(u);
                    if(pos!=m.end()){hits+=pos->second;queue.push_back(u);m.erase(pos);}
                }
            }
            int area=int(queue.size());
            if(area>best[2] || (area==best[2] && (hits>best[3] || (hits==best[3]&&seed<key(best[0],best[1]))))){
                best[0]=int32_t(seed>>32);best[1]=int32_t(seed);best[2]=area;best[3]=hits;
            }
        }
    }
    return 0;
} catch (...) {return -1;}
