// Small C ABI for a portable, optional native triangle-query backend.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <numeric>
#include <queue>
#include <vector>
#ifdef _WIN32
#define KD_EXPORT extern "C" __declspec(dllexport)
#else
#define KD_EXPORT extern "C" __attribute__((visibility("default")))
#endif

namespace {
using Vec = std::array<double, 3>;
using Tri = std::array<uint32_t, 3>;
Vec add(Vec a, Vec b) { return {a[0]+b[0], a[1]+b[1], a[2]+b[2]}; }
Vec sub(Vec a, Vec b) { return {a[0]-b[0], a[1]-b[1], a[2]-b[2]}; }
Vec mul(Vec a, double x) { return {a[0]*x, a[1]*x, a[2]*x}; }
double dot(Vec a, Vec b) { return a[0]*b[0]+a[1]*b[1]+a[2]*b[2]; }
Vec cross(Vec a, Vec b) { return {a[1]*b[2]-a[2]*b[1], a[2]*b[0]-a[0]*b[2], a[0]*b[1]-a[1]*b[0]}; }
double norm(Vec a) { return std::sqrt(dot(a,a)); }
bool finite(Vec v) { return std::isfinite(v[0]) && std::isfinite(v[1]) && std::isfinite(v[2]); }
Vec closest(Vec p, Vec a, Vec b, Vec c) {
    Vec ab=sub(b,a), ac=sub(c,a), ap=sub(p,a);
    double d1=dot(ab,ap), d2=dot(ac,ap);
    if(d1<=0 && d2<=0) return a;
    Vec bp=sub(p,b); double d3=dot(ab,bp),d4=dot(ac,bp);
    if(d3>=0 && d4<=d3) return b;
    double vc=d1*d4-d3*d2;
    if(vc<=0 && d1>=0 && d3<=0) return add(a,mul(ab,d1/(d1-d3)));
    Vec cp=sub(p,c); double d5=dot(ab,cp),d6=dot(ac,cp);
    if(d6>=0 && d5<=d6) return c;
    double vb=d5*d2-d1*d6;
    if(vb<=0 && d2>=0 && d6<=0) return add(a,mul(ac,d2/(d2-d6)));
    double va=d3*d6-d5*d4;
    if(va<=0 && d4-d3>=0 && d5-d6>=0) return add(b,mul(sub(c,b),(d4-d3)/(d4-d3+d5-d6)));
    double inv=1/(va+vb+vc);
    return add(a,add(mul(ab,vb*inv),mul(ac,vc*inv)));
}
struct Box {
    Vec lo{INFINITY,INFINITY,INFINITY}, hi{-INFINITY,-INFINITY,-INFINITY};
    void add(Vec p) { for(int i=0;i<3;++i){lo[i]=std::min(lo[i],p[i]);hi[i]=std::max(hi[i],p[i]);} }
    double distance2(Vec p) const { double d=0;for(int i=0;i<3;++i){double t=std::max({lo[i]-p[i],0.,p[i]-hi[i]});d+=t*t;}return d; }
};
struct Node { Box box; size_t begin=0,end=0,left=0,right=0; bool leaf=true; };
struct Mesh {
    std::vector<Vec> vertices;
    std::vector<Tri> triangles;
    std::vector<Box> boxes;
    std::vector<size_t> order;
    std::vector<Node> nodes;
    size_t build(size_t begin,size_t end) {
        Node node; node.begin=begin; node.end=end;
        for(size_t i=begin;i<end;++i){const auto& b=boxes[order[i]];node.box.add(b.lo);node.box.add(b.hi);}
        size_t id=nodes.size();nodes.push_back(node);
        if(end-begin>8){
            int axis=0;for(int i=1;i<3;++i)if(node.box.hi[i]-node.box.lo[i]>node.box.hi[axis]-node.box.lo[axis])axis=i;
            size_t mid=begin+(end-begin)/2;
            std::nth_element(order.begin()+begin,order.begin()+mid,order.begin()+end,[&](size_t a,size_t b){return boxes[a].lo[axis]+boxes[a].hi[axis]<boxes[b].lo[axis]+boxes[b].hi[axis];});
            size_t left=build(begin,mid),right=build(mid,end);
            nodes[id].leaf=false;nodes[id].left=left;nodes[id].right=right;
        }
        return id;
    }
    size_t bytes() const { return sizeof(*this)+vertices.capacity()*sizeof(Vec)+triangles.capacity()*sizeof(Tri)+boxes.capacity()*sizeof(Box)+order.capacity()*sizeof(size_t)+nodes.capacity()*sizeof(Node); }
};
}

KD_EXPORT int kd_version() { return 1; }
KD_EXPORT void* kd_mesh_create(const double* points,size_t nv,const uint32_t* triangles,size_t nt) {
    if(!points||!triangles||nv==0||nt==0||nv>UINT32_MAX||nt>UINT32_MAX)return nullptr;
    try {
        auto m=std::make_unique<Mesh>();m->vertices.reserve(nv);m->triangles.reserve(nt);m->boxes.reserve(nt);
        for(size_t i=0;i<nv;++i){Vec p{points[3*i],points[3*i+1],points[3*i+2]};if(!finite(p))return nullptr;m->vertices.push_back(p);}
        for(size_t i=0;i<nt;++i){Tri t{triangles[3*i],triangles[3*i+1],triangles[3*i+2]};if(t[0]>=nv||t[1]>=nv||t[2]>=nv)return nullptr;
            auto a=m->vertices[t[0]],b=m->vertices[t[1]],c=m->vertices[t[2]];
            if(!(norm(cross(sub(b,a),sub(c,a)))>0))return nullptr;
            Box box;box.add(a);box.add(b);box.add(c);m->triangles.push_back(t);m->boxes.push_back(box);}
        m->order.resize(nt);std::iota(m->order.begin(),m->order.end(),size_t(0));m->build(0,nt);return m.release();
    }catch(...){return nullptr;}
}
KD_EXPORT void kd_mesh_destroy(void* ptr){delete static_cast<Mesh*>(ptr);}
KD_EXPORT size_t kd_mesh_bytes(void* ptr){return ptr?static_cast<Mesh*>(ptr)->bytes():0;}
KD_EXPORT int kd_nearest(void* ptr,const double* p,double* q,double* distance,uint32_t* triangle){
    if(!ptr||!p||!q||!distance||!triangle)return 0;
    try{
        const auto& m=*static_cast<Mesh*>(ptr);Vec point{p[0],p[1],p[2]};if(!finite(point))return 0;
        using Entry=std::pair<double,size_t>;std::priority_queue<Entry,std::vector<Entry>,std::greater<Entry>> queue;
        queue.push({m.nodes[0].box.distance2(point),0});double best=INFINITY;size_t winner=0;Vec result{};
        while(!queue.empty()){
            auto entry=queue.top();queue.pop();if(entry.first>best)break;const auto& node=m.nodes[entry.second];
            if(node.leaf){for(size_t i=node.begin;i<node.end;++i){size_t id=m.order[i];const auto& t=m.triangles[id];Vec r=closest(point,m.vertices[t[0]],m.vertices[t[1]],m.vertices[t[2]]);Vec v=sub(point,r);double d=dot(v,v);if(d<best||(d==best&&id<winner)){best=d;winner=id;result=r;}}}
            else{for(size_t child:{node.left,node.right}){double d=m.nodes[child].box.distance2(point);if(d<=best)queue.push({d,child});}}
        }
        if(!std::isfinite(best))return 0;
        std::copy(result.begin(),result.end(),q);*distance=std::sqrt(best);*triangle=static_cast<uint32_t>(winner);return 1;
    }catch(...){return 0;}
}
KD_EXPORT int kd_winding(void* ptr,const double* p,double* result){
    if(!ptr||!p||!result)return 0;
    const auto& m=*static_cast<Mesh*>(ptr);Vec point{p[0],p[1],p[2]};if(!finite(point))return 0;
    double total=0.;for(const auto& t:m.triangles){Vec a=sub(m.vertices[t[0]],point),b=sub(m.vertices[t[1]],point),c=sub(m.vertices[t[2]],point);double la=norm(a),lb=norm(b),lc=norm(c);double denominator=la*lb*lc+dot(a,b)*lc+dot(b,c)*la+dot(c,a)*lb;total+=2*std::atan2(dot(a,cross(b,c)),denominator);}
    *result=std::abs(total)/(4*std::acos(-1.));return std::isfinite(*result)?1:0;
}
