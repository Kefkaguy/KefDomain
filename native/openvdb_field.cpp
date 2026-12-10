// Optional narrow-band level set. Active voxels are sampled explicitly.
#include <openvdb/openvdb.h>
#include <openvdb/io/File.h>
#include <openvdb/tools/MeshToVolume.h>
#include <cmath>
#include <cstdint>
#include <memory>
#include <mutex>
#include <vector>
#ifdef _WIN32
#define KD_EXPORT extern "C" __declspec(dllexport)
#else
#define KD_EXPORT extern "C" __attribute__((visibility("default")))
#endif
namespace {
struct Field { openvdb::FloatGrid::Ptr grid; };
std::once_flag init;
}
KD_EXPORT int kd_vdb_version(){return 1;}
KD_EXPORT void* kd_vdb_create(const double* xyz, size_t nv, const uint32_t* faces,
                              size_t nt, double voxel, float width, uint64_t max_bytes) {
    if(!xyz||!faces||!nv||!nt||nv>INT32_MAX||!std::isfinite(voxel)||voxel<=0||width<1||width>8)return nullptr;
    try {
        std::call_once(init, []{openvdb::initialize();});
        std::vector<openvdb::Vec3s> points;points.reserve(nv);
        std::vector<openvdb::Vec3I> triangles;triangles.reserve(nt);
        for(size_t i=0;i<nv;++i){
            float x=static_cast<float>(xyz[3*i]),y=static_cast<float>(xyz[3*i+1]),z=static_cast<float>(xyz[3*i+2]);
            if(!std::isfinite(x)||!std::isfinite(y)||!std::isfinite(z))return nullptr;
            points.emplace_back(x,y,z);
        }
        for(size_t i=0;i<nt;++i){if(faces[3*i]>=nv||faces[3*i+1]>=nv||faces[3*i+2]>=nv)return nullptr;
            triangles.emplace_back(faces[3*i],faces[3*i+1],faces[3*i+2]);}
        auto transform=openvdb::math::Transform::createLinearTransform(voxel);
        auto grid=openvdb::tools::meshToLevelSet<openvdb::FloatGrid>(*transform,points,triangles,width);
        if(!grid||grid->tree().memUsage()>max_bytes)return nullptr;
        grid->setName("kefdomain_distance");return new Field{grid};
    }catch(...){return nullptr;}
}
KD_EXPORT void kd_vdb_destroy(void* ptr){delete static_cast<Field*>(ptr);}
KD_EXPORT uint64_t kd_vdb_bytes(void* ptr){return ptr?static_cast<Field*>(ptr)->grid->tree().memUsage():0;}
KD_EXPORT uint64_t kd_vdb_voxels(void* ptr){return ptr?static_cast<Field*>(ptr)->grid->tree().activeVoxelCount():0;}
KD_EXPORT int kd_vdb_probe(void* ptr,const double* xyz,double* sample,double* center,int* active){
    if(!ptr||!xyz||!sample||!center||!active)return 0;
    try {
        auto grid=static_cast<Field*>(ptr)->grid;
        openvdb::Vec3d point(xyz[0],xyz[1],xyz[2]);
        auto ijk=grid->transform().worldToIndexCellCentered(point);
        auto world=grid->transform().indexToWorld(openvdb::Vec3d(ijk[0],ijk[1],ijk[2]));
        for(int i=0;i<3;++i)center[i]=world[i];
        *active=grid->tree().isValueOn(ijk)?1:0;
        *sample=grid->tree().getValue(ijk);return 1;
    }catch(...){return 0;}
}
KD_EXPORT int kd_vdb_write(void* ptr,const char* filename){
    if(!ptr||!filename)return 0;
    try{openvdb::io::File file(filename);openvdb::GridPtrVec grids;grids.push_back(static_cast<Field*>(ptr)->grid);file.write(grids);file.close();return 1;}catch(...){return 0;}
}
