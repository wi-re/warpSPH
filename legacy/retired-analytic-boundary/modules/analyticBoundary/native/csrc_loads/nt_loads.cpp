#include "nt_loads.h"
#include <limits>
namespace sph_native::frontend::wall_loads {
OptionalTensors products(const Tensors& v, const std::optional<Tensor>& bar,
    const OptionalTensors& directions, int64_t mask, int64_t mode,
    int64_t dimension, int64_t threads, int64_t work_per_tile, bool tiled) {
    STD_TORCH_CHECK(v.size()==10&&directions.size()==10,"wall loads require ten input/direction slots");
    STD_TORCH_CHECK(mode>=0&&mode<=2&&mask>=0&&mask<1024&&!(mask&8),"invalid wall load product/mask");
    STD_TORCH_CHECK(dimension==2||dimension==3,"dimension must be 2 or 3");
    STD_TORCH_CHECK(threads==32||threads==64||threads==128||threads==256,"invalid block size");
    STD_TORCH_CHECK(work_per_tile>0&&work_per_tile<=std::numeric_limits<int>::max(),"invalid particles per tile");
    const auto& pressure=v[2];
    STD_TORCH_CHECK(pressure.is_cuda(),"native wall loads require CUDA inputs");
    const auto type=pressure.scalar_type();
    STD_TORCH_CHECK(type==ScalarType::Float||type==ScalarType::Double,"wall loads require FP32/FP64");
    for(int k=0;k<10;++k) {
        STD_TORCH_CHECK(v[k].device()==pressure.device(),"all inputs must be on the same CUDA device");
        STD_TORCH_CHECK(v[k].scalar_type()==(k==3?ScalarType::Int:type),"incompatible input dtype");
        if(directions[k]) {
            const auto& d=*directions[k];
            STD_TORCH_CHECK(k!=3&&d.device()==pressure.device()&&d.scalar_type()==type&&d.sizes()==v[k].sizes(),"invalid wall load direction");
            STD_TORCH_CHECK(d.is_contiguous(),"wall load directions must be contiguous");
        }
    }
    STD_TORCH_CHECK(pressure.dim()==1&&v[8].dim()==2,"pressure [N] and centers [B,D] required");
    const auto n=pressure.size(0), bodies=v[8].size(0);
    for(int k:{0,1,5}) {
        STD_TORCH_CHECK(v[k].dim()==3&&v[k].size(0)==bodies&&v[k].size(1)==n&&v[k].size(2)==dimension,"G/A/V must be [B,N,D]");
        STD_TORCH_CHECK(v[k].stride(2)==1,"vector components must be contiguous");
    }
    for(int k:{2,3,4,7}) STD_TORCH_CHECK(v[k].dim()==1&&v[k].size(0)==n,"scalar particle fields must be [N]");
    for(int k:{6,8}) {
        STD_TORCH_CHECK(v[k].dim()==2&&v[k].size(0)==(k==6?n:bodies)&&v[k].size(1)==dimension,"positions/centers have invalid shapes");
        STD_TORCH_CHECK(v[k].stride(1)==1,"vector components must be contiguous");
    }
    STD_TORCH_CHECK(v[9].numel()==1,"pressure clamp threshold must have one element");
    if(bar) STD_TORCH_CHECK(bar->device()==pressure.device()&&bar->scalar_type()==type&&bar->sizes().vec()==std::vector<int64_t>({2,bodies,dimension==2?3:6})&&bar->is_contiguous(),"invalid wall load cotangent");
    STD_TORCH_CHECK(mode!=1||bar.has_value(),"reverse requires a cotangent");
#ifdef WITH_CUDA
    return cuda_products(v,bar,directions,mask,int(mode),int(dimension),int(threads),int(work_per_tile),tiled);
#else
    STD_TORCH_CHECK(false,"Frontend native extension was built for CPU only");
#endif
}
STABLE_TORCH_LIBRARY_FRAGMENT(warpsph_frontend,m) {
    m.def("wall_load_products(Tensor[] inputs, Tensor? bar, Tensor?[] directions, int mask, int mode, int dimension, int threads, int particles_per_tile, bool tiled) -> Tensor?[]");
    m.impl("wall_load_products",TORCH_BOX(&products));
}
}
