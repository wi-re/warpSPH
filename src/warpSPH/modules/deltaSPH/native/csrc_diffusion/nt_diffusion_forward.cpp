#include "nt_diffusion.h"
#include "torch/validation.h"
#include "execution/cpu.h"
namespace sph_native::frontend::delta {
void gpu(const Tensors&,const Buffers&,int,int,int);
Tensor forward(const OptionalTensors& geometry,const OptionalTensors& fields,const std::optional<Tensor>& mask,
        const std::vector<double>& parameters,const std::vector<int64_t>& flags,int64_t kernel,int64_t support,int64_t direction) {
    STD_TORCH_CHECK(geometry.size()==OUTPUT&&fields.size()==FIELDS&&parameters.size()==5&&flags.size()==7,"invalid delta operator layout");
    STD_TORCH_CHECK(valid_kernel(kernel),"invalid kernel");
    const int mode=flags[0],scheme=flags[1];
    STD_TORCH_CHECK(mode>=0&&mode<=2&&(mode==1||(scheme>=0&&scheme<=(mode==0?7:5))),"invalid delta operator mode");
    Tensors input;for(const auto& t:geometry)input.push_back(t?*t:Tensor{});
    auto t=prepare_operator(input,support,direction);
    Tensors f;for(const auto& v:fields)f.push_back(v?*v:Tensor{});
    const auto& x=t[QX];const auto n=x.size(0),nr=t[RX].size(0),D=x.size(1);
    vector(f[QRHO],x,x.scalar_type(),n,"query densities");vector(f[RRHO],x,x.scalar_type(),nr,"reference densities");
    auto scalar=[&](int k,int64_t count,bool optional=false,bool broadcast=false) {
        if(optional&&!f[k].defined())return;
        tensor(f[k],x,x.scalar_type(),"scalar field");
        STD_TORCH_CHECK(f[k].dim()==1&&(f[k].size(0)==count||(broadcast&&f[k].size(0)==1)),"invalid scalar field shape");
    };
    auto field=[&](int k,int64_t count,int rank,bool optional=false) {
        if(optional&&!f[k].defined())return;
        tensor(f[k],x,x.scalar_type(),"vector/matrix field");
        STD_TORCH_CHECK(f[k].dim()==rank+1&&f[k].size(0)==count,"invalid field shape");
        for(int d=1;d<=rank;++d)STD_TORCH_CHECK(f[k].size(d)==D,"invalid field axes");
    };
    scalar(VOLUME,nr,true);field(L,n,2,true);
    if(f[A].defined()){scalar(A,n);field(B,n,1);field(GA,n,1);field(GB,n,2);}
    if(mode==0) {
        scalar(QFIELD,n,true);scalar(RFIELD,nr,true);
        STD_TORCH_CHECK(f[QFIELD].defined()==f[RFIELD].defined(),"scalar fields must be paired");
        if(scheme==0||scheme==3||scheme==5){field(QGRL,n,1);field(RGRL,nr,1);}
        if(scheme==1||scheme==4){field(QGR,n,1);field(RGR,nr,1);}
        if(scheme==7)field(GRAVITY,n,1);
    } else if(mode==1){field(QVEL,n,1);field(RVEL,nr,1);}
    else {scalar(QP,n,false,true);scalar(RP,nr,false,true);if(flags[6]) {
        STD_TORCH_CHECK(mask.has_value(),"surface mask required");vector(*mask,x,ScalarType::Int,n,"query surface mask");}}
    auto out=mode==0?stable::new_empty(x,{n}):stable::new_empty(x,{n,D});
    Parameters p{parameters[0],parameters[1],parameters[2],parameters[3],parameters[4],mode,scheme,bool(flags[2]),bool(flags[3]),bool(flags[4]),bool(flags[6])};
    Buffers b{f,mask?*mask:Tensor{},out,p};
    if(x.is_cuda()) {
#ifdef WITH_CUDA
        gpu(t,b,kernel,support,direction);
#else
        STD_TORCH_CHECK(false,"Frontend native extension was built for CPU only");
#endif
    }else execute(Rows<Serial>{b},t,support,direction,6,CpuLauncher{},kernel);
    return out;
}
STABLE_TORCH_LIBRARY_FRAGMENT(warpsph_frontend,m) {
    m.def("delta_operator(Tensor?[] geometry, Tensor?[] fields, Tensor? surface_mask, float[] parameters, int[] flags, int kernel, int support, int direction) -> Tensor");
    m.impl("delta_operator",TORCH_BOX(&forward));
}
}
