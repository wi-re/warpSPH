#include "nt_accel_rows.h"
#include "execution/cpu.h"
#include "torch/validation.h"
namespace sph_native::frontend::crk_force {
void forward_gpu(const Tensors&,const Buffers&,int,int);
Tensors forward(const OptionalTensors& geometry,const OptionalTensors& fields,
        const std::vector<double>& parameters,const std::vector<int64_t>& flags,
        int64_t kernel,int64_t direction,int64_t mode,int64_t row_start,
        bool heating,bool retain,bool add,bool reduce) {
    STD_TORCH_CHECK(geometry.size()==OUTPUT && fields.size()==FIELDS,"invalid CRK tensor layout");
    STD_TORCH_CHECK(parameters.size()==8 && flags.size()==10,"invalid CRK parameters");
    STD_TORCH_CHECK(valid_kernel(kernel),"invalid kernel");
    STD_TORCH_CHECK(mode==0 || mode==1,"invalid CRK execution mode");
    Tensors input;for(const auto& t:geometry)input.push_back(t?*t:Tensor{});
    auto t=prepare_pair_geometry(input,14,direction);
    Tensors v;for(const auto& value:fields)v.push_back(value?*value:Tensor{});
    const auto& x=t[QX];const auto n=x.size(0),nr=t[RX].size(0),D=x.size(1);
    auto field=[&](int k,int64_t count,std::vector<int64_t> shape,bool optional=false) {
        if(optional&&!v[k].defined())return;
        tensor(v[k],x,x.scalar_type(),"CRK field");
        STD_TORCH_CHECK(v[k].dim()==int64_t(shape.size()+1)&&v[k].size(0)==count,"invalid CRK field shape");
        for(size_t d=0;d<shape.size();++d)STD_TORCH_CHECK(v[k].size(d+1)==shape[d],"invalid CRK field axes");
    };
    for(auto k:{QM,QRHO,QVOL,QA})field(k,n,{});
    for(auto k:{RRHO,RVOL,RA})field(k,nr,{});
    for(auto k:{QB,QGA,QVEL})field(k,n,{D});
    for(auto k:{RB,RGA,RVEL})field(k,nr,{D});
    for(auto k:{QGB,QJAC})field(k,n,{D,D});
    for(auto k:{RGB,RJAC})field(k,nr,{D,D});
    for(auto k:{QCS,QALPHA,QP,QGAMMA})field(k,n,{},true);
    for(auto k:{RCS,RALPHA,RP,RGAMMA})field(k,nr,{},true);
    field(L,n,{D,D},true);
    if(mode==1) {
        STD_TORCH_CHECK(row_start>=0&&row_start<=nr&&n<=nr-row_start,"invalid CRK global row range");
        field(HALF,nr,{D});field(FINAL_HALF,nr,{D});field(DT,1,{});
        STD_TORCH_CHECK(v[QP].defined()&&v[RP].defined(),"work requires explicit pressures");
        if(!reduce)field(WORK,t[NEIGHBORS].numel(),{D});
    }
    Parameters p{parameters[0],parameters[1],parameters[2],parameters[3],parameters[4],parameters[5],parameters[6],parameters[7],
        bool(flags[0]),bool(flags[1]),bool(flags[2]),bool(flags[3]),bool(flags[4]),bool(flags[5]),bool(flags[6]),bool(flags[7]),int(flags[8]),
        int(mode),row_start,heating,retain,add,reduce,bool(flags[9])};
    const auto pairs=retain&&mode==0?t[NEIGHBORS].numel():1;
    Tensors out{stable::new_empty(x,{n,D}),stable::new_empty(x,{pairs,D}),stable::new_empty(x,{pairs,D}),stable::new_empty(x,{n})};
    Buffers b{v,out,p};
    if(x.is_cuda()) {
#ifdef WITH_CUDA
        forward_gpu(t,b,kernel,direction);
#else
        STD_TORCH_CHECK(false,"Frontend native extension was built for CPU only");
#endif
    } else execute(Rows<Serial>{b},t,14,direction,6,CpuLauncher{},kernel);
    return out;
}
STABLE_TORCH_LIBRARY_FRAGMENT(warpsph_frontend,m) {
    m.def("crk_force(Tensor?[] geometry, Tensor?[] fields, float[] parameters, int[] flags, int kernel, int direction, int mode, int row_start, bool heating, bool retain, bool add, bool reduce) -> Tensor[]");
    m.impl("crk_force",TORCH_BOX(&forward));
}
} // namespace sph_native::frontend::crk_force
