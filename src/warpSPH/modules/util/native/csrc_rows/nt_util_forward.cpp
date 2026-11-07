#include "nt_phi_products.h"
#include "execution/cpu.h"
#include "torch/validation.h"
namespace sph_native::frontend::util {
void forward_gpu(const Tensors&,const Buffers&,int,int,int);
Tensors prepare(const OptionalTensors& geometry,const OptionalTensors& fields,const std::vector<double>& params,int64_t kernel,int64_t support,int64_t direction,int64_t mode,int64_t policy,int64_t limiter,int64_t row_start,Buffers& b){
 STD_TORCH_CHECK(geometry.size()==OUTPUT&&fields.size()==FIELDS&&params.size()==4&&valid_kernel(kernel)&&mode>=0&&mode<=3&&row_start>=0,"invalid utility row layout/kernel/mode");Tensors input,v;for(const auto& t:geometry)input.push_back(t?*t:Tensor{});auto t=prepare_pair_geometry(input,support,direction);for(const auto& f:fields)v.push_back(f?*f:Tensor{});const auto& x=t[QX];const auto n=x.size(0),nr=t[RX].size(0),D=x.size(1);
 auto field=[&](int k,int64_t count,std::vector<int64_t> axes,bool optional=false){if(optional&&!v[k].defined())return;tensor(v[k],x,x.scalar_type(),"utility field");STD_TORCH_CHECK(v[k].dim()==int64_t(axes.size()+1)&&v[k].size(0)==count,"invalid utility field at ",k);for(size_t d=0;d<axes.size();++d)STD_TORCH_CHECK(v[k].size(d+1)==axes[d],"invalid utility field axes");};
 field(A,n,{},true);field(B,n,{D},true);STD_TORCH_CHECK(!v[A].defined()||v[B].defined(),"incomplete CRK correction");int components=1;std::vector<int64_t> shape{n};
 if(mode==1){tensor(v[VALUES],x,x.scalar_type(),"sum values");STD_TORCH_CHECK(v[VALUES].dim()>=1&&v[VALUES].dim()<=3&&v[VALUES].size(0)==nr,"invalid neighbor sum values");for(int64_t d=1;d<v[VALUES].dim();++d){STD_TORCH_CHECK(v[VALUES].size(d)==D,"invalid neighbor sum axes");components*=int(D);shape.push_back(D);}}
 if(mode==3){field(JACOBIAN,nr,{D,D});field(BALSARA,nr,{});STD_TORCH_CHECK(nr>=n+row_start,"pair phi requires self-population reference fields");}
 b={v,{},params,int(mode),components,int(policy),int(limiter),row_start};return t;
}
Tensors forward(const OptionalTensors& geometry,const OptionalTensors& fields,const std::vector<double>& params,int64_t kernel,int64_t support,int64_t direction,int64_t mode,int64_t policy,int64_t limiter,int64_t row_start){
 Buffers b{};auto t=prepare(geometry,fields,params,kernel,support,direction,mode,policy,limiter,row_start,b);const auto& x=t[QX];const auto n=x.size(0);std::vector<int64_t> shape{n};if(mode==1)for(int64_t d=1;d<b.fields[VALUES].dim();++d)shape.push_back(b.fields[VALUES].size(d));
 b.outputs={stable::new_empty(x,shape,mode==0?ScalarType::Int:x.scalar_type())};if(mode==2)b.outputs.push_back(stable::new_empty(x,{n}));
 if(x.is_cuda()){
#ifdef WITH_CUDA
 forward_gpu(t,b,kernel,support,direction);
#else
 STD_TORCH_CHECK(false,"Frontend native extension was built for CPU only");
#endif
 }else execute(Rows{b},t,support,direction,6,CpuLauncher{},kernel);return b.outputs;
}
void phi_gpu(const Tensors&,const PhiBuffers&,int,int,int);
OptionalTensors phi_product(const OptionalTensors& geometry,const OptionalTensors& fields,const std::vector<double>& params,int64_t kernel,int64_t support,int64_t direction,int64_t policy,int64_t limiter,int64_t row_start,const std::optional<Tensor>& bar,const OptionalTensors& directions,int64_t mask,bool jvp,bool deterministic){
 PhiBuffers b{};auto t=prepare(geometry,fields,params,kernel,support,direction,3,policy,limiter,row_start,b.primal);const auto& x=t[QX];const auto n=x.size(0);
 STD_TORCH_CHECK(directions.size()==PhiSlots&&mask>=0&&mask<(int64_t(1)<<PhiSlots),"invalid mean-phi product layout");
 STD_TORCH_CHECK(policy>=1&&policy<=4&&limiter>=0&&limiter<=6,"invalid mean-phi policy/limiter");
 b.mask=mask;b.jvp=jvp;b.deterministic=deterministic;b.bar=bar?*bar:Tensor{};if(bar)vector(*bar,x,x.scalar_type(),n,"mean-phi cotangent");
 Tensors flat(t.begin(),t.begin()+OUTPUT);flat.insert(flat.end(),b.primal.fields.begin(),b.primal.fields.end());OptionalTensors result;
 for(int k=0;k<PhiSlots;++k){b.tangents.push_back(directions[k]?*directions[k]:Tensor{});b.gradients.push_back(Tensor{});
  if(directions[k]||(mask&(int64_t(1)<<k)))STD_TORCH_CHECK(flat[k].defined()&&flat[k].scalar_type()==x.scalar_type(),"mean-phi product requires floating input");
  if(directions[k]){tensor(*directions[k],x,x.scalar_type(),"mean-phi direction");STD_TORCH_CHECK(directions[k]->sizes()==flat[k].sizes(),"invalid mean-phi direction shape");}
  if(mask&(int64_t(1)<<k))b.gradients[k]=stable::new_zeros(flat[k],flat[k].sizes());
  result.push_back(b.gradients[k].defined()?std::optional<Tensor>(b.gradients[k]):std::nullopt);
 }
 if(jvp)b.primal.outputs={stable::new_zeros(x,{n})};
 if(x.is_cuda()){
#ifdef WITH_CUDA
 phi_gpu(t,b,kernel,support,direction);
#else
 STD_TORCH_CHECK(false,"Frontend native extension was built for CPU only");
#endif
 }else execute(PhiRows{b},t,support,direction,6,CpuLauncher{},kernel);
 if(jvp)return {b.primal.outputs[0]};return result;
}
STABLE_TORCH_LIBRARY_FRAGMENT(warpsph_frontend,m){m.def("utility_rows(Tensor?[] geometry, Tensor?[] fields, float[] params, int kernel, int support, int direction, int mode, int policy, int limiter, int row_start) -> Tensor[]");m.impl("utility_rows",TORCH_BOX(&forward));m.def("mean_phi_product(Tensor?[] geometry, Tensor?[] fields, float[] params, int kernel, int support, int direction, int policy, int limiter, int row_start, Tensor? bar, Tensor?[] directions, int mask, bool jvp, bool deterministic) -> Tensor?[]");m.impl("mean_phi_product",TORCH_BOX(&phi_product));}
}
