#include "nt_entropy.h"
#include "execution/cpu.h"
#include "torch/validation.h"
namespace sph_native::frontend::shock {
void forward_gpu(const Tensors&,const Buffers&,int,int,int);
Tensors prepare(const OptionalTensors& geometry,const OptionalTensors& fields,const std::vector<double>& params,int64_t kernel,int64_t support,int64_t direction,int64_t mode,int64_t row_start,Buffers& b,const Tensors& grid={},double width=0,int64_t radius=0){
 STD_TORCH_CHECK(geometry.size()==OUTPUT&&fields.size()==FIELDS&&params.size()==3,"invalid shock input layout");STD_TORCH_CHECK(valid_kernel(kernel)&&mode>=0&&mode<=4,"invalid shock kernel/mode");
 Tensors input;for(const auto& t:geometry)input.push_back(t?*t:Tensor{});auto t=grid::prepare(input,support,direction,grid,width,radius);
 Tensors v;for(const auto& f:fields)v.push_back(f?*f:Tensor{});const auto& x=t[QX];const auto n=x.size(0),nr=t[RX].size(0),D=x.size(1);
 auto field=[&](int k,int64_t count,std::vector<int64_t> shape,bool optional=false){if(optional&&!v[k].defined())return;tensor(v[k],x,x.scalar_type(),"shock field");STD_TORCH_CHECK(v[k].dim()==int64_t(shape.size()+1)&&v[k].size(0)==count,"invalid shock field shape at ",k);for(size_t d=0;d<shape.size();++d)STD_TORCH_CHECK(v[k].size(d+1)==shape[d],"invalid shock field axes");};
 if(mode==0){field(RRHO,nr,{});field(VOLUME,nr,{},true);field(A,n,{},true);field(B,n,{D},true);field(GA,n,{D},true);field(GB,n,{D,D},true);field(L,n,{D,D},true);STD_TORCH_CHECK(!v[A].defined()||(v[B].defined()&&v[GA].defined()&&v[GB].defined()),"incomplete CRK correction");}
 else if(mode==4)field(RATIO,nr,{});
 else{field(QVEL,n,{D});field(RVEL,nr,{D});field(QCS,n,{},mode==1);field(RCS,nr,{},mode==1);
  if(mode==3){for(auto k:{QRHO,QALPHA,QP,QENT})field(k,n,{});for(auto k:{RRHO,RALPHA,RP,RENT})field(k,nr,{});}}
 STD_TORCH_CHECK(row_start>=0,"invalid shock global row prefix");
 b={v,Tensor{},params[0],params[1],params[2],int(mode),row_start};return t;
}
Tensor forward(const OptionalTensors& geometry,const OptionalTensors& fields,const std::vector<double>& params,int64_t kernel,int64_t support,int64_t direction,int64_t mode,int64_t row_start){
 Buffers b{};auto t=prepare(geometry,fields,params,kernel,support,direction,mode,row_start,b);const auto& x=t[QX];const auto n=x.size(0),D=x.size(1);b.output=mode==0?stable::new_empty(x,{n,D,D}):stable::new_empty(x,{n});
 if(x.is_cuda()){
#ifdef WITH_CUDA
 forward_gpu(t,b,kernel,support,direction);
#else
 STD_TORCH_CHECK(false,"Frontend native extension was built for CPU only");
#endif
 }else execute(Rows<Serial>{b},t,support,direction,6,CpuLauncher{},kernel);return b.output;
}
void signal_gpu(const Tensors&,const SignalBuffers&,int,int,int);
OptionalTensors signal(const OptionalTensors& geometry,const OptionalTensors& fields,int64_t kernel,int64_t support,int64_t direction,int64_t mode,int64_t row_start,const Tensors& grid,double width,int64_t radius,const std::optional<Tensor>& bar,const OptionalTensors& directions,int64_t mask,int64_t product,bool deterministic){
 SignalBuffers b{};auto t=prepare(geometry,fields,{1.,1.,0.},kernel,support,direction,mode,row_start,b.primal,grid,width,radius);const auto& x=t[QX];const auto n=x.size(0);
 STD_TORCH_CHECK((mode==1||mode==2)&&product>=0&&product<=2&&directions.size()==SignalSlots&&mask>=0&&mask<(int64_t(1)<<SignalSlots),"invalid signal product layout/mode");
 b.grid=grid;b.width=width;b.radius=int(radius);b.mask=mask;b.product=int(product);b.deterministic=deterministic;b.bars={bar?*bar:Tensor{}};if(bar)vector(*bar,x,x.scalar_type(),n,"signal cotangent");
 Tensors flat(t.begin(),t.begin()+OUTPUT);flat.insert(flat.end(),b.primal.fields.begin(),b.primal.fields.end());OptionalTensors result;
 for(int k=0;k<SignalSlots;++k){b.directions.push_back(directions[k]?*directions[k]:Tensor{});b.gradients.push_back(Tensor{});
  if(directions[k]||(mask&(int64_t(1)<<k)))STD_TORCH_CHECK(flat[k].defined()&&flat[k].scalar_type()==x.scalar_type(),"signal product requires floating input");
  if(directions[k]){tensor(*directions[k],x,x.scalar_type(),"signal direction");STD_TORCH_CHECK(directions[k]->sizes()==flat[k].sizes(),"invalid signal direction shape");}
  if(mask&(int64_t(1)<<k))b.gradients[k]=stable::new_zeros(flat[k],flat[k].sizes());result.push_back(b.gradients[k].defined()?std::optional<Tensor>(b.gradients[k]):std::nullopt);
 }
 if(product!=1)b.primal.output=stable::new_zeros(x,{n});
 if(x.is_cuda()){
#ifdef WITH_CUDA
 signal_gpu(t,b,kernel,support,direction);
#else
 STD_TORCH_CHECK(false,"Frontend native extension was built for CPU only");
#endif
 }else execute(SignalRows{b},t,support,direction,6,CpuLauncher{},kernel);
 if(product!=1)return {b.primal.output};return result;
}
void entropy_gpu(const Tensors&,const EntropyBuffers&,int,int,int);
OptionalTensors entropy(const OptionalTensors& geometry,const OptionalTensors& fields,const std::vector<double>& params,int64_t kernel,int64_t support,int64_t direction,int64_t row_start,const Tensors& grid,double width,int64_t radius,const std::optional<Tensor>& bar,const OptionalTensors& directions,int64_t mask,int64_t product,bool deterministic){
 EntropyBuffers b{};auto t=prepare(geometry,fields,params,kernel,support,direction,3,row_start,b.primal,grid,width,radius);const auto& x=t[QX];const auto n=x.size(0);
 STD_TORCH_CHECK(product>=0&&product<=2&&directions.size()==SignalSlots&&mask>=0&&mask<(int64_t(1)<<SignalSlots),"invalid entropy product layout/mode");
 b.grid=grid;b.width=width;b.radius=int(radius);b.mask=mask;b.product=int(product);b.deterministic=deterministic;b.bar=bar?*bar:Tensor{};if(bar)vector(*bar,x,x.scalar_type(),n,"entropy cotangent");
 Tensors flat(t.begin(),t.begin()+OUTPUT);flat.insert(flat.end(),b.primal.fields.begin(),b.primal.fields.end());OptionalTensors result;
 for(int k=0;k<SignalSlots;++k){b.directions.push_back(directions[k]?*directions[k]:Tensor{});b.gradients.push_back(Tensor{});
  if(directions[k]||(mask&(int64_t(1)<<k)))STD_TORCH_CHECK(flat[k].defined()&&flat[k].scalar_type()==x.scalar_type(),"entropy product requires floating input");
  if(directions[k]){tensor(*directions[k],x,x.scalar_type(),"entropy direction");STD_TORCH_CHECK(directions[k]->sizes()==flat[k].sizes(),"invalid entropy direction shape");}
  if(mask&(int64_t(1)<<k))b.gradients[k]=stable::new_zeros(flat[k],flat[k].sizes());result.push_back(b.gradients[k].defined()?std::optional<Tensor>(b.gradients[k]):std::nullopt);
 }
 if(product!=1)b.primal.output=stable::new_zeros(x,{n});
 if(x.is_cuda()){
#ifdef WITH_CUDA
 entropy_gpu(t,b,kernel,support,direction);
#else
 STD_TORCH_CHECK(false,"Frontend native extension was built for CPU only");
#endif
 }else execute(EntropyRows{b},t,support,direction,6,CpuLauncher{},kernel);
 if(product!=1)return {b.primal.output};return result;
}
STABLE_TORCH_LIBRARY_FRAGMENT(warpsph_frontend,m){m.def("shock_rows(Tensor?[] geometry, Tensor?[] fields, float[] params, int kernel, int support, int direction, int mode, int row_start) -> Tensor");m.impl("shock_rows",TORCH_BOX(&forward));m.def("shock_signal(Tensor?[] geometry, Tensor?[] fields, int kernel, int support, int direction, int mode, int row_start, Tensor[] grid, float width, int radius, Tensor? bar, Tensor?[] directions, int mask, int product, bool deterministic) -> Tensor?[]");m.impl("shock_signal",TORCH_BOX(&signal));m.def("shock_entropy(Tensor?[] geometry, Tensor?[] fields, float[] params, int kernel, int support, int direction, int row_start, Tensor[] grid, float width, int radius, Tensor? bar, Tensor?[] directions, int mask, int product, bool deterministic) -> Tensor?[]");m.impl("shock_entropy",TORCH_BOX(&entropy));}
}
