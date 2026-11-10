#include "nt_gsph_products.h"
#include "native/csrc/gradient_cast.h"
#include "execution/cpu.h"
#include "torch/validation.h"
namespace sph_native::frontend::godunov {
void forward_gpu(const Tensors&,const Buffers&,int,int,int);
Tensors prepare(const OptionalTensors& geometry,const OptionalTensors& fields,const std::vector<double>& params,const std::vector<int64_t>& flags,int64_t kernel,int64_t support,int64_t direction,int64_t row_start,Buffers& b,const Tensors& grid={},double width=0,int64_t radius=0){
 STD_TORCH_CHECK(geometry.size()==OUTPUT&&fields.size()==FIELDS&&params.size()==7&&flags.size()==9&&valid_kernel(kernel)&&row_start>=0,"invalid Godunov input layout/kernel");Tensors input,v;for(const auto& t:geometry)input.push_back(t?*t:Tensor{});auto t=grid::prepare(input,support,direction,grid,width,radius);for(const auto& f:fields)v.push_back(f?*f:Tensor{});const auto& x=t[QX];const auto n=x.size(0),nr=t[RX].size(0),D=x.size(1);
 Parameters p{params[0],params[1],params[2],params[3],params[4],params[5],params[6],int(flags[0]),int(flags[1]),int(flags[2]),int(flags[3]),int(flags[4]),bool(flags[5]),bool(flags[6]),bool(flags[7]),bool(flags[8])};
 STD_TORCH_CHECK(p.mode>=0&&p.mode<=2&&p.state_limiter>=0&&p.state_limiter<=3&&p.solver>=0&&p.solver<=5,"invalid Godunov modes");
 auto field=[&](int k,int64_t count,std::vector<int64_t> axes){tensor(v[k],x,x.scalar_type(),"Godunov field");STD_TORCH_CHECK(v[k].dim()==int64_t(axes.size()+1)&&v[k].size(0)==count,"invalid Godunov field at ",k);for(size_t d=0;d<axes.size();++d)STD_TORCH_CHECK(v[k].size(d+1)==axes[d],"invalid Godunov field axes");};
 if(p.mode==0||p.mode==2){field(QH,n,{});field(RH,nr,{});}if(p.mode!=0){field(QRHO,n,{});field(RRHO,nr,{});field(QVEL,n,{D});field(RVEL,nr,{D});field(QP,n,{});field(RP,nr,{});if(p.order>=2){field(QJ,n,{D,D});field(RJ,nr,{D,D});if(p.mode==2||p.reconstruct){field(QG,n,{2,D});field(RG,nr,{2,D});}}if(p.centred&&p.half_dt>0)field(QACC,n,{D});if(p.mode==2){field(QGRHO,n,{D});field(RGRHO,nr,{D});}}
 b={v,{},p,row_start,grid,width,int(radius)};return t;
}
Tensors forward(const OptionalTensors& geometry,const OptionalTensors& fields,const std::vector<double>& params,const std::vector<int64_t>& flags,int64_t kernel,int64_t support,int64_t direction,int64_t row_start){
 Buffers b{};auto t=prepare(geometry,fields,params,flags,kernel,support,direction,row_start,b);const auto& x=t[QX];const auto n=x.size(0),D=x.size(1);b.outputs={stable::new_empty(x,{n,D}),stable::new_empty(x,{n})};
 if(x.is_cuda()){
#ifdef WITH_CUDA
 forward_gpu(t,b,kernel,support,direction);
#else
 STD_TORCH_CHECK(false,"Frontend native extension was built for CPU only");
#endif
 }else execute(Rows<Serial>{b},t,support,direction,6,CpuLauncher{},kernel);return b.outputs;
}
Tensors gsph_forward(const OptionalTensors& geometry,const OptionalTensors& fields,const std::vector<double>& params,const std::vector<int64_t>& flags,int64_t kernel,int64_t support,int64_t direction,int64_t row_start,const Tensors& grid,double width,int64_t radius){
 Buffers b{};auto t=prepare(geometry,fields,params,flags,kernel,support,direction,row_start,b,grid,width,radius);STD_TORCH_CHECK(b.p.mode==1,"invalid simplified Godunov primal mode");const auto& x=t[QX];const auto n=x.size(0),D=x.size(1);b.outputs={stable::new_empty(x,{n,D}),stable::new_empty(x,{n})};
 if(x.is_cuda()){
#ifdef WITH_CUDA
 forward_gpu(t,b,kernel,support,direction);
#else
 STD_TORCH_CHECK(false,"Frontend native extension was built for CPU only");
#endif
 }else execute(Rows<Serial>{b},t,support,direction,6,CpuLauncher{},kernel);return b.outputs;
}
void gsph_gpu(const Tensors&,const GsphBuffers&,int,int,int);
OptionalTensors gsph_product(const OptionalTensors& geometry,const OptionalTensors& fields,const std::vector<double>& params,const std::vector<int64_t>& flags,int64_t kernel,int64_t support,int64_t direction,int64_t row_start,const Tensors& grid,double width,int64_t radius,const OptionalTensors& bars,const OptionalTensors& directions,int64_t mask,bool jvp,bool deterministic,const std::vector<int64_t>& aliases){
 GsphBuffers b{};auto t=prepare(geometry,fields,params,flags,kernel,support,direction,row_start,b.primal,grid,width,radius);const auto& x=t[QX];const auto n=x.size(0),D=x.size(1);
 STD_TORCH_CHECK(b.primal.p.mode==1&&directions.size()==GsphSlots&&bars.size()==2&&mask>=0&&mask<(int64_t(1)<<GsphSlots),"invalid simplified Godunov product layout/mode");
 b.mask=mask;b.jvp=jvp;b.deterministic=deterministic;
 for(int k=0;k<2;++k){b.bars.push_back(bars[k]?*bars[k]:Tensor{});if(bars[k]){tensor(*bars[k],x,x.scalar_type(),"Godunov cotangent");const std::vector<int64_t> shape=k==0?std::vector<int64_t>{n,D}:std::vector<int64_t>{n};STD_TORCH_CHECK(bars[k]->dim()==int64_t(shape.size())&&bars[k]->size(0)==n&&(k==1||bars[k]->size(1)==D),"invalid Godunov cotangent shape");}}
 Tensors flat(t.begin(),t.begin()+OUTPUT);flat.insert(flat.end(),b.primal.fields.begin(),b.primal.fields.end());OptionalTensors result;
 for(int k=0;k<GsphSlots;++k){b.directions.push_back(directions[k]?*directions[k]:Tensor{});b.gradients.push_back(Tensor{});
  if(directions[k]||(mask&(int64_t(1)<<k)))STD_TORCH_CHECK(flat[k].defined()&&flat[k].scalar_type()==x.scalar_type(),"Godunov product requires floating input");
  if(directions[k]){tensor(*directions[k],x,x.scalar_type(),"Godunov direction");STD_TORCH_CHECK(directions[k]->sizes()==flat[k].sizes(),"invalid Godunov direction shape");}
  if(mask&(int64_t(1)<<k))b.gradients[k]=stable::new_zeros(flat[k],flat[k].sizes(),x.scalar_type()==ScalarType::Float?ScalarType::Double:x.scalar_type());result.push_back(b.gradients[k].defined()?std::optional<Tensor>(b.gradients[k]):std::nullopt);
 }
 if(jvp)b.primal.outputs={stable::new_zeros(x,{n,D}),stable::new_zeros(x,{n})};
 if(x.is_cuda()){
#ifdef WITH_CUDA
 gsph_gpu(t,b,kernel,support,direction);
#else
 STD_TORCH_CHECK(false,"Frontend native extension was built for CPU only");
#endif
 }else execute(GsphRows{b},t,support,direction,6,CpuLauncher{},kernel);
 if(jvp)return {b.primal.outputs[0],b.primal.outputs[1]};
 if(x.scalar_type()==ScalarType::Float){
#ifdef WITH_CUDA
  if(x.is_cuda()){extern OptionalTensors gsph_cast_gpu(const Tensors&,const Tensors&,const std::vector<int64_t>&);return gsph_cast_gpu(b.gradients,flat,aliases);}
#endif
  return cast_gradients<GsphSlots>(b.gradients,flat,aliases,CpuLauncher{});
 }return result;
}
STABLE_TORCH_LIBRARY_FRAGMENT(warpsph_frontend,m){m.def("godunov_rows(Tensor?[] geometry, Tensor?[] fields, float[] params, int[] flags, int kernel, int support, int direction, int row_start) -> Tensor[]");m.impl("godunov_rows",TORCH_BOX(&forward));m.def("gsph_product(Tensor?[] geometry, Tensor?[] fields, float[] params, int[] flags, int kernel, int support, int direction, int row_start, Tensor[] grid, float width, int radius, Tensor?[] bars, Tensor?[] directions, int mask, bool jvp, bool deterministic, int[] aliases=[]) -> Tensor?[]");m.impl("gsph_product",TORCH_BOX(&gsph_product));m.def("gsph_rows(Tensor?[] geometry, Tensor?[] fields, float[] params, int[] flags, int kernel, int support, int direction, int row_start, Tensor[] grid, float width, int radius) -> Tensor[]");m.impl("gsph_rows",TORCH_BOX(&gsph_forward));}
}
