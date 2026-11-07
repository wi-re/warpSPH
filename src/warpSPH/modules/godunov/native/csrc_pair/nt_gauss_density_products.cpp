#include "nt_gauss_density_products.h"
#include "execution/cpu.h"
#include "torch/validation.h"
namespace sph_native::frontend::godunov {
Tensors prepare(const OptionalTensors&,const OptionalTensors&,const std::vector<double>&,const std::vector<int64_t>&,int64_t,int64_t,int64_t,int64_t,Buffers&,const Tensors&,double,int64_t);
void gaussian_gpu(const Tensors&,const GaussianBuffers&,int,int,int);
OptionalTensors gaussian_products(const OptionalTensors& geometry,const OptionalTensors& fields,const std::vector<double>& params,const std::vector<int64_t>& flags,int64_t kernel,int64_t support,int64_t direction,int64_t row_start,const Tensors& grid,double width,int64_t radius,const OptionalTensors& bars,const OptionalTensors& directions,int64_t mask,int64_t product,bool deterministic){
 GaussianBuffers b{};auto t=prepare(geometry,fields,params,flags,kernel,support,direction,row_start,b.primal,grid,width,radius);const auto& x=t[QX];const auto n=x.size(0),D=x.size(1);
 STD_TORCH_CHECK(b.primal.p.mode==0&&product>=0&&product<=2&&directions.size()==GaussianSlots&&bars.size()==2&&mask>=0&&mask<(int64_t(1)<<GaussianSlots),"invalid simplified Godunov product layout/mode");
 vector(t[MASS],x,x.scalar_type(),t[RX].size(0),"reference masses");
 b.mask=mask;b.product=int(product);b.deterministic=deterministic;
 for(int k=0;k<2;++k){b.bars.push_back(bars[k]?*bars[k]:Tensor{});if(bars[k]){tensor(*bars[k],x,x.scalar_type(),"Godunov cotangent");const std::vector<int64_t> shape=k==0?std::vector<int64_t>{n,D}:std::vector<int64_t>{n};STD_TORCH_CHECK(bars[k]->dim()==int64_t(shape.size())&&bars[k]->size(0)==n&&(k==1||bars[k]->size(1)==D),"invalid Godunov cotangent shape");}}
 Tensors flat(t.begin(),t.begin()+OUTPUT);flat.insert(flat.end(),b.primal.fields.begin(),b.primal.fields.end());OptionalTensors result;
 for(int k=0;k<GaussianSlots;++k){b.directions.push_back(directions[k]?*directions[k]:Tensor{});b.gradients.push_back(Tensor{});
  if(directions[k]||(mask&(int64_t(1)<<k)))STD_TORCH_CHECK(flat[k].defined()&&flat[k].scalar_type()==x.scalar_type(),"Godunov product requires floating input");
  if(directions[k]){tensor(*directions[k],x,x.scalar_type(),"Godunov direction");STD_TORCH_CHECK(directions[k]->sizes()==flat[k].sizes(),"invalid Godunov direction shape");}
  if(mask&(int64_t(1)<<k))b.gradients[k]=stable::new_zeros(flat[k],flat[k].sizes());result.push_back(b.gradients[k].defined()?std::optional<Tensor>(b.gradients[k]):std::nullopt);
 }
 if(product!=1)b.primal.outputs={stable::new_zeros(x,{n,D}),stable::new_zeros(x,{n})};
 if(x.is_cuda()){
#ifdef WITH_CUDA
 gaussian_gpu(t,b,kernel,support,direction);
#else
 STD_TORCH_CHECK(false,"Frontend native extension was built for CPU only");
#endif
 }else execute(GaussianRows{b},t,support,direction,6,CpuLauncher{},kernel);
 if(product!=1)return {b.primal.outputs[0],b.primal.outputs[1]};return result;
}
STABLE_TORCH_LIBRARY_FRAGMENT(warpsph_frontend,m){m.def("gaussian_density_products(Tensor?[] geometry, Tensor?[] fields, float[] params, int[] flags, int kernel, int support, int direction, int row_start, Tensor[] grid, float width, int radius, Tensor?[] bars, Tensor?[] directions, int mask, int product, bool deterministic) -> Tensor?[]");m.impl("gaussian_density_products",TORCH_BOX(&gaussian_products));}
}
