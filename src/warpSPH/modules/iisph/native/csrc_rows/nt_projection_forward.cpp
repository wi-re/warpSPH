#include "nt_projection.h"
#include "execution/cpu.h"
#include "torch/validation.h"
namespace sph_native::frontend::projection {
void forward_gpu(const Tensors&,const Buffers&,int,int);
Tensor forward(const OptionalTensors& geometry,const OptionalTensors& fields,double normalization,int64_t kernel,int64_t support,int64_t mode,int64_t row_start){
 STD_TORCH_CHECK(geometry.size()==OUTPUT&&fields.size()==FIELDS,"invalid projection input layout");STD_TORCH_CHECK(valid_kernel(kernel)&&mode>=0&&mode<=6&&row_start>=0,"invalid projection mode/kernel/row prefix");
 Tensors input;for(const auto& t:geometry)input.push_back(t?*t:Tensor{});auto t=prepare_pair_geometry(input,support,0);
 Tensors v;for(const auto& f:fields)v.push_back(f?*f:Tensor{});const auto& x=t[QX];const auto n=x.size(0),nr=t[RX].size(0),D=x.size(1);
 STD_TORCH_CHECK(n<=INT64_MAX-row_start,"projection global row range overflows");const auto end=row_start+n,both=std::max(end,nr);
 auto field=[&](int k,int64_t count,bool vector=false){tensor(v[k],x,x.scalar_type(),"projection field");STD_TORCH_CHECK(v[k].dim()==(vector?2:1)&&v[k].size(0)>=count,"invalid projection field shape at ",k);if(vector)STD_TORCH_CHECK(v[k].size(1)==D,"invalid projection vector axes");};
 field(VOLUME,(mode==4||mode==5)?both:nr);
 if(mode==0)field(WALL,end,true);
 if(mode==2){field(WALL,end,true);field(VALUE,both,true);}
 if(mode==3){field(DENSITY,both);field(GRADIENT,end,true);field(WALL,end,true);field(CONTACT_PRESSURE,end);field(PRESSURE,both);}
 if(mode==4){field(GRADIENT,end,true);field(DENSITY,end);}
 if(mode==5){field(WALL,both,true);field(GRADIENT,end,true);field(CONTACT,both,true);field(DENOMINATOR,both);}
 if(mode==6){field(CONTACT,end,true);field(GRAVITY,end,true);}
 const bool vector=mode==0||mode==1||mode==3||mode==6;Tensor out=vector?stable::new_empty(x,{n,D}):stable::new_empty(x,{n});Buffers b{v,out,normalization,int(mode),row_start};
 if(x.is_cuda()){
#ifdef WITH_CUDA
 forward_gpu(t,b,kernel,support);
#else
 STD_TORCH_CHECK(false,"Frontend native extension was built for CPU only");
#endif
 }else execute(Rows<Serial>{b},t,support,0,6,CpuLauncher{},kernel);return out;
}
STABLE_TORCH_LIBRARY_FRAGMENT(warpsph_frontend,m){m.def("projection_rows(Tensor?[] geometry, Tensor?[] fields, float normalization, int kernel, int support, int mode, int row_start) -> Tensor");m.impl("projection_rows",TORCH_BOX(&forward));}
}
