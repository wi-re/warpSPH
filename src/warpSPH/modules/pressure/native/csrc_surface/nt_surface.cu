// Split scalar instantiations to bound CUDA compilation; both owners retain
// all three dimensions, layouts and primal/reverse/JVP products.
#include "nt_surface.h"
namespace sph_native::frontend::surface_pressure {
void surface_gpu_float(const Tensors&,const Buffers&,int,int,int);
void surface_gpu_double(const Tensors&,const Buffers&,int,int,int);
void surface_gpu(const Tensors& t,const Buffers& b,int kernel,int support,int direction){const auto& x=t[QX];
 if(x.scalar_type()==ScalarType::Float)return surface_gpu_float(t,b,kernel,support,direction);
 if(x.scalar_type()==ScalarType::Double)return surface_gpu_double(t,b,kernel,support,direction);
 STD_TORCH_CHECK(false,"invalid surface pressure scalar");
}
}
