#include "nt_surface.h"
#include "execution/gpu.cuh"
namespace sph_native::frontend::surface_pressure {
struct TypedRows_float {const Buffers& b;
 template<class T,int D,class Launch>void operator()(int64_t n,RowArgs<T,D>a,const Launch& launch)const{
  if constexpr(std::is_same_v<T,float>)Rows{b}(n,a,launch);
  else STD_TORCH_CHECK(false,"invalid typed pressure dispatch");
 }
};
void surface_gpu_float(const Tensors& t,const Buffers& b,int kernel,int support,int direction){const stable::accelerator::DeviceGuard guard(t[QX].get_device_index());execute(TypedRows_float{b},t,support,direction,6,GpuLauncher{current_stream(t[QX])},kernel);}
}
