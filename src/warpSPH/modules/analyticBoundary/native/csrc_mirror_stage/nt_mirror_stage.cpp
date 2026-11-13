#include "nt_mirror_stage.h"
namespace sph_native::frontend::mirror_stage {
OptionalTensors products(const Tensors& v,const OptionalTensors& bars,const OptionalTensors& directions,const std::vector<int64_t>& indices,int64_t mode,bool approach,int64_t threads){
 STD_TORCH_CHECK(v.size()>=8&&v[1].dim()==3,"Mirror stage requires base inputs and body vectors");
 const auto B=v[1].size(0),K=8+2*B;
 STD_TORCH_CHECK(int64_t(v.size())==K&&int64_t(directions.size())==K&&bars.size()==2,"Invalid mirror stage input/product count");
 STD_TORCH_CHECK(mode>=0&&mode<=2&&(threads==32||threads==64||threads==128||threads==256),"Invalid mirror stage product/block size");
 const auto& x=v[0];STD_TORCH_CHECK(x.is_cuda()&&(x.scalar_type()==ScalarType::Float||x.scalar_type()==ScalarType::Double),"Native mirror stage requires CUDA FP32/FP64");
 STD_TORCH_CHECK(x.dim()==2&&(x.size(1)==2||x.size(1)==3)&&x.stride(1)==1,"Invalid mirror stage particle vectors");
 const auto N=x.size(0),D=x.size(1);
 auto continuous=[&](int64_t k){return k<6||(k>=8&&k<8+B);};
 for(int64_t k=0;k<K;++k){
  const auto type=continuous(k)?x.scalar_type():((k==6||k==7)?ScalarType::Int:ScalarType::Bool);
  STD_TORCH_CHECK(v[k].device()==x.device()&&v[k].scalar_type()==type,"Mirror stage dtype/device mismatch");
  if(directions[k]){const auto& t=*directions[k];STD_TORCH_CHECK(continuous(k)&&t.device()==x.device()&&t.scalar_type()==x.scalar_type()&&t.sizes()==v[k].sizes()&&t.is_contiguous(),"Invalid mirror stage direction");}
 }
 STD_TORCH_CHECK(v[1].size(1)==N&&v[1].size(2)==D&&v[1].stride(2)==1,"Invalid mirror stage body vectors");
 STD_TORCH_CHECK(v[2].dim()==2&&v[2].size(0)==B&&v[2].size(1)==N,"Invalid mirror stage Laplacian");
 for(int k:{3,6})STD_TORCH_CHECK(v[k].dim()==1&&v[k].size(0)==N,"Invalid mirror stage particle scalar");
 for(int k:{4,5})STD_TORCH_CHECK(v[k].numel()==1,"Mirror stage coefficients must be scalar");
 STD_TORCH_CHECK(v[7].dim()==1&&v[7].size(0)==B,"Invalid mirror stage body policy");
 for(int64_t b=0;b<B;++b){
  const auto& n=v[8+b];const auto& c=v[8+B+b];
  STD_TORCH_CHECK(n.dim()==2&&n.size(0)==N&&n.size(1)==D&&n.stride(1)==1&&c.dim()==1&&c.size(0)==N,"Invalid mirror stage normal/coverage shape");
 }
 for(int k=0;k<2;++k)if(bars[k]){const auto& t=*bars[k];STD_TORCH_CHECK(t.device()==x.device()&&t.scalar_type()==x.scalar_type()&&t.sizes()==v[k].sizes()&&t.is_contiguous(),"Invalid mirror stage cotangent");}
 for(auto k:indices)STD_TORCH_CHECK(k>=0&&k<K&&continuous(k),"Invalid mirror stage gradient index");
 STD_TORCH_CHECK(mode!=1||bars[0]||bars[1],"Mirror stage reverse requires a cotangent");
#ifdef WITH_CUDA
 return cuda_products(v,bars,directions,indices,int(mode),approach,int(D),int(threads));
#else
 STD_TORCH_CHECK(false,"Frontend native extension was built for CPU only");
#endif
}
STABLE_TORCH_LIBRARY_FRAGMENT(warpsph_frontend,m){m.def("mirror_stage_products(Tensor[] inputs, Tensor?[] bars, Tensor?[] directions, int[] indices, int mode, bool approach, int threads) -> Tensor?[]");m.impl("mirror_stage_products",TORCH_BOX(&products));}
}
