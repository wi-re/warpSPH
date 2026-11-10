#include "nt_reference.h"
#include "execution/cpu.h"
#include "torch/validation.h"
namespace sph_native::frontend::ac_reference {
void forward_gpu(const Tensors&,const Buffers&,int,int,int);
Tensors forward(const OptionalTensors& geometry,const OptionalTensors& fields,const std::vector<double>& params,const std::vector<int64_t>& flags,int64_t kernel,int64_t support,int64_t direction){
 STD_TORCH_CHECK(geometry.size()==OUTPUT&&fields.size()==FIELDS&&(params.size()==7||params.size()==8)&&(flags.size()==13||flags.size()==14)&&valid_kernel(kernel),"invalid reference ACSPH layout/kernel");Tensors input,v;for(const auto& t:geometry)input.push_back(t?*t:Tensor{});auto t=prepare_pair_geometry(input,support,direction);for(const auto& f:fields)v.push_back(f?*f:Tensor{});const auto& x=t[QX];const auto n=x.size(0),nr=t[RX].size(0);STD_TORCH_CHECK(x.size(1)==2,"reference ACSPH requires 2D");
 const double epsilon=params.size()==8?params[7]:(x.scalar_type()==ScalarType::Float?double(float(1e-7)):1e-15);
 STD_TORCH_CHECK(std::isfinite(epsilon)&&epsilon>0,"invalid reference gradient epsilon");
 Parameters p{params[0],params[1],params[2],params[3],params[4],params[5],params[6],epsilon,flags[0],flags[1],flags[2],bool(flags[3]),bool(flags[4]),int(flags[5]),bool(flags[6]),bool(flags[7]),bool(flags[8]),bool(flags[9]),bool(flags[10]),bool(flags[11]),bool(flags[12]),flags.size()==14&&bool(flags[13])};STD_TORCH_CHECK(p.mode>=0&&p.mode<=8&&p.row_start>=0&&nr>=n+p.row_start,"invalid reference ACSPH mode/global fields");
 auto field=[&](int k,bool vector=false,bool local=false){tensor(v[k],x,x.scalar_type(),"reference ACSPH field");STD_TORCH_CHECK(v[k].dim()==(vector?2:1)&&v[k].size(0)==(local?n:nr)&&(!vector||v[k].size(1)==2),"invalid reference ACSPH field at ",k);};field(QRHO,false,true);field(RRHO);field(QMAS,false,true);
 if(p.cells)field(CELL_POS,true);
 if(p.mode==0){field(VELOCITY,true);field(PRESSURE);field(PRIOR_LAMBDA);field(PRIOR_EDGE);field(BODY,true);}
 if(p.mode==1||p.mode==8)field(PRESSURE);
 if(p.mode==2){for(auto k:{VELOCITY,WALL_NORMAL,WALL_AVERAGE,VELOCITY_LAP,PRESSURE_GRAD})field(k,true);for(auto k:{PRESSURE,FLUID_DIV,PRESSURE_LAP,EDGE,FROZEN})field(k);}
 if(p.mode==3){field(VELOCITY,true);field(PRESSURE);field(LAMBDA);field(EDGE);field(NORMAL,true);}
 if(p.mode==5||p.mode==7){field(LAMBDA);field(NORMAL,true);}if(p.mode==6)field(RAW);
 const std::vector<std::vector<int>> shapes{{0,2,2,0,2},{0,2,2,0},{0,2,2,2,2,2,0,0,0,0},{2,2,0,2,0,2,2,0},{0,2},{0},{0},{0},{0,2,2,0,2,2,2,2}};Tensors outputs;for(int d:shapes[p.mode])outputs.push_back(d?stable::new_empty(x,{n,2}):stable::new_empty(x,{n}));Buffers b{v,outputs,p};
 if(x.is_cuda()){
#ifdef WITH_CUDA
 forward_gpu(t,b,kernel,support,direction);
#else
 STD_TORCH_CHECK(false,"Frontend native extension was built for CPU only");
#endif
 }else execute(Rows{b},t,support,direction,6,CpuLauncher{},kernel);return outputs;
}
STABLE_TORCH_LIBRARY_FRAGMENT(warpsph_frontend,m){m.def("ac_reference_rows(Tensor?[] geometry, Tensor?[] fields, float[] params, int[] flags, int kernel, int support, int direction) -> Tensor[]");m.impl("ac_reference_rows",TORCH_BOX(&forward));}
}
