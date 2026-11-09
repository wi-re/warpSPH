#include "acoustic_cases.h"
#include <cuda_runtime.h>
#include <iostream>
#include <stdexcept>
static void check(cudaError_t error){if(error!=cudaSuccess)throw std::runtime_error(cudaGetErrorString(error));}
template<class T>__global__ void acoustic_ranges(int* out){*out=acoustic_cases<T>();}
int main(){
 int devices=0;if(cudaGetDeviceCount(&devices)!=cudaSuccess||!devices)return 77;
 try{
  int* result=nullptr;check(cudaMallocManaged(&result,2*sizeof(int)));
  cudaStream_t stream;check(cudaStreamCreate(&stream));
  acoustic_ranges<float><<<1,1,0,stream>>>(result);acoustic_ranges<double><<<1,1,0,stream>>>(result+1);
  check(cudaGetLastError());check(cudaStreamSynchronize(stream));
  const int a=result[0],b=result[1];check(cudaFree(result));check(cudaStreamDestroy(stream));
  if(a||b){std::cerr<<"GPU acoustic range check failed: "<<a<<" "<<b<<"\n";return 1;}
 }catch(const std::exception& error){std::cerr<<error.what()<<"\n";return 1;}
 std::cout<<"GPU acoustic primal/JVP/VJP analytic range checks passed FP32/FP64\n";
}
