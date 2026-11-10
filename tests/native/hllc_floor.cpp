#include "hllc_floor_cases.h"
#include <iostream>
int main(){int a=hllc_floor_cases<float>(),b=hllc_floor_cases<double>();if(a||b){std::cerr<<"HLLC floor check failed: "<<a<<" "<<b<<"\n";return 1;}std::cout<<"HLLC floor primal and independent VJP passed FP32/FP64\n";}
