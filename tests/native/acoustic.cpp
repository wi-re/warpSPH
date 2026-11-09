#include "acoustic_cases.h"
#include <iostream>
int main(){const int a=acoustic_cases<float>(),b=acoustic_cases<double>();if(a||b){std::cerr<<"Acoustic range check failed: "<<a<<" "<<b<<"\n";return 1;}std::cout<<"Acoustic primal/JVP/VJP analytic range checks passed FP32/FP64\n";}
