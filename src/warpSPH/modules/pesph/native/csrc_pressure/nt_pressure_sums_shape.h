#pragma once
#include "nt_pressure_sums_trace.h"
namespace sph_native::frontend::pesph_sums {
// Reference scalar value and explicit d/dq equations, transcribed from the
// pinned core kernelFunctions files. Keep the taped clamp/pow paths: the
// support derivative is differentiated as written, not as a smooth Hessian.
template<class S>SPH_HD S integer_power(S x,int n){if(n>6){using std::pow;return pow(x,S(n));}S out(1);for(int k=0;k<n;++k)out*=x;return out;}
template<class S>SPH_HD S clamped_power(S x,int n){return integer_power(x<=S(0)?S(0):x>=S(1)?S(1):x,n);}
template<class S>SPH_HD S negative_power(S x,int n){return integer_power(x<S(0)?x:S(0),n);}
template<class S,int D>SPH_HD S shape_0(S q,int kernel){using std::pow;using std::exp;switch(kernel){
case 0:{
 if(D==1){
  return (clamped_power((S(1.0)-q),3)*(S(1.0)+(S(3.0)*q)));
 }else{
  return (clamped_power((S(1.0)-q),4)*(S(1.0)+(S(4.0)*q)));
 }
}
case 1:{
 if(D==1){
  return (clamped_power((S(1.0)-q),5)*((S(1.0)+(S(5.0)*q))+(S(8.0)*integer_power(q,2))));
 }else{
  return (clamped_power((S(1.0)-q),6)*((S(1.0)+(S(6.0)*q))+((S(35.0)/S(3.0))*integer_power(q,2))));
 }
}
case 2:{
 if(D==1){
  return (clamped_power((S(1.0)-q),7)*(((S(1.0)+(S(7.0)*q))+(S(19.0)*integer_power(q,2)))+(S(21.0)*integer_power(q,3))));
 }else{
  return (clamped_power((S(1.0)-q),8)*(((S(1.0)+(S(8.0)*q))+(S(25.0)*integer_power(q,2)))+(S(32.0)*integer_power(q,3))));
 }
}
case 20:{
 return integer_power((S(1.0)-integer_power(q,2)),3);
}
case 21:{
 return clamped_power((S(1.0)-q),3);
}
case 30:{
 return (clamped_power((S(1.0)-q),3)-(S(4.0)*clamped_power((S(0.5)-q),3)));
}
case 31:{
 return ((clamped_power((S(1.0)-q),4)-(S(5.0)*clamped_power((S(0.6)-q),4)))+(S(10.0)*clamped_power((S(0.2)-q),4)));
}
case 32:{
 return ((clamped_power((S(S(1.0))-q),5)-(S(S(6.0))*clamped_power(((S(S(2.0))/S(S(3.0)))-q),5)))+(S(S(15.0))*clamped_power(((S(S(1.0))/S(S(3.0)))-q),5)));
}
case 34:{
 if(q<S(0.14285714285714285)){
  const S q2=(q*q);
  return (S(0.20015469744749212)+(q2*(S(-1.924198250728863)+(q2*(S(8.571428571428571)+(q2*S(-20.0)))))));
 }
 return (((negative_power((q-S(1.0)),6)-(S(7.0)*negative_power((q-S(0.7142857142857143)),6)))+(S(21.0)*negative_power((q-S(0.42857142857142855)),6)))-(S(35.0)*negative_power((q-S(0.14285714285714285)),6)));
}
case 33:{
 return ((((S(56.0)*negative_power((q-S(0.25)),7))-(S(28.0)*negative_power((q-S(0.5)),7)))+(S(8.0)*negative_power((q-S(0.75)),7)))-negative_power((q-S(1.0)),7));
}
case 35:{
 const S quartic=((negative_power((q-S(1.0)),4)+(S(3.2)*negative_power((q-S(0.75)),4)))+(S(-18.8)*negative_power((q-S(0.5)),4)));
 const S linear=((S(-2.154228492776)*q)+S(0.981018558675));
 return ((q<=S(0.214108111463))?linear:quartic);
}
case 36:{
 return ((q<=S(1.0))?exp((((-S(128.0))*q)*q)):S(0.0));
}
case 40:{
 return ((((S((-0.5))*integer_power(q,3))+integer_power(q,2))+(S(0.5)/q))-S(1.0));
}
case 41:{
 if(q<S(0.5)){
  return (((S(2.0)*integer_power((S(1.0)-q),3))*integer_power(q,3))-(S(1.0)/S(64.0)));
 }else{
  return (integer_power((S(1.0)-q),3)*integer_power(q,3));
 }
}
case 42:{
 if(q>S(0.5)){
  return pow((((S((-4.0))*integer_power(q,2))+(S(6.0)*q))-S(2.0)),S(S(0.25)));
 }
 return S(0.0);
}
default:return S(0);}}
template<class S,int D>SPH_HD S shape_1(S q,int kernel){using std::pow;using std::exp;switch(kernel){
case 0:{
 if(D==1){
  return ((S((-12.0))*q)*clamped_power((S(1.0)-q),2));
 }else{
  return ((S((-20.0))*q)*clamped_power((S(1.0)-q),3));
 }
}
case 1:{
 if(D==1){
  return (((S((-14.0))*q)*((S(4.0)*q)+S(1.0)))*clamped_power((S(1.0)-q),4));
 }else{
  return ((((S((-56.0))/S(3.0))*q)*((S(5.0)*q)+S(1.0)))*clamped_power((S(1.0)-q),5));
 }
}
case 2:{
 if(D==1){
  return (((S((-6.0))*q)*(((S(35.0)*integer_power(q,2))+(S(18.0)*q))+S(3.0)))*clamped_power((S(1.0)-q),6));
 }else{
  return (((S((-22.0))*q)*(((S(16.0)*integer_power(q,2))+(S(7.0)*q))+S(1.0)))*clamped_power((S(1.0)-q),7));
 }
}
case 20:{
 return ((S((-6.0))*q)*integer_power((S(1.0)-integer_power(q,2)),2));
}
case 21:{
 return (S((-3.0))*clamped_power((S(1.0)-q),2));
}
case 30:{
 return ((S((-3.0))*clamped_power((S(1.0)-q),2))+(S(12.0)*clamped_power((S(0.5)-q),2)));
}
case 31:{
 return (((S((-4.0))*clamped_power((S(1.0)-q),3))+(S(20.0)*clamped_power((S(0.6)-q),3)))-(S(40.0)*clamped_power((S(0.2)-q),3)));
}
case 32:{
 return (((S(S((-5.0)))*clamped_power((S(S(1.0))-q),4))+(S(S(30.0))*clamped_power(((S(S(2.0))/S(S(3.0)))-q),4)))-(S(S(75.0))*clamped_power(((S(S(1.0))/S(S(3.0)))-q),4)));
}
case 34:{
 if(q<S(0.14285714285714285)){
  const S q2=(q*q);
  return (q*((S(2.0)*S(-1.924198250728863))+(q2*((S(4.0)*S(8.571428571428571))+((q2*S(6.0))*S(-20.0))))));
 }
 return ((((negative_power((q-S(1.0)),5)-(S(7.0)*negative_power((q-S(0.7142857142857143)),5)))+(S(21.0)*negative_power((q-S(0.42857142857142855)),5)))-(S(35.0)*negative_power((q-S(0.14285714285714285)),5)))*S(6.0));
}
case 33:{
 return (((((S(56.0)*negative_power((q-S(0.25)),6))-(S(28.0)*negative_power((q-S(0.5)),6)))+(S(8.0)*negative_power((q-S(0.75)),6)))-negative_power((q-S(1.0)),6))*S(7.0));
}
case 35:{
 const S quartic=(((S(4.0)*negative_power((q-S(1.0)),3))+(S(12.8)*negative_power((q-S(0.75)),3)))+(S(-75.2)*negative_power((q-S(0.5)),3)));
 const S linear=S(-2.154228492776);
 return ((q<=S(0.214108111463))?linear:quartic);
}
case 36:{
 const S e=exp((((-S(128.0))*q)*q));
 return ((q<=S(1.0))?(((-S(256.0))*q)*e):S(0.0));
}
case 40:{
 return (((S((-1.5))*integer_power(q,2))-(S(0.5)/integer_power(q,2)))+(S(2.0)*q));
}
case 41:{
 if(q<S(0.5)){
  return (S(2.0)*(((S((-3.0))*integer_power(q,2))*((S(2.0)*q)-S(1.0)))*integer_power((S(1.0)-q),2)));
 }else{
  return (((S((-3.0))*integer_power(q,2))*((S(2.0)*q)-S(1.0)))*integer_power((S(1.0)-q),2));
 }
}
case 42:{
 if(q>S(0.5)){
  return ((S(6.0)-(S(8.0)*q))/(S(4.0)*pow((((S((-4.0))*integer_power(q,2))+(S(6.0)*q))-S(2.0)),S(S(0.75)))));
 }
 return S(0.0);
}
default:return S(0);}}
}
