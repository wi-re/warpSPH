#pragma once
#include "nt_pressure_sums_shape.h"
namespace sph_native::frontend::pesph_force {
using pesph_sums::integer_power;using pesph_sums::clamped_power;using pesph_sums::negative_power;
// Explicit reference second derivative for the custom force Hessian.
template<class S,int D>SPH_HD S shape_second(S q,int kernel){using std::pow;using std::exp;switch(kernel){
case 0:{
 if(D==1){
  return (S((-12.0))*(((S(3.0)*integer_power(q,2))-(S(4.0)*q))+S(1.0)));
 }else{
  return ((S(20.0)*((S(4.0)*q)-S(1.0)))*clamped_power((S(1.0)-q),2));
 }
}
case 1:{
 if(D==1){
  return ((S(14.0)*(((S(24.0)*integer_power(q,2))-(S(3.0)*q))-S(1.0)))*clamped_power((S(1.0)-q),3));
 }else{
  return (((S(56.0)/S(3.0))*(((S(35.0)*integer_power(q,2))-(S(4.0)*q))-S(1.0)))*clamped_power((S(1.0)-q),4));
 }
}
case 2:{
 if(D==1){
  return ((S(18.0)*((((S(105.0)*integer_power(q,3))+(S(13.0)*integer_power(q,2)))-(S(5.0)*q))-S(1.0)))*clamped_power((S(1.0)-q),5));
 }else{
  return ((S(22.0)*((((S(160.0)*integer_power(q,3))+(S(15.0)*integer_power(q,2)))-(S(6.0)*q))-S(1.0)))*clamped_power((S(1.0)-q),6));
 }
}
case 20:{
 return (S((-6.0))*(((S(5.0)*integer_power(q,4))-(S(6.0)*integer_power(q,2)))+S(1.0)));
}
case 21:{
 return (S(6.0)*(S(1.0)-q));
}
case 30:{
 if(q>=S(0.5)){
  return (S(6.0)*(S(1.0)-q));
 }else{
  return ((S(6.0)*(S(1.0)-q))-(S(24.0)*(S(0.5)-q)));
 }
}
case 31:{
 return (((S(12.0)*clamped_power((S(1.0)-q),2))-(S(60.0)*clamped_power((S(0.6)-q),2)))+(S(120.0)*clamped_power((S(0.2)-q),2)));
}
case 32:{
 return (((S(S(20.0))*clamped_power((S(S(1.0))-q),3))-(S(S(120.0))*clamped_power(((S(S(2.0))/S(S(3.0)))-q),3)))+(S(S(300.0))*clamped_power(((S(S(1.0))/S(S(3.0)))-q),3)));
}
case 34:{
 if(q<S(0.14285714285714285)){
  const S q2=(q*q);
  return ((S(2.0)*S(-1.924198250728863))+(q2*((S(12.0)*S(8.571428571428571))+((q2*S(30.0))*S(-20.0)))));
 }
 return ((((negative_power((q-S(1.0)),4)-(S(7.0)*negative_power((q-S(0.7142857142857143)),4)))+(S(21.0)*negative_power((q-S(0.42857142857142855)),4)))-(S(35.0)*negative_power((q-S(0.14285714285714285)),4)))*S(30.0));
}
case 33:{
 return (((((S(56.0)*negative_power((q-S(0.25)),5))-(S(28.0)*negative_power((q-S(0.5)),5)))+(S(8.0)*negative_power((q-S(0.75)),5)))-negative_power((q-S(1.0)),5))*S(42.0));
}
case 35:{
 const S quartic=(((S(12.0)*negative_power((q-S(1.0)),2))+(S(38.400000000000006)*negative_power((q-S(0.75)),2)))+(S(-225.60000000000002)*negative_power((q-S(0.5)),2)));
 return ((q<=S(0.214108111463))?S(0.0):quartic);
}
case 36:{
 const S e=exp((((-S(128.0))*q)*q));
 return ((q<=S(1.0))?((((S(65536.0)*q)*q)-S(256.0))*e):S(0.0));
}
case 40:{
 return (((S(1.0)/integer_power(q,3))-(S(3.0)*q))+S(2.0));
}
case 41:{
 if(q<S(0.5)){
  return (S(2.0)*((S(6.0)*q)*((((S((-5.0))*integer_power(q,3))+(S(10.0)*integer_power(q,2)))-(S(6.0)*q))+S(1.0))));
 }else{
  return ((S(6.0)*q)*((((S((-5.0))*integer_power(q,3))+(S(10.0)*integer_power(q,2)))-(S(6.0)*q))+S(1.0)));
 }
}
case 42:{
 if(q>S(0.5)){
  return ((((S(16.0)*integer_power(q,2))-(S(24.0)*q))+S(11.0))/((S(8.0)*pow((((S((-4.0))*integer_power(q,2))+(S(6.0)*q))-S(2.0)),S(S(0.75))))*(((S(2.0)*integer_power(q,2))-(S(3.0)*q))+S(1.0))));
 }
 return S(0.0);
}
default:return S(0);}}
}
