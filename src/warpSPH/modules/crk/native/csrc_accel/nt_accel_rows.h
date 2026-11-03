#pragma once
#include "nt_accel_operator.h"
#include "execution/dispatch.h"
namespace sph_native::frontend::crk_force {
struct Buffers {Tensors fields,outputs;Parameters parameters;};
template<class Executor> struct Rows {
    const Buffers& buffers;
    template<class T,int D,class Launch>
    void operator()(int64_t n,RowArgs<T,D> a,const Launch& launch)const {
        Fields<T,D> f{};f.geometry=a;f.parameters=buffers.parameters;
        for(int k=0;k<FIELDS;++k)f.values[k]=ptr<T>(buffers.fields[k]);
        f.acceleration=buffers.outputs[0].mutable_data_ptr<T>();
        f.pressure_pairs=buffers.outputs[1].mutable_data_ptr<T>();
        f.viscosity_pairs=buffers.outputs[2].mutable_data_ptr<T>();
        f.rate=buffers.outputs[3].mutable_data_ptr<T>();
        f.work=buffers.fields[WORK].defined()?buffers.fields[WORK].mutable_data_ptr<T>():nullptr;
        Executor{}(n,Operator<T,D>{f},Loader<T,D>{f},a,launch);
    }
};
struct Serial {
    template<class Op,class Load,class T,int D,class Launch>
    void operator()(int64_t n,Op op,Load loader,const RowArgs<T,D>& a,const Launch& launch)const {
        neighborhood::launch_serial_csr(n,op,loader,a,launch);
    }
};
} // namespace sph_native::frontend::crk_force
