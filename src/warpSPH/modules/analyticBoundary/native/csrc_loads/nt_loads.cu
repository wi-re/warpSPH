#include "nt_loads.h"
#include "execution/gpu.cuh"
#include <type_traits>
#include <limits>

namespace sph_native::frontend::wall_loads {
using sph_native::stable::accelerator::DeviceGuard;
using sph_native::current_stream;

template<class T> struct VectorRows { const T* data; int64_t body_stride,row_stride; };
template<class T> struct Inputs {
    VectorRows<T> G,A,V;
    const T *P,*rho,*x,*mass,*centers,*threshold;
    const int32_t* surface;
    int64_t p_stride,rho_stride,x_stride,m_stride,c_stride,s_stride;
    int64_t particles,bodies,tiles,work_per_tile;
};

template<class T> __device__ T maximum(T a,T b) { return a>b?a:b; }
template<class T> __device__ T minimum(T a,T b) { return a<b?a:b; }

// Warp-local trees followed by one tree over the warp sums. No atomics,
// initialization launch, input copies, or wider accumulator.
template<class T,int K> __device__ void block_sum(T (&values)[K]) {
    __shared__ T warp_sums[K][8]; // At most 256 threads, validated at binding.
    const int lane=threadIdx.x%32, warp=threadIdx.x/32;
    #pragma unroll
    for(int c=0;c<K;++c) {
        T value=values[c];
        #pragma unroll
        for(int offset=16;offset>0;offset/=2) value+=__shfl_down_sync(0xffffffff,value,offset);
        if(lane==0) warp_sums[c][warp]=value;
    }
    __syncthreads();
    if(warp==0) {
        #pragma unroll
        for(int c=0;c<K;++c) {
            T value=lane<int(blockDim.x/32)?warp_sums[c][lane]:T(0);
            #pragma unroll
            for(int offset=16;offset>0;offset/=2) value+=__shfl_down_sync(0xffffffff,value,offset);
            values[c]=value;
        }
    }
}

template<class T,int D> __global__ void particle_loads(Inputs<T> a,T* partial) {
    constexpr int C=D==2?3:6;
    const int64_t body=blockIdx.x/a.tiles, tile=blockIdx.x%a.tiles;
    const int64_t first=tile*a.work_per_tile+threadIdx.x;
    const int64_t stop=minimum((tile+1)*a.work_per_tile,a.particles);
    T load[2*C]={};
    for(int64_t particle=first;particle<stop;particle+=blockDim.x) {
        T G[D],A[D],lever[D],force[D],viscous[D],numerator(0),denominator(0);
        #pragma unroll
        for(int axis=0;axis<D;++axis) {
            G[axis]=a.G.data[body*a.G.body_stride+particle*a.G.row_stride+axis];
            A[axis]=a.A.data[body*a.A.body_stride+particle*a.A.row_stride+axis];
            numerator+=A[axis]*G[axis];denominator+=G[axis]*G[axis];
        }
        const T P=a.P[particle*a.p_stride], positive=maximum(P,T(0));
        const T sign=P>=T(0)||a.surface[particle*a.s_stride]==1?T(1):T(-1);
        const T quotient=numerator/maximum(denominator,a.threshold[0]);
        T removed(0);
        if(quotient<T(0)) {
            if constexpr(std::is_same_v<T,double>) {
                const T theta=minimum(maximum(positive/maximum(-quotient,T(1e-300)),T(0)),T(1));
                removed=(T(1)-theta)*quotient;
            } else removed=minimum(quotient+positive,T(0));
        }
        const T inverse_density=T(1)/a.rho[particle*a.rho_stride];
        const T negative_mass=-a.mass[particle*a.m_stride];
        #pragma unroll
        for(int axis=0;axis<D;++axis) {
            const T effective_A=A[axis]-removed*G[axis];
            const T acceleration=-((positive+sign*P)*G[axis]+effective_A)*inverse_density;
            force[axis]=negative_mass*acceleration;
            viscous[axis]=negative_mass*a.V.data[body*a.V.body_stride+particle*a.V.row_stride+axis];
            lever[axis]=a.x[particle*a.x_stride+axis]-a.centers[body*a.c_stride+axis];
            load[axis]+=force[axis];load[C+axis]+=viscous[axis];
        }
        if constexpr(D==2) {
            load[2]+=lever[0]*force[1]-lever[1]*force[0];
            load[C+2]+=lever[0]*viscous[1]-lever[1]*viscous[0];
        } else {
            #pragma unroll
            for(int axis=0;axis<3;++axis) {
                constexpr int count=3;
                const int j=(axis+1)%count,k=(axis+2)%count;
                load[D+axis]+=lever[j]*force[k]-lever[k]*force[j];
                load[C+D+axis]+=lever[j]*viscous[k]-lever[k]*viscous[j];
            }
        }
    }
    block_sum<T,2*C>(load);
    if(threadIdx.x==0) {
        #pragma unroll
        for(int c=0;c<C;++c) {
            partial[((tile*2)*a.bodies+body)*C+c]=load[c];
            partial[((tile*2+1)*a.bodies+body)*C+c]=load[C+c];
        }
    }
}

template<class T,int C> __global__ void sum_tiles(const T* partial,T* result,int64_t tiles,int64_t bodies) {
    const int64_t term=blockIdx.x/bodies,body=blockIdx.x%bodies;
    T load[C]={};
    for(int64_t tile=threadIdx.x;tile<tiles;tile+=blockDim.x) {
        #pragma unroll
        for(int c=0;c<C;++c) load[c]+=partial[((tile*2+term)*bodies+body)*C+c];
    }
    block_sum<T,C>(load);
    if(threadIdx.x==0) {
        #pragma unroll
        for(int c=0;c<C;++c) result[(term*bodies+body)*C+c]=load[c];
    }
}

template<class T,int D> Tensor run(const Tensors& v,int threads,int work_per_tile,bool tiled) {
    constexpr int C=D==2?3:6;
    const auto& P=v[2];const int64_t n=P.size(0),bodies=v[8].size(0);
    const auto result=sph_native::stable::new_empty(P,{2,bodies,C});
    if(bodies==0) return result;
    const int64_t tiles=tiled?std::max<int64_t>(1,n/work_per_tile+(n%work_per_tile!=0)):1;
    STD_TORCH_CHECK(bodies*tiles<=std::numeric_limits<int32_t>::max(),"load grid too large");
    const Tensor partial=tiles==1?result:sph_native::stable::new_empty(P,{tiles,2,bodies,C});
    Inputs<T> a{};
    a.G={v[0].const_data_ptr<T>(),v[0].stride(0),v[0].stride(1)};
    a.A={v[1].const_data_ptr<T>(),v[1].stride(0),v[1].stride(1)};
    a.V={v[5].const_data_ptr<T>(),v[5].stride(0),v[5].stride(1)};
    a.P=P.const_data_ptr<T>();a.p_stride=P.stride(0);a.rho=v[4].const_data_ptr<T>();a.rho_stride=v[4].stride(0);
    a.x=v[6].const_data_ptr<T>();a.x_stride=v[6].stride(0);a.mass=v[7].const_data_ptr<T>();a.m_stride=v[7].stride(0);
    a.centers=v[8].const_data_ptr<T>();a.c_stride=v[8].stride(0);a.threshold=v[9].const_data_ptr<T>();
    a.surface=v[3].const_data_ptr<int32_t>();a.s_stride=v[3].stride(0);a.particles=n;a.bodies=bodies;a.tiles=tiles;
    a.work_per_tile=tiled?work_per_tile:std::max<int64_t>(n,1);
    const auto stream=current_stream(P);
    particle_loads<T,D><<<unsigned(bodies*tiles),threads,0,stream>>>(a,partial.mutable_data_ptr<T>());
    if(tiles>1) sum_tiles<T,C><<<unsigned(2*bodies),threads,0,stream>>>(partial.const_data_ptr<T>(),result.mutable_data_ptr<T>(),tiles,bodies);
    const auto error=cudaGetLastError();if(error!=cudaSuccess) throw std::runtime_error(cudaGetErrorString(error));
    return result;
}

Tensor cuda_loads(const Tensors& v,int D,int threads,int work_per_tile,bool tiled) {
    const DeviceGuard guard(v[2].get_device_index());
    if(v[2].scalar_type()==sph_native::ScalarType::Float) return D==2?run<float,2>(v,threads,work_per_tile,tiled):run<float,3>(v,threads,work_per_tile,tiled);
    return D==2?run<double,2>(v,threads,work_per_tile,tiled):run<double,3>(v,threads,work_per_tile,tiled);
}
// Local first-order algebra. The primal branches are frozen at the live input;
// clamp ties follow torch.clamp (inclusive self derivative).
template<class T> struct Dual {
    T v,d;
    __device__ Dual(T value=T(0),T direction=T(0)):v(value),d(direction){}
    __device__ Dual operator+(Dual b) const{return {v+b.v,d+b.d};}
    __device__ Dual operator-(Dual b) const{return {v-b.v,d-b.d};}
    __device__ Dual operator-() const{return {-v,-d};}
    __device__ Dual operator*(Dual b) const{return {v*b.v,d*b.v+v*b.d};}
    __device__ Dual operator/(Dual b) const{return {v/b.v,(d-(v/b.v)*b.d)/b.v};}
};
template<class T> __device__ Dual<T> maximum(Dual<T> a,Dual<T> b){return a.v>=b.v?a:b;}
template<class T> __device__ Dual<T> minimum(Dual<T> a,Dual<T> b){return a.v<=b.v?a:b;}
template<class T> __device__ T value(T a){return a;}
template<class T> __device__ T value(Dual<T> a){return a.v;}
template<class S,int D> struct Local {S G[D],A[D],V[D],x[D],c[D],P,rho,m,t;int surface;};
template<class T> __device__ T read(const T* p,int64_t i){return p?p[i]:T(0);}
template<class T,int D> __device__ Local<T,D> local(const Inputs<T>& a,int64_t b,int64_t n) {
    Local<T,D> l{};
    #pragma unroll
    for(int j=0;j<D;++j){
        l.G[j]=read(a.G.data,b*a.G.body_stride+n*a.G.row_stride+j);
        l.A[j]=read(a.A.data,b*a.A.body_stride+n*a.A.row_stride+j);
        l.V[j]=read(a.V.data,b*a.V.body_stride+n*a.V.row_stride+j);
        l.x[j]=read(a.x,n*a.x_stride+j);l.c[j]=read(a.centers,b*a.c_stride+j);
    }
    l.P=read(a.P,n*a.p_stride);l.rho=read(a.rho,n*a.rho_stride);
    l.m=read(a.mass,n*a.m_stride);l.t=read(a.threshold,0);
    l.surface=a.surface?a.surface[n*a.s_stride]:0;return l;
}
template<class S,class T,int D> __device__ void forces(const Local<S,D>& l,S (&p)[D],S (&v)[D]) {
    S dot(0),gg(0);
    #pragma unroll
    for(int j=0;j<D;++j){dot=dot+l.A[j]*l.G[j];gg=gg+l.G[j]*l.G[j];}
    const S pp=maximum(l.P,S(0)),q=dot/maximum(gg,l.t);
    const S sign=value(l.P)>=T(0)||l.surface==1?S(1):S(-1);
    S removed(0);
    if(value(q)<T(0)) {
        if constexpr(std::is_same_v<T,double>) removed=(S(1)-minimum(maximum(pp/maximum(-q,S(T(1e-300))),S(0)),S(1)))*q;
        else removed=minimum(q+pp,S(0));
    }
    const S inv=S(1)/l.rho;
    #pragma unroll
    for(int j=0;j<D;++j){
        const S acc=-((pp+sign*l.P)*l.G[j]+(l.A[j]-removed*l.G[j]))*inv;
        p[j]=-l.m*acc;v[j]=-l.m*l.V[j];
    }
}
template<class T,int D> __global__ void tangent_loads(Inputs<T> a,Inputs<T> d,T* partial) {
    constexpr int C=D==2?3:6;
    const int64_t b=blockIdx.x/a.tiles,tile=blockIdx.x%a.tiles;
    T total[2*C]={};
    for(int64_t n=tile*a.work_per_tile+threadIdx.x;n<minimum((tile+1)*a.work_per_tile,a.particles);n+=blockDim.x){
        const auto l=local<T,D>(a,b,n),dl=local<T,D>(d,b,n);
        Local<Dual<T>,D> z{};z.surface=l.surface;
        #pragma unroll
        for(int j=0;j<D;++j){z.G[j]={l.G[j],dl.G[j]};z.A[j]={l.A[j],dl.A[j]};z.V[j]={l.V[j],dl.V[j]};z.x[j]={l.x[j],dl.x[j]};z.c[j]={l.c[j],dl.c[j]};}
        z.P={l.P,dl.P};z.rho={l.rho,dl.rho};z.m={l.m,dl.m};z.t={l.t,dl.t};
        Dual<T> fp[D],fv[D],r[D];forces<Dual<T>,T,D>(z,fp,fv);
        #pragma unroll
        for(int j=0;j<D;++j){r[j]=z.x[j]-z.c[j];total[j]+=fp[j].d;total[C+j]+=fv[j].d;}
        if constexpr(D==2){total[2]+=(r[0]*fp[1]-r[1]*fp[0]).d;total[C+2]+=(r[0]*fv[1]-r[1]*fv[0]).d;}
        else {
            #pragma unroll
            for(int j=0;j<3;++j){const int k=(j+1)%3,h=(j+2)%3;total[3+j]+=(r[k]*fp[h]-r[h]*fp[k]).d;total[C+3+j]+=(r[k]*fv[h]-r[h]*fv[k]).d;}
        }
    }
    block_sum<T,2*C>(total);
    if(threadIdx.x==0)for(int j=0;j<2*C;++j)partial[((tile*2+j/C)*a.bodies+b)*C+j%C]=total[j];
}

// Transpose of the local force and moment equations. No floating point atomics:
// particle-owned fields sum across bodies; body/scalar fields use block trees.
template<class T,int D> __device__ Local<T,D> pullback(const Local<T,D>& l,const T* w,int64_t b,int64_t bodies) {
    constexpr int C=D==2?3:6;Local<T,D> g{};
    T fp[D],fv[D],r[D],bp[D],bv[D];forces<T,T,D>(l,fp,fv);
    #pragma unroll
    for(int j=0;j<D;++j){r[j]=l.x[j]-l.c[j];bp[j]=w[b*C+j];bv[j]=w[(bodies+b)*C+j];}
    #pragma unroll
    for(int term=0;term<2;++term){
        const T* wt=w+(term*bodies+b)*C;T* bf=term?bv:bp;const T* f=term?fv:fp;
        if constexpr(D==2){bf[0]-=r[1]*wt[2];bf[1]+=r[0]*wt[2];g.x[0]+=wt[2]*f[1];g.x[1]-=wt[2]*f[0];}
        else {
            #pragma unroll
            for(int j=0;j<3;++j){const int k=(j+1)%3,h=(j+2)%3;bf[j]+=wt[3+k]*r[h]-wt[3+h]*r[k];g.x[j]+=f[k]*wt[3+h]-f[h]*wt[3+k];}
        }
    }
    T ag(0),gg(0);
    #pragma unroll
    for(int j=0;j<D;++j){ag+=l.A[j]*l.G[j];gg+=l.G[j]*l.G[j];g.c[j]=-g.x[j];g.V[j]=-l.m*bv[j];g.m-=bv[j]*l.V[j];}
    const T pp=maximum(l.P,T(0)),den=maximum(gg,l.t),q=ag/den;
    const T sign=l.P>=T(0)||l.surface==1?T(1):T(-1);
    T removed(0),rq(0),rp(0);
    if(q<T(0)) {
        if constexpr(std::is_same_v<T,double>){
            const T dq=maximum(-q,T(1e-300)),u=pp/dq,theta=minimum(maximum(u,T(0)),T(1));
            removed=(T(1)-theta)*q;rq=T(1)-theta;
            if(u>=T(0)&&u<=T(1)){rp=-q/dq;if(-q>=T(1e-300))rq-=q*(pp/dq)/dq;}
        } else {removed=minimum(q+pp,T(0));if(q+pp<=T(0)){rq=T(1);rp=T(1);}}
    }
    T bk(0);const T inv=T(1)/l.rho;
    #pragma unroll
    for(int j=0;j<D;++j){
        const T num=(pp+sign*l.P)*l.G[j]+(l.A[j]-removed*l.G[j]);
        const T acc=-num*inv,ba=-l.m*bp[j],bn=-ba*inv;
        g.m-=bp[j]*acc;g.rho-=ba*acc*inv;
        g.A[j]=bn;g.G[j]=(pp+sign*l.P)*bn-removed*bn;bk+=bn*l.G[j];
    }
    const T bq=-bk*rq,bpp=bk-bk*rp,bdot=bq/den,bden=-bq*q/den;
    g.P=sign*bk+(l.P>=T(0)?bpp:T(0));
    #pragma unroll
    for(int j=0;j<D;++j){g.A[j]+=bdot*l.G[j];g.G[j]+=bdot*l.A[j]+(gg>=l.t?T(2)*l.G[j]*bden:T(0));}
    g.t=gg>=l.t?T(0):bden;return g;
}
template<class T> struct Gradients {T *G,*A,*P,*rho,*V,*x,*m,*c,*t;};
template<class T,int D> __global__ void reverse_rows(Inputs<T> a,const T* w,Gradients<T> out,T* reductions) {
    for(int64_t n=int64_t(blockIdx.x)*blockDim.x+threadIdx.x;n<a.particles;n+=int64_t(blockDim.x)*gridDim.x){
        T p(0),rho(0),m(0),x[D]={};
        for(int64_t b=0;b<a.bodies;++b){
            const auto g=pullback<T,D>(local<T,D>(a,b,n),w,b,a.bodies);
            #pragma unroll
            for(int j=0;j<D;++j){const auto k=(b*a.particles+n)*D+j;if(out.G)out.G[k]=g.G[j];if(out.A)out.A[k]=g.A[j];if(out.V)out.V[k]=g.V[j];x[j]+=g.x[j];}
            if(reductions){
                const int64_t start=(b*a.particles+n)*(D+1);
                for(int j=0;j<D;++j)reductions[start+j]=g.c[j];
                reductions[start+D]=g.t;
            }
            p+=g.P;rho+=g.rho;m+=g.m;
        }
        if(out.P)out.P[n]=p;if(out.rho)out.rho[n]=rho;if(out.m)out.m[n]=m;
        if(out.x)for(int j=0;j<D;++j)out.x[n*D+j]=x[j];
    }
}
template<class T,int D> __global__ void reverse_reductions(Inputs<T> a,const T* rows,Gradients<T> out) {
    // Read contributions already evaluated by reverse_rows. Each body owns its
    // center; the last block owns the threshold shared across all bodies.
    const int64_t b=blockIdx.x;T total[D+1]={};
    if(b<a.bodies&&out.c){
        for(int64_t n=threadIdx.x;n<a.particles;n+=blockDim.x)
            for(int j=0;j<D;++j)total[j]+=rows[(b*a.particles+n)*(D+1)+j];
    } else if(b==a.bodies&&out.t){
        for(int64_t n=threadIdx.x;n<a.particles;n+=blockDim.x)
            for(int64_t body=0;body<a.bodies;++body)total[D]+=rows[(body*a.particles+n)*(D+1)+D];
    }
    block_sum<T,D+1>(total);
    if(threadIdx.x==0){if(b<a.bodies&&out.c)for(int j=0;j<D;++j)out.c[b*D+j]=total[j];if(b==a.bodies&&out.t)out.t[0]=total[D];}
}

template<class T> Inputs<T> input_views(const Tensors& v) {
    Inputs<T> a{};
    auto pointer=[&](int k){return v[k].defined()?v[k].const_data_ptr<T>():nullptr;};
    auto stride=[&](int k,int axis){return v[k].defined()?v[k].stride(axis):0;};
    a.G={pointer(0),stride(0,0),stride(0,1)};a.A={pointer(1),stride(1,0),stride(1,1)};a.V={pointer(5),stride(5,0),stride(5,1)};
    a.P=pointer(2);a.p_stride=stride(2,0);a.rho=pointer(4);a.rho_stride=stride(4,0);
    a.x=pointer(6);a.x_stride=stride(6,0);a.mass=pointer(7);a.m_stride=stride(7,0);
    a.centers=pointer(8);a.c_stride=stride(8,0);a.threshold=pointer(9);
    if(v[3].defined()){a.surface=v[3].const_data_ptr<int32_t>();a.s_stride=v[3].stride(0);}return a;
}
template<class T,int D> OptionalTensors products_run(const Tensors& v,const std::optional<Tensor>& bar,const OptionalTensors& directions,int64_t mask,int mode,int threads,int work,bool tiled){
    constexpr int C=D==2?3:6;const auto& P=v[2];auto a=input_views<T>(v);a.particles=P.size(0);a.bodies=v[8].size(0);
    if(mode==1){
        OptionalTensors result(10);Gradients<T> g{};T** ptrs[]={&g.G,&g.A,&g.P,nullptr,&g.rho,&g.V,&g.x,&g.m,&g.c,&g.t};
        for(int k=0;k<10;++k)if(mask&(int64_t(1)<<k)){result[k]=stable::new_empty(v[k],v[k].sizes());*ptrs[k]=result[k]->mutable_data_ptr<T>();}
        const Tensor reductions=(g.c||g.t)?stable::new_empty(P,std::vector<int64_t>{a.bodies,a.particles,D+1}):Tensor{};
        T* rows=reductions.defined()?reductions.mutable_data_ptr<T>():nullptr;
        if(a.particles&&mask)reverse_rows<T,D><<<unsigned(std::min<int64_t>(65535,(a.particles+threads-1)/threads)),threads,0,current_stream(P)>>>(a,bar->const_data_ptr<T>(),g,rows);
        if(g.c||g.t)reverse_reductions<T,D><<<unsigned(a.bodies+1),threads,0,current_stream(P)>>>(a,rows,g);
        return result;
    }
    if(mode==0)return {cuda_loads(v,D,threads,work,tiled)};
    auto out=stable::new_empty(P,std::vector<int64_t>{2,a.bodies,C});if(!a.bodies)return {out};
    a.tiles=tiled?std::max<int64_t>(1,a.particles/work+(a.particles%work!=0)):1;a.work_per_tile=tiled?work:std::max<int64_t>(a.particles,1);
    STD_TORCH_CHECK(a.bodies*a.tiles<=std::numeric_limits<int32_t>::max(),"load grid too large");
    Tensors ds;for(const auto& t:directions)ds.push_back(t?*t:Tensor{});auto d=input_views<T>(ds);
    const auto partial=a.tiles==1?out:stable::new_empty(P,std::vector<int64_t>{a.tiles,2,a.bodies,C});
    tangent_loads<T,D><<<unsigned(a.bodies*a.tiles),threads,0,current_stream(P)>>>(a,d,partial.mutable_data_ptr<T>());
    if(a.tiles>1)sum_tiles<T,C><<<unsigned(2*a.bodies),threads,0,current_stream(P)>>>(partial.const_data_ptr<T>(),out.mutable_data_ptr<T>(),a.tiles,a.bodies);
    return {out};
}
OptionalTensors cuda_products(const Tensors& v,const std::optional<Tensor>& bar,const OptionalTensors& directions,int64_t mask,int mode,int D,int threads,int work,bool tiled){
    const DeviceGuard guard(v[2].get_device_index());OptionalTensors result;
    if(v[2].scalar_type()==ScalarType::Float)result=D==2?products_run<float,2>(v,bar,directions,mask,mode,threads,work,tiled):products_run<float,3>(v,bar,directions,mask,mode,threads,work,tiled);
    else result=D==2?products_run<double,2>(v,bar,directions,mask,mode,threads,work,tiled):products_run<double,3>(v,bar,directions,mask,mode,threads,work,tiled);
    const auto error=cudaGetLastError();if(error!=cudaSuccess)throw std::runtime_error(cudaGetErrorString(error));return result;
}

}
