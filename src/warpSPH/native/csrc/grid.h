#pragma once
#include "execution/rowNeighborhood.h"
#include "execution/dispatch.h"
#include "torch/validation.h"
#include "math/finite.h"
#include "math/gridKeys.h"

namespace sph_native::frontend::grid {
// CompactHashMap is a borrowed Warp grid, whose bucket entries and cell entries
// store (begin,count), not native compact::View's (begin,end). Eager hash sorting
// is not stable: scan a collision bucket rather than assuming sorted cell keys.
// Physics, masks and reductions remain in the module-owned Row operation.
enum Field { ORDER, HASH, CELLS, LOWER, SHAPE, OFFSETS, FIELDS };
inline Tensors prepare(const Tensors& inputs,int support,int direction,const Tensors& grid,double width,int radius) {
    if(grid.empty())return prepare_pair_geometry(inputs,support,direction);
    STD_TORCH_CHECK(inputs.size()==OUTPUT&&grid.size()==FIELDS,"invalid borrowed grid layout");
    auto t=inputs;t.resize(SLOTS);geometry(t,support);
    const auto& x=t[QX];const auto D=x.size(1);
    STD_TORCH_CHECK(direction>=0&&direction<=14,"invalid operation direction");
    vector(t[QKIND],x,ScalarType::Int,x.size(0),"query kinds");
    vector(t[RKIND],x,ScalarType::Int,t[RX].size(0),"reference kinds");
    STD_TORCH_CHECK(width>0&&std::isfinite(width)&&radius>=1,"invalid borrowed grid extent");
    const auto index_type=grid[ORDER].scalar_type();
    STD_TORCH_CHECK(index_type==ScalarType::Int||index_type==ScalarType::Long,"grid order must be int32 or int64");
    vector(grid[ORDER],x,index_type,t[RX].size(0),"grid order");
    tensor(grid[HASH],x,ScalarType::Int,"grid hash table");
    STD_TORCH_CHECK(grid[HASH].dim()==2&&grid[HASH].size(1)==2&&grid[HASH].size(0)>0,"invalid grid hash shape");
    tensor(grid[CELLS],x,ScalarType::Long,"grid cell table");
    STD_TORCH_CHECK(grid[CELLS].dim()==2&&grid[CELLS].size(1)==3,"invalid grid cell shape");
    vector(grid[LOWER],x,x.scalar_type(),D,"grid minimum");
    vector(grid[SHAPE],x,ScalarType::Int,D,"grid shape");
    tensor(grid[OFFSETS],x,ScalarType::Int,"grid offsets");
    STD_TORCH_CHECK(grid[OFFSETS].dim()==2&&grid[OFFSETS].size(1)==3,"invalid grid offset shape");
    return t;
}

template<class T,int D>struct Sources {
    RowArgs<T,D> a;
    IndexView order;
    const int32_t *hash,*shape,*offsets;
    const int64_t* cells;
    const T* lower;
    T width;
    int64_t buckets,stencil,span;

    SPH_HD bool cell(const int64_t (&center)[D],int64_t o,int64_t (&result)[D])const {
        for(int d=0;d<D;++d){
            const int64_t size=shape[d];
            result[d]=center[d]+int64_t(offsets[o*3+d]);
            if(a.periodic[d]){result[d]%=size;if(result[d]<0)result[d]+=size;}
            else if(result[d]<0||result[d]>=size)return false;
        }
        return true;
    }
    template<class Visit>SPH_HD void each_group(int64_t i,int lane,int lanes,Visit visit)const {
        int64_t center[D];bool duplicates=false;
        compact::GridShape description{};description.buckets=buckets;
        for(int d=0;d<D;++d){
            if(shape[d]<=0)return;
            // Match the grid builder/checkOffset scalar arithmetic. Native
            // compact::coordinates has a separate padding/wrapping contract
            // and cannot be substituted at borrowed-grid cell faces.
            const T raw=::floor((a.qx[i*D+d]-lower[d])/width);
            if(!compact::finite(raw))return;
            const int64_t size=shape[d];
            if(a.periodic[d]){
                // Reduce the integral-valued coordinate before conversion;
                // a distant periodic image need not fit Warp's int32 extent.
                center[d]=int64_t(::fmod(double(raw),double(size)));
                if(center[d]<0)center[d]+=size;
                duplicates|=size<span;
            }else center[d]=raw<=T(0)?0:raw>=T(size-1)?size-1:int64_t(raw);
            description.cells[d]=size;
        }
        for(int64_t o=0;o<stencil;++o){
            int64_t at[D];if(!cell(center,o,at))continue;
            bool duplicate=false;
            if(duplicates)for(int64_t p=0;p<o;++p){
                int64_t prev[D];if(!cell(center,p,prev))continue;
                bool same=true;for(int d=0;d<D;++d)same&=prev[d]==at[d];
                if(same){duplicate=true;break;}
            }
            if(duplicate)continue;
            const int64_t key=compact::linear_key(at,description),bucket=compact::hash_key(at,description);
            const int64_t begin=hash[bucket*2],count=hash[bucket*2+1];
            for(int64_t c=0;c<count;++c){
                const int64_t entry=(begin+c)*3;
                if(cells[entry]!=key)continue;
                const int64_t start=cells[entry+1],end=start+cells[entry+2];
                for(int64_t sorted=start+lane;sorted<end;sorted+=lanes)
                    visit(neighborhood::Neighbor{order[sorted],-1},o);
                break;
            }
        }
    }
    template<class Visit>SPH_HD void each(int64_t i,int lane,int lanes,Visit visit)const {
        each_group(i,lane,lanes,[&](neighborhood::Neighbor edge,int64_t){visit(edge);});
    }
};
template<class T,int D>Sources<T,D> sources(const RowArgs<T,D>& a,const Tensors& g,double width,int radius){
    return {a,index_view(g[ORDER]),ptr<int32_t>(g[HASH]),ptr<int32_t>(g[SHAPE]),ptr<int32_t>(g[OFFSETS]),
            ptr<int64_t>(g[CELLS]),ptr<T>(g[LOWER]),T(width),g[HASH].size(0),g[OFFSETS].size(0),int64_t(radius)*2+1};
}
struct Serial {
    template<class Op,class Load,class T,int D,class Launch>
    void operator()(int64_t n,Op op,Load loader,const RowArgs<T,D>& a,const Launch& launch,
                    const Tensors& g,double width,int radius)const{
        if(g.empty())neighborhood::launch_serial_csr(n,op,loader,a,launch);
        else launch(n,neighborhood::Row<Op,Sources<T,D>,Load>{op,sources(a,g,width,radius),loader});
    }
};
} // namespace sph_native::frontend::grid
