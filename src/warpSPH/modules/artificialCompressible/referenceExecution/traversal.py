"""Stable per-stage CSR selection into fixed row-owned storage.

Only the exact common rejection predicates of the reference operators are
applied. Retained neighbors keep their candidate order and multiplicity.
Physical support and the certified candidate superset are unchanged. No
reduction, sort, allocation, host count read or topology rebuild occurs here.
"""
from dataclasses import replace
import torch
import warp as wp
from warp.types import vector
from warpSPHCore.type_config import scalar_t, index_t, offset_t
from warpSPH.modules.artificialCompressible.dyngpusphShifting import source_cell_pair
vec2=vector(length=2,dtype=scalar_t)


@wp.kernel
def _select(positions:wp.array(dtype=vec2),supports:wp.array(dtype=scalar_t),
            kinds:wp.array(dtype=wp.int32),cells:wp.array(dtype=vec2),sourceCells:wp.bool,
            offsets:wp.array(dtype=offset_t),counts:wp.array(dtype=wp.int32),
            neighbors:wp.array(dtype=index_t),out_counts:wp.array(dtype=wp.int32),
            out_neighbors:wp.array(dtype=index_t)):
    i,lane=wp.tid()
    xi=positions[i]
    R=supports[i]
    begin=offsets[i]
    count=counts[i]
    accepted=wp.int32(0)
    for chunk in range((count+31)//32):
        n=chunk*32+lane
        valid=wp.int32(0)
        j=wp.int32(0)
        if n<count:
            j=wp.int32(neighbors[begin+offset_t(n)])
            if i!=j and kinds[j]!=2:
                if not sourceCells or source_cell_pair(xi,cells[j],R,vec2(scalar_t(-.05),scalar_t(-.05)),1024,512,1):
                    r=xi-positions[j]
                    # Written as the original rejection, retaining NaN policy.
                    if not (wp.dot(r,r)>=R*R):
                        valid=1
        scan=wp.tile_scan_inclusive(wp.tile(valid,preserve_type=True))
        rank=wp.tile_extract(scan,lane)
        total=wp.tile_extract(scan,31)
        if valid==1:
            out_neighbors[begin+offset_t(accepted+rank-1)]=index_t(j)
        accepted+=total
    if lane==0:
        out_counts[i]=accepted

class StageTraversal:
    def __init__(self,candidate,*,narrow_indices=True):
        from ....native import backend
        if narrow_indices and backend()=='native':
            from ..native.nt_runtime import compact_indices
            candidate=compact_indices(candidate)
        self.candidate=candidate
        self.selected=replace(candidate,paddedI=None,
            paddedJ=torch.empty_like(candidate.paddedJ),
            numNeighbors=torch.empty_like(candidate.numNeighbors))

    def select(self,positions,supports,kinds,cells,*,source_cells=True):
        from ....native import backend
        if backend()=='native':
            from ..native.nt_runtime import select_rows
            return select_rows(positions,supports,kinds,cells,self.candidate,self.selected,source_cells)
        args=[wp.from_torch(positions,dtype=vec2),wp.from_torch(supports,dtype=scalar_t),
            wp.from_torch(kinds),wp.from_torch(cells,dtype=vec2),source_cells,
            wp.from_torch(self.candidate.edgeOffsets),wp.from_torch(self.candidate.numNeighbors),
            wp.from_torch(self.candidate.paddedJ),wp.from_torch(self.selected.numNeighbors),
            wp.from_torch(self.selected.paddedJ)]
        with wp.ScopedStream(wp.stream_from_torch(torch.cuda.current_stream(positions.device))):
            wp.launch_tiled(_select,dim=[positions.shape[0]],inputs=args,block_dim=32,device=str(positions.device))
        return self.selected
