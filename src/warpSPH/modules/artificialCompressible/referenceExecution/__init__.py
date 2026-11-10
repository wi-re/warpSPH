"""Private matched-port execution for qualification; generic defaults are unchanged."""
from dataclasses import dataclass
from pathlib import Path
from .qualified_reference import CoverageControl, QualifiedReference
from .point_implicit import POINT_IMPLICIT_POLICIES

@dataclass(frozen=True)
class ExecutionOptions:
    """Serializable policy only. No graph, scratch tensor or output is checkpointed.

    Accepted history/auxiliary fields live on the ordinary problem/scheme. Each
    call rebuilds its workspace/graphs, making a completed-step restart explicit.
    This private injection is experimental; full-trajectory qualification remains
    required. Absolute-position source behavior remains the default; compensated
    positions and periodic/cross-case controls are explicit experiments.
    """
    output: Path
    coverage: CoverageControl = CoverageControl()
    compact: bool = False
    pressure_trim: str = "source"
    cone_angles: str = "source"
    projection_clamp: str = "source"
    point_implicit: str = "source"
    remap_count: str = "source"
    shift_count: str = "source"
    cohesion_angles: str = "source"
    shift_history: str = "source"
    cell_membership: str = "source"
    shift_cache: str = "source"
    capture_coverage_failure: bool = False
    allow_periodic: bool = False
    position_bdf: str = "source"
    position_update: str = "source"
    position_form: str = "absolute"
    remap_velocity: bool = True
    remap_pressure: bool = True
    shift_cohesion: bool = True
    shift_regularization: bool = True
    convergence_sample: str = "last-stage"
    pair_distance: str = "source"
    pressure_balance: str = "source"
    geometry_rounding: str = "source"
    shift_limiter: str = "source"
    field_rounding: str = "source"
    native_precision_stage: str = "source"
    native_normal_sum: str = "source"
    acoustic_damping: bool = True

    def __post_init__(self):
        if type(self.acoustic_damping) is not bool:
            raise ValueError("Acoustic damping must be an explicit boolean")
        if self.native_normal_sum not in ("source","compensated"):
            raise ValueError("Unknown native normal sum")
        if self.native_normal_sum!="source" and self.native_precision_stage!="source":
            raise ValueError("Normal compensation and precision interventions must be tested separately")
        if self.native_precision_stage not in ("source","closures","surface","residual","shift","moments","reconstruction","cone"):
            raise ValueError("Unknown native precision stage")
        if self.convergence_sample not in ("last-stage", "combined-position"):
            raise ValueError("Unknown convergence sample")
        if self.pair_distance not in ('source','stable-periodic'):raise ValueError('Unknown pair-distance arithmetic')
        if self.shift_limiter not in ('source','adjusted-beta'):
            raise ValueError('Unknown shift-limiter policy')
        if self.field_rounding not in ('source','pressure32','velocity32','fields32'):
            raise ValueError('Unknown field-rounding diagnostic')
        if self.pressure_balance not in ('source','sum64','pair64','gradient64') or self.geometry_rounding not in ('source','float32'):
            raise ValueError('Unknown precision diagnostic policy')
        if any(type(v) is not bool for v in (self.remap_velocity,self.remap_pressure,self.shift_cohesion,self.shift_regularization)):
            raise ValueError('Remap field controls must be explicit booleans')
        if self.position_bdf not in ('source','differences') or self.position_update not in ('source','combined') or self.position_form not in ('absolute','incremental'):
            raise ValueError('Unknown position arithmetic selection')
        if self.position_form=='incremental' and self.position_bdf!='source':
            raise ValueError('Incremental positions already use the displacement BDF form')
        if self.allow_periodic and self.cell_membership != "live":
            raise ValueError("Periodic experimental execution requires live physical neighbors")
        if self.allow_periodic and self.compact:
            raise ValueError("Periodic experimental execution does not use nonperiodic CSR compaction")
        if self.shift_cache not in ("source", "decay"):
            raise ValueError("Unknown shift-cache policy")
        if self.cell_membership not in ("source", "live"):
            raise ValueError("Unknown cell-membership selection")
        if self.shift_history not in ("source", "relabel"):
            raise ValueError("Unknown shift-history selection")
        if self.cohesion_angles not in ("source", "validated"):
            raise ValueError("Unknown cohesion-angle selection")
        if self.remap_count not in ("source", "single") or self.shift_count not in ("source", "single"):
            raise ValueError("Unknown shift/remap counting selection")
        if self.point_implicit not in POINT_IMPLICIT_POLICIES:
            raise ValueError("Unknown point-implicit treatment")
        if self.projection_clamp not in ("source", "distance"):
            raise ValueError("Unknown projection-clamp selection")
        if self.cone_angles not in ("source", "normalized"):
            raise ValueError("Unknown cone-angle selection")
        if self.pressure_trim not in ("source", "stable-id"):
            raise ValueError("Unknown pressure-trim selection")

    def solve(self, problem, x0, v0, p0, verbose=False):
        return QualifiedReference(self.output,self.coverage,capture_coverage_failure=self.capture_coverage_failure,compact=self.compact,pressure_trim=self.pressure_trim,cone_angles=self.cone_angles,point_implicit=self.point_implicit,shift_history=self.shift_history,cell_membership=self.cell_membership,position_bdf=self.position_bdf,position_update=self.position_update,position_form=self.position_form,pressure_balance=self.pressure_balance,geometry_rounding=self.geometry_rounding,field_rounding=self.field_rounding,pair_distance=self.pair_distance,convergence_sample=self.convergence_sample,native_precision_stage=self.native_precision_stage,native_normal_sum=self.native_normal_sum,acoustic_damping=self.acoustic_damping).solve(
            problem,x0,v0,p0,verbose)
