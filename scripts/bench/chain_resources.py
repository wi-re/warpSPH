"""CUDA function attributes; no counter-derived traffic claims."""
from functools import lru_cache
import ctypes as ct
import hashlib
from pathlib import Path
import warp as wp
@lru_cache(None)
def resources(kernel,device,block):
    device=wp.get_device(device)
    if not device.is_cuda:return None
    with wp.ScopedDevice(device):return cuda_resources(kernel,device,block)

def cuda_resources(kernel,device,block):
    driver=ct.CDLL('libcuda.so.1')
    get=driver.cuFuncGetAttribute;get.argtypes=[ct.POINTER(ct.c_int),ct.c_int,ct.c_void_p];get.restype=ct.c_int
    hooks=kernel.module.execs[(device.context,block)].get_kernel_hooks(kernel)
    out={}
    for attr,key in [(1,'static_shared_bytes'),(3,'local_bytes_per_thread'),(4,'registers_per_thread')]:
        value=ct.c_int();status=get(ct.byref(value),attr,hooks.forward)
        if status:raise RuntimeError(('cuFuncGetAttribute',status))
        out[key]=value.value
    occupancy=driver.cuOccupancyMaxActiveBlocksPerMultiprocessor
    occupancy.argtypes=[ct.POINTER(ct.c_int),ct.c_void_p,ct.c_int,ct.c_size_t];occupancy.restype=ct.c_int
    active=ct.c_int();status=occupancy(ct.byref(active),hooks.forward,block,hooks.forward_smem_bytes)
    if status:raise RuntimeError(('cuOccupancyMaxActiveBlocksPerMultiprocessor',status))
    attribute=driver.cuDeviceGetAttribute;attribute.argtypes=[ct.POINTER(ct.c_int),ct.c_int,ct.c_int];attribute.restype=ct.c_int
    threads=ct.c_int();status=attribute(ct.byref(threads),39,device.ordinal)
    if status:raise RuntimeError(('cuDeviceGetAttribute',status))
    out.update(block_dim=block,theoretical_occupancy_percent=100.*active.value*block/threads.value,
               measured_occupancy=None,measured_spill_traffic=None)
    path=Path(wp.config.kernel_cache_dir)/kernel.module.get_module_identifier(block_dim=block)/kernel.module._get_compile_output_name(device,block_dim=block)
    out.update(compiled_file=str(path),compiled_sha256=hashlib.sha256(path.read_bytes()).hexdigest())
    if path.suffix=='.ptx':
        import re
        lines=[line.split('//')[0].strip() for line in path.read_text().splitlines() if ';' in line and not line.lstrip().startswith('.')]
        out.update(f32_instruction_lines=sum(bool(re.search(r'\.f32(?:\s|\.)',s)) for s in lines),
                   f64_instruction_lines=sum(bool(re.search(r'\.f64(?:\s|\.)',s)) for s in lines),
                   physical_precision_conversion_lines=[s for s in lines if re.search(r'cvt[^;]*(?:f32\.f64|f64\.f32)',s)])
    return out
