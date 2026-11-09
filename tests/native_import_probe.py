"""Fresh-process configuration/import probe used by test_nativeImports.py."""
import os,sys,importlib.abc,json
if os.environ['WARPSPHCORE_BACKEND']=='native':
 class NoWarp(importlib.abc.MetaPathFinder):
  def find_spec(self,name,path=None,target=None):
   if name.split('.')[0]=='warp':raise AssertionError(name)
 sys.meta_path.insert(0,NoWarp())
from warpSPHBootstrap import bootstrap, activePrecision
runtime = bootstrap(precision=os.environ['warpSPHCore_PRECISION'])
assert activePrecision() == os.environ['warpSPHCore_PRECISION']
import warpSPH
from warpSPH.configurations.moduleConfigurations import diffusionParameters as d
from warpSPH.configurations import crkSPH as c
from warpSPH.configurations import compSPHConfig as p

def fields(cls):return getattr(cls,'cls',cls).__annotations__
def record(obj,cls):return {k:getattr(obj,k) for k in fields(cls)}
def convert(x):
 if hasattr(x,'value'):return x.value
 if hasattr(x,'item'):return x.item()
 raise TypeError(str(type(x)))
from warpSPHCore import CompactHashMap
from warpSPHCore.dataTypes import CompactHashMap as GridDescriptor
from warpSPHCore.dataTypes.hashMap_t import CompactHashMap as SharedDescriptor
assert CompactHashMap is GridDescriptor is SharedDescriptor
from dataclasses import fields as data_fields
values={'grid_descriptor_fields': [f.name for f in data_fields(CompactHashMap)], 'public_names':warpSPH.__all__,'raw_diffusion':record(d.DiffusionParameters(),d.DiffusionParameters),'raw_crk':record(c.CRKViscosity(),c.CRKViscosity)}
for name,fn,cls in [('compressible',d.buildDefaultDiffusionParamsCompressibleSPH,d.DiffusionParameters),('comp',p.buildDefaultDiffusionParamsCompSPH,d.DiffusionParameters),('crk_diffusion',c.buildDefaultDiffusionParamsCRKSPH,d.DiffusionParameters),('crk',c.buildDefaultCRKViscosityParams,c.CRKViscosity)]:values[name]=record(fn(),cls)
from warpSPH.io.continuation import portable
for name, fn in [('diffusion',d.buildDefaultDiffusionParamsCompressibleSPH),
                 ('crk',c.buildDefaultCRKViscosityParams)]:
 r=fn()
 values['portable_'+name]=portable(r)
 vars(r)['undeclared']=1
 try: portable(r)
 except ValueError: pass
 else: raise AssertionError('undeclared checkpoint parameter accepted')
for value in [.123456789,1e-12,123456789.]:
 r=d.DiffusionParameters();r.c_s=value;values[str(value)]=float(r.c_s)
if os.environ['WARPSPHCORE_BACKEND'] == 'native':
 assert not any(name.split('.')[0] == 'warp' for name in sys.modules)
 assert 'warpSPH.sample.wp_deltaShift' not in sys.modules
 import warpSPH.runner
 assert not any(name.split('.')[0] == 'warp' for name in sys.modules)
else:
 # Every lazy public entry must resolve to the same object as the existing API.
 from warpSPH._native_exports import EXPORTS, PUBLIC_NAMES, PACKAGES
 from importlib import import_module
 assert warpSPH.__all__ == PUBLIC_NAMES
 for name, (owner, attribute) in EXPORTS.items():
  assert getattr(warpSPH, name) is getattr(import_module(owner), attribute), name
 for package, entry in PACKAGES.items():
  module = import_module(package)
  assert module.__all__ == entry['names'], package
  for name, (owner, attribute) in entry['exports'].items():
   assert getattr(module, name) is getattr(import_module(owner), attribute), (package, name)
print('SNAPSHOT '+json.dumps(values,default=convert,sort_keys=True))
