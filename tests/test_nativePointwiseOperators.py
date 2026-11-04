"""Material EOS/native layout dispatch, invalid states and stable Morton keys."""
import os
import pytest,torch,warp as wp
from test_materialEOS import config
from warpSPH.modules.eos.materials import evaluateEOS,materialRuntime
from warpSPH.evaluation.layout import morton_order
from warpSPH.utils.domain import buildDomainDescription
from warpSPHCore import get_torch_precision
DEVICE=os.environ.get('WARPSPH_TEST_DEVICE','cpu');DTYPE=get_torch_precision()

@pytest.mark.parametrize('source',['u','P','A','c'])
def test_eos_warp_parity_invalid_ids_states_and_native_dispatch(monkeypatch,source):
    cfg=config();rho=torch.tensor([1.,2.,.5,0.,-1.,3.,1.],device=DEVICE,dtype=DTYPE)
    ids=torch.tensor([0,1,0,0,0,-1,2],device=DEVICE,dtype=torch.int32)
    value=rho.new_tensor([2.,3.,-1.,1.,1.,1.,1.]);out=[]
    materialRuntime(cfg,rho)
    for b in ('warp','native'):
        monkeypatch.setenv('WARPSPH_FRONTEND_OPERATORS',b);out.append(evaluateEOS(rho,ids,cfg,**{source:value}))
    for a,b in zip(*out):torch.testing.assert_close(a,b,rtol=3e-6 if DTYPE==torch.float32 else 3e-13,atol=3e-6 if DTYPE==torch.float32 else 3e-13,equal_nan=True)
    monkeypatch.setattr(wp,'launch',lambda *a,**kw:(_ for _ in ()).throw(AssertionError('unexpected Warp launch')))
    evaluateEOS(rho,ids,cfg,**{source:value})

@pytest.mark.parametrize('dim',[1,2,3])
@pytest.mark.parametrize('bits',[1,7,21])
def test_morton_independent_bit_interleaving_and_no_warp_launch(monkeypatch,dim,bits):
    monkeypatch.setenv('WARPSPH_FRONTEND_OPERATORS','native')
    domain=buildDomainDescription(l=2,dim=dim,periodic=True,dtype=DTYPE,device=DEVICE)
    positions=torch.tensor([[-.75,.25,-.25],[.5,-.5,.5],[-.75,.25,-.25],[1.25,-1.75,1.75],[-1.,1.,-1.],[.75,.75,.75]],device=DEVICE,dtype=DTYPE)[:,:dim].contiguous()
    def key(row):
        cells=[int((((float(x)+1)/2)%1)*(1<<bits)) for x in row]
        return sum(((c>>b)&1)<<(3*b+d) for d,c in enumerate(cells) for b in range(bits))
    expected=sorted(range(len(positions)),key=lambda i:key(positions[i]))
    monkeypatch.setattr(wp,'launch',lambda *a,**kw:(_ for _ in ()).throw(AssertionError('unexpected Warp launch')))
    assert morton_order(positions,domain,bits=bits).tolist()==expected
