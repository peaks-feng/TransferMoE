"""Nontrivial permutation, padding, chunking, gradient and checkpoint tests."""
import io
import torch
from train_v8 import parser
from models_v8 import HerbFormer
from ranking_v7 import per_loss

def main():
    torch.manual_seed(2026); torch.set_num_threads(2)
    sv=torch.randn(12,512); hv=torch.randn(25,512)
    a=parser().parse_args(['--output-dir','unused','--dim','16','--candidate-chunk','7','--ranking','soft','--rank-weight','.05','--field-qkv','--field-gate','--dynamic-prior'])
    x=torch.tensor([[1,3,0,2],[5,0,0,0],[6,8,9,2]])
    t=torch.rand(3,25,37)*.8+.01; y=torch.zeros(3,25); y[:,[1,7,12]]=1
    for unified in (False,True):
        m=HerbFormer(sv,hv,a,unified); torch.nn.init.normal_(m.head[-1].weight,std=.02)
        m.eval()
        with torch.no_grad():
            z=m(x,t); assert z.shape==(3,25) and torch.isfinite(z).all()
            assert torch.allclose(z,m(x[:,[3,1,0,2]],t),atol=2e-6)
            assert torch.allclose(z,m(torch.nn.functional.pad(x,(0,3)),t),atol=2e-6)
            a.candidate_chunk=25; assert torch.allclose(z,m(x,t),atol=2e-6); a.candidate_chunk=7
            stream=io.BytesIO(); torch.save(m.state_dict(),stream); stream.seek(0); m2=HerbFormer(sv,hv,a,unified).eval(); m2.load_state_dict(torch.load(stream,weights_only=True)); assert torch.equal(z,m2(x,t))
        m.train(); z=m(x,t); loss=per_loss(z,y,a,1).mean()
        if unified: loss=loss+.2*torch.nn.functional.binary_cross_entropy_with_logits(m.aux_logits,y*6/(5+y.sum(1,keepdim=True)))
        loss.backward(); assert all(torch.isfinite(p.grad).all() for p in m.parameters() if p.grad is not None)
        assert m.blocks[0].out.weight.grad.abs().sum()>0
        if unified: assert m.ret_s.weight.grad.abs().sum()>0
        print('PASS', 'unified' if unified else 'field', 'permutation, padding, chunking, reload, gradients')
if __name__=='__main__': main()
