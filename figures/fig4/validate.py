import time, numpy as np
from fig4lib import *
from models.classification import ClassificationModel
from training.adjoint import batch_cost_and_gradient
from core.hamiltonian import random_H_vec
for name,(k,m,q),data in [('overlap',(2,4,2),overlap_dataset())]:
    Xtr,ytr,Xva,yva=data; T=onehot(ytr,q); net=Net(k,m,q)
    H=random_H_vec(k,m,q,scale=0.5,seed=1)
    lib=ClassificationModel(net.topo,net.gamma_in,net.gamma_out,0.0)
    cL,gL=batch_cost_and_gradient(lib,H,list(Xtr),list(T))
    cN,gN=net.cost_new(H,Xtr,T,grad=True); cO=net.cost_old(H,Xtr,T)
    # finite difference on a few free coords
    idx=np.flatnonzero(np.abs(gN)>1e-6)[:5]; fd=[]
    for i in idx:
        e=np.zeros_like(H); e[i]=1e-6; fd.append((net.cost_new(H+e,Xtr,T)-net.cost_new(H-e,Xtr,T))/2e-6)
    print(name,'N_TS',len(Xtr),'Nval',len(Xva),'dim',net.dim,'l',net.l)
    print('  cost lib/new/old',cL,cN,cO,' |new-old|',abs(cN-cO),' |new-lib|',abs(cN-cL))
    print('  |new-trace_row|',abs(cN-net.cost_trace_row(H,Xtr,T)))
    print('  grad |new-lib|/|lib|',np.linalg.norm(gN-gL)/np.linalg.norm(gL),' FD rel err',np.max(np.abs(np.array(fd)-gN[idx]))/np.max(abs(gN[idx])))
    po=net.pops_old(H,Xva[:50]); pn=net.pops_new(H,Xva[:50]); pn=pn/pn.sum(1,keepdims=True); po=po/po.sum(1,keepdims=True)
    print('  val pops max diff',np.abs(po-pn).max())
    for f,lab in [(lambda:net.cost_old(H,Xtr,T),'old cost'),(lambda:net.cost_new(H,Xtr,T),'new cost'),(lambda:net.cost_new(H,Xtr,T,True),'new cost+grad'),(lambda:batch_cost_and_gradient(lib,H,list(Xtr),list(T)),'library cost+grad')]:
        n=3 if 'old' in lab else 30; t=time.perf_counter()
        for _ in range(n): f()
        print(f'  {lab:18s} {(time.perf_counter()-t)/n*1e3:9.2f} ms')
