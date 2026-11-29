import numpy as np, pandas as pd
def ci_boot(race_ids, years, contrasts, B=10000, seed=20261126, level=95):
    """Bootstrap nguyen giai trong tung nam, ghep cap. contrasts: dict name -> per-row diff. Tra ve DataFrame point/CI cua trung binh theo luot."""
    rng=np.random.default_rng(seed); names=list(contrasts); D=np.column_stack([np.asarray(contrasts[n],float) for n in names])
    rc,ridx=np.unique(race_ids,return_inverse=True); R=len(rc); k=D.shape[1]
    S=np.zeros((R,k))
    for j in range(k): S[:,j]=np.bincount(ridx,weights=D[:,j],minlength=R)
    N=np.bincount(ridx,minlength=R).astype(float)
    ry=pd.Series(np.asarray(years)).groupby(ridx).first().values
    groups=[np.where(ry==y)[0] for y in np.unique(ry)]
    out=np.empty((B,k))
    for st in range(0,B,500):
        b=min(500,B-st); sS=np.zeros((b,k)); sN=np.zeros(b)
        for g in groups:
            sel=g[rng.integers(0,len(g),(b,len(g)))]; sS+=S[sel].sum(1); sN+=N[sel].sum(1)
        out[st:st+b]=sS/sN[:,None]
    a=(100-level)/2
    return pd.DataFrame({'name':names,'point':D.mean(0),'lo':np.percentile(out,a,axis=0),'hi':np.percentile(out,100-a,axis=0)}).set_index('name')
