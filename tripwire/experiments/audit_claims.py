import numpy as np, sys
sys.path.insert(0,'src')
from tripwire.metrics import calibrate_threshold, first_alarm
d=np.load('results/fno/rollouts.npz')
T=['residual_ema','ensemble_spread','resolution_consistency','mahalanobis','spectral_tail','enstrophy_drift','state_norm']
for lab,fit,ev in [('first80',slice(0,80),slice(80,160)),('last80',slice(80,160),slice(0,80)),('all160',slice(0,160),slice(0,160))]:
    print('== calibrated on',lab)
    for t in T:
        n=d[f'calib/scores/{t}']; th=calibrate_threshold(list(n[fit]),.1,2)
        far=np.mean([first_alarm(s,th,2)>=0 for s in n[ev]])
        r1=np.mean([first_alarm(s,th,2)>=0 for s in d[f'test_R1/scores/{t}']])
        out=f'{t:23s} FAR {far:.3f} R1test {r1:.3f}'
        for sp in ['test_R2','test_R3']:
            a=np.array([first_alarm(s,th,2) for s in d[f'{sp}/scores/{t}']])
            for o in ['corr','l2']:
                on=d[f'{sp}/onset_{o}']; w=(a>=0)&(a<on)
                out+=f' | {sp[-2:]}/{o} {w.mean():.3f}'
                if o=='corr' and w.any(): out+=f' alarm@{np.median(a[w]):.0f} (max {a[w].max()})'
        print(out)
