import numpy as np
import matplotlib.pyplot as plt


snaps=[]; cur=[]; meta=[]
with open('output.dat') as f:
    for line in f:
        if line.startswith('#'):
            if cur: snaps.append(np.array(cur)); cur=[]
            parts=line.split()
            meta.append((int(parts[2]), float(parts[4])))
        else:
            x,y=line.split(); cur.append((float(x),float(y)))
if cur: snaps.append(np.array(cur))

idx=np.linspace(0,len(snaps)-1,6).astype(int)
fig,ax=plt.subplots(2,3,figsize=(13,8.7))
for a,k in zip(ax.flat,idx):
    d=snaps[k]; step,sf=meta[k]
    a.scatter(d[:,0],d[:,1],s=1,c='k',alpha=0.5)
    a.set_title(f'step {step},  a={sf:.2f}  (z={1/sf-1:.1f})')
    a.set_xlim(0,1); a.set_ylim(0,1); a.set_aspect('equal')
    a.set_xticks([]); a.set_yticks([])
fig.suptitle("PM Solver with Expansion",fontsize=13)
plt.tight_layout()
plt.savefig('pm_cosmo_evolution.png',dpi=600)
print(f'{len(snaps)} snapshots, a from {meta[0][1]:.3f} to {meta[-1][1]:.3f}')


