"""Core50 on measurement grid and P95 on native CT voxel centres."""
import numpy as np
from scipy import ndimage as ndi

def pack(core,weight,values):
    return core, weight, values, (float(np.percentile(values,95)) if values.size else None)

def aggregate(rows):
    weight=sum(r[6] for r in rows)
    return pack(sum(r[5]*r[6] for r in rows)/weight,weight,np.concatenate([r[7] for r in rows]))

def measure(grid,pts,v,o,source):
    ct,sd,so=source
    low=pts.min(0)-1
    mask=np.zeros(pts.max(0)-low+2,bool)
    where=tuple((pts-low).T)
    mask[where]=True
    dist=ndi.distance_transform_edt(mask)[where]
    vals=grid[tuple(pts.T)].astype(float)
    k=(len(pts)+1)//2
    cut=np.partition(dist,len(dist)-k)[len(dist)-k]
    inside=dist>cut
    core=(vals[inside].sum()+(k-inside.sum())*vals[dist==cut].mean())/k
    M=(v@np.linalg.inv(sd))[::-1,::-1]
    shift=((o-so)@np.linalg.inv(sd))[::-1]+low@M
    pos=(pts-low)@M+shift
    pad=np.abs(M).sum(axis=0)*.5+1
    start=np.maximum(0,np.floor(pos.min(0)-pad).astype(int))
    end=np.minimum(ct.shape,np.ceil(pos.max(0)+pad).astype(int)+1)
    sub=ct[tuple(map(slice,start,end))]
    inv=np.linalg.inv(M.T)
    keep=ndi.affine_transform(mask,inv,inv@(start-shift),output_shape=sub.shape,order=0)
    return pack(float(core),k,sub[keep])
