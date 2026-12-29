"""3D Feret diameter on the 0.5 isosurface of a binary point mask."""
import numpy as np
from scipy.spatial import ConvexHull, distance

def extremes(x):
    if len(x)<5:return x
    # Project coplanar and collinear sets before computing the hull.
    y=x-x[0]
    _,s,b=np.linalg.svd(y,full_matrices=False)
    rank=int(np.count_nonzero(s>s[0]*1e-10))
    if not rank:return x[:1]
    if rank==1:
        t=y@b[0]
        return x[[t.argmin(),t.argmax()]]
    return x[ConvexHull(y@b[:rank].T).vertices]

def measure(points,v):
    if not len(points):return None
    # Internal face centres lie between two occupied centres, so adding
    # them cannot enlarge the convex hull of the exposed face centres.
    p=extremes(np.asarray(points,dtype=float)[:,::-1])
    offsets=np.vstack((np.eye(3),-np.eye(3)))*0.5
    x=extremes((p[:,None,:]+offsets).reshape(-1,3)@v)
    return float(np.sqrt(max(distance.cdist(x[i:i+128],x,'sqeuclidean').max()
                             for i in range(0,len(x),128))))

def dmax(f):
    if f.get('cut'):return None
    p=f['points']
    if f.get('_diam_points') is not p:
        f['_diam_mm']=measure(p,f['v'])
        f['_diam_points']=p
    return f['_diam_mm']

def largest(items,side=None):
    from .review import included
    return max((n for f in items if (side is None or f['side']==side) and included(f)
                for n in [dmax(f)] if n is not None),default=None)
