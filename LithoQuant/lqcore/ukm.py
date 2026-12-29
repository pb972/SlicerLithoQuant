"""Experimental local rigid registration. Arrays KJI, physical coordinates RAS mm."""
import numpy as np
from scipy import ndimage as nd
from scipy.optimize import minimize
from scipy.spatial.transform import Rotation

def sample(vol,center,half,R=np.eye(3)):
    data,aff=vol
    inv=np.linalg.inv(aff)
    m=inv[:3,:3]@R
    start=inv[:3,:3]@center+inv[:3,3]-m@half
    return nd.affine_transform(data,m[::-1,::-1],start[::-1],output_shape=tuple(2*half[::-1]+1),
        order=1,output=np.float32,cval=-2048)

def reconstruct(fixed,moving,center,threshold=240,offset=None):
    if offset is None:offset=np.zeros(3)
    half=np.array([58,52,80])
    margin=36
    a=sample(fixed,center,half)
    b=sample(moving,center+offset,half+margin)
    def tissue(x):
        return nd.gaussian_filter(np.clip((x+65)/85,0,1),1.35)
    ref=tissue(a)
    mob=tissue(b)
    params=np.zeros(6)
    def rot(p):return Rotation.from_rotvec(p[3:]/50).as_matrix()
    for step in (5,3):
        q=np.mgrid[-42:43:step,-39:40:step,-63:64:step].reshape(3,-1)
        q=q[:,((q/np.array([[44],[42],[72]]))**2).sum(0)<1]
        idx=tuple((q+half[:,None])[::-1])
        target=ref[idx]
        def score(p):
            u=rot(p)@q+(half+margin+p[:3])[:,None]
            diff=nd.map_coordinates(mob,u[::-1],order=1)-target
            return float(np.mean(diff**2))
        if step==5:
            params=min((np.array([0.,0.,z,0.,0.,0.]) for z in range(-24,25,6)),key=score)
        opt=minimize(score,params,method='Powell',bounds=[(-24,24),(-24,24),(-32,32)]+[(-8,8)]*3,
                     options=dict(maxiter=7,xtol=.12,ftol=.001))
        params=opt.x
    before=score(np.zeros(6))
    if not np.all(np.isfinite(params)) or opt.fun>before+.001 or opt.fun>.16 or np.any(abs(params[:3])>[23,23,31]):
        raise ValueError('Registration uncertain / niepewne dopasowanie')
    aligned=sample(moving,center+offset+params[:3],half,rot(params))
    z,y,x=np.ogrid[-80:81,-52:53,-58:59]
    roi=(z/79)**2+(y/49)**2+(x/57)**2<1
    if np.mean((aligned[roi]>-1500)&(a[roi]>-1500))<.87:
        raise ValueError('Insufficient coverage / brak pokrycia')
    # Remove native dense structures including stone candidates.
    cand=roi&(aligned>=threshold)&(aligned-a>110)&(a<200)&(a>-110)
    lab,n=nd.label(cand,np.ones((3,3,3)))
    counts=np.bincount(lab.ravel(),minlength=n+1)
    core=(z/63)**2+(y/30)**2+(x/40)**2<1
    inside=np.bincount(lab[core],minlength=n+1)
    keep=(counts>=45)&(inside>=25)
    keep[0]=False
    mask=keep[lab]
    if not 350<=mask.sum()<=145000:
        raise ValueError('Check contrast / sprawdź zakontrastowanie')
    return mask,center-half,params,a,aligned,before,opt.fun

def coarse(fixed,moving,center):
    """Estimate table/field offset using central skeletal structures."""
    from scipy.signal import fftconvolve
    half=np.array([16,30,75])
    def bone(vol):
        data,aff=vol
        scale=np.diag([.25,.25,.25,1.])
        v=sample((data,scale@aff),center/4,half)
        return nd.gaussian_filter(np.clip((v-220)/340,0,1),.85)
    f=bone(fixed)
    b=bone(moving)
    corr=fftconvolve(b,f[::-1,::-1,::-1])
    origin=2*half[::-1]
    limits=np.array([48,12,10])
    box=tuple(slice(k-r,k+r+1) for k,r in zip(origin,limits))
    sub=corr[box]
    index=np.array(np.unravel_index(sub.argmax(),sub.shape))
    shift=index-limits
    value=sub.max()/max(1.,np.sqrt((b*b).sum()*(f*f).sum()))
    if value<.65 or np.any(abs(shift)>=limits):
        raise ValueError('Check series alignment / sprawdź zgodność serii')
    return shift[::-1]*4. if max(abs(shift))>2 else np.zeros(3)

def renal_support(labelmap, origin, shape):
    """Sample a single kidney on the same 1 mm RAS grid as the UKM preview."""
    data, affine = labelmap
    inv = np.linalg.inv(affine)
    start = inv[:3,:3] @ origin + inv[:3,3]
    kidney = nd.affine_transform(data, inv[:3,:3][::-1,::-1], start[::-1],
                                 output_shape=shape, order=0, cval=0) > 0
    if kidney.sum() < 350:
        raise ValueError('Check kidney mask / sprawdź maskę nerki')
    return kidney


def filter_ukm(mask, native, kidney):
    """Experimental component filter, only for the isotropic 1 mm preview grid."""
    if mask.shape != native.shape or kidney.shape != mask.shape or not kidney.any():
        raise ValueError('Invalid kidney grid / sprawdź geometrię maski nerki')
    neighbors = np.ones((3,3,3), bool)
    labels, n = nd.label(mask, neighbors)
    # Anchor whole components rather than trimming the pelvis and proximal ureter.
    close = nd.distance_transform_edt(~kidney) <= 10
    def counts(region):
        return np.bincount(labels[region], minlength=n+1)
    sizes = np.bincount(labels.ravel(), minlength=n+1)
    keep = counts(close) >= 25
    # Residual phase mismatch at dense skeletal edges can mimic contrast.
    # Require a large native structure extending out of the local preview.
    dense, nc = nd.label(native >= 300, neighbors)
    large = np.bincount(dense.ravel(), minlength=nc+1) >= 5000
    edge = np.zeros(nc+1, bool)
    for axis in range(3):
        edge[np.take(dense, [0,-1], axis=axis)] = True
    large[0] = False
    near = nd.maximum_filter((large & edge)[dense], size=9)
    keep &= ~((counts(near) >= .75*sizes) & (counts(kidney) < .1*sizes))
    keep[0] = False
    result = keep[labels]
    if result.sum() < 350:
        raise ValueError('Check UKM and kidney mask / sprawdź UKM i maskę nerki')
    return result
