"""v8.0: the frozen v0.7 candidate set, partitioned per side by intersection with the undilated renal hull."""
import numpy as np
from scipy import ndimage as ndi
from .grid import hull_mask, is_bone, affine_pull, lattice, grid_covering_region, measure, CONNECTIVITY

SIDES=('Prawa','Lewa')

def anatomy_geometry(an, names, d, o):
    kidneys=np.where(an==names['kidney_right'],1,np.where(an==names['kidney_left'],2,0)).astype('u1')
    pos=np.argwhere(kidneys); spacing=np.linalg.norm(d,axis=1)[::-1];pad=np.ceil(7/spacing).astype(int)
    lo=np.maximum(0,pos.min(0)-pad);hi=np.minimum(an.shape,pos.max(0)+pad+1)
    bounds=tuple(slice(x,y) for x,y in zip(lo,hi));org=o+d.T@lo[::-1]
    hulls=[hull_mask(kidneys[bounds]==v)[0] for v in (1,2)]
    return bounds,org,hulls

def partition(old, anchor, d, o, flagged_seeds=None, initial_bounds=None, reasons=None):
    """Neither adjacency to the hull nor the KSC mask is an anchor. One overlapping voxel is sufficient."""
    if old.shape!=anchor.shape or old.ndim!=3: raise ValueError('Niezgodne siatki maski i obwiedni.')
    voxel=abs(float(np.linalg.det(d)))
    if not np.isclose(voxel,0.125,atol=1e-8,rtol=0): raise ValueError('Oczekiwano siatki porównawczej 0,5 mm.')
    if np.any((old<0)|(old>3)): raise ValueError('Nierozpoznane kategorie maski v0.7.')
    cc,n=ndi.label(old>0,CONNECTIVITY);table=np.zeros(n+1,'u1');components=[]
    for number,box in enumerate(ndi.find_objects(cc),1):
        m=cc[box]==number;prev=old[box];count=int(m.sum())
        inside=int(np.count_nonzero(m&anchor[box]));flag=bool(np.any(m&(prev==2)) or
                (flagged_seeds is not None and np.any(m&flagged_seeds[box])))
        truncated=any(b.start==0 or b.stop==limit for b,limit in zip(box,old.shape))
        extended=truncated or (initial_bounds is not None and any(
            b.start<=left or b.stop>=right for b,left,right in zip(box,*initial_bounds)))
        cat=3 if extended or not inside else (2 if flag else 1);table[number]=cat
        center=(np.mean(np.argwhere(m),axis=0)+[s.start for s in box])[::-1]@d+o
        components.append(dict(id=number,voxels=count,anchor_voxels=inside,mm3=round(count*voxel,6),
                               review_reason=int(np.bitwise_or.reduce(reasons[box][m])) if reasons is not None else 0,
                               boundary_review=bool(extended),truncated=bool(truncated),flagged_v07=flag,flagged_extension_v07_mm3=round(int((m&(prev==2)).sum())*voxel,6),
                               counted=(cat!=3),category=int(cat),centroid_RAS_mm=[round(float(x),3) for x in center*[-1,-1,1]]))
    mask=table[cc]
    counts=np.bincount(mask.ravel(),minlength=4)
    vol=lambda n:round(float(n*voxel),6)
    result=dict(v07_candidate_mm3=vol(int(counts[1:].sum())),v8_auto_mm3=vol(int(counts[1]+counts[2])),
                outside_review_not_counted_mm3=vol(int(counts[3])),counted_with_v07_flag_mm3=vol(int(counts[2])),
                n_components=int(n),outside_review_count=sum(c['category']==3 for c in components),components=components)
    if not np.array_equal(mask>0,old>0): raise RuntimeError('Błąd partycji kandydatów.')
    result['boundary_count']=sum(c['boundary_review'] for c in components)
    result['truncated_count']=sum(c['truncated'] for c in components)
    return mask,result

def native_bone_association(ct,bone,d):
    st=CONNECTIVITY; lab,n=ndi.label(ct>=150,st)
    spacing=np.linalg.norm(d,axis=1)[::-1];rad=np.ceil(1/spacing).astype(int)
    idx=np.indices(tuple(2*rad+1))-rad[:,None,None,None];foot=np.sum((idx*spacing[:,None,None,None])**2,axis=0)<=1+1e-10
    bd=ndi.binary_dilation(bone,structure=foot)
    # Chunk bincount to avoid a whole-volume conversion to int64.
    counts=np.zeros(n+1,np.int64);bc=counts.copy()
    for k in range(0,ct.shape[0],12):
        slab=lab[k:k+12]
        counts+=np.bincount(slab.ravel(),minlength=n+1)
        bc+=np.bincount(slab[bd[k:k+12]],minlength=n+1)
    f=np.divide(bc,counts,out=np.zeros(n+1,float),where=counts>0);f[0]=0
    return lab,f

def native_votes(points,td,to,sd,so,global_labels,frac):
    world=to+points[:,::-1]@td
    idx=np.rint(np.linalg.solve(sd.T,(world-so).T)).astype(int)[::-1]
    ok=np.all((idx>=0)&(idx<np.array(global_labels.shape)[:,None]),axis=0)
    ids=np.zeros(len(points),int);ids[ok]=global_labels[tuple(idx[:,ok])]
    vals,votes=np.unique(ids[ids>0],return_counts=True)
    if not len(vals):return 0.,0.
    best=int(np.argmax(votes));return votes[best]/len(points),frac[vals[best]]

def grow(lo,hi,lower,upper,shape,d,o,td,to):
    # Grow only affected faces. Check all corners in native CT coordinates, including oblique CTs.
    import itertools
    low=lo.copy();high=hi.copy()
    for edge,axes,sign in ((low,lower,-1),(high,upper,1)):
        for j in np.flatnonzero(axes):
            start=edge[j]
            for step in range(40,-1,-1):
                edge[j]=start+sign*step
                if not step:break
                if np.prod(high-low)>32000000:continue
                corners=np.array(list(itertools.product(*zip(low,high-1))))[:,::-1]
                src=(corners@td+to-o)@np.linalg.inv(d)
                if np.all(src>=-1e-8) and np.all(src<=np.array(shape[::-1])-1+1e-8):break
    return low,high

def measure8(ct,an,names,d,o,log=lambda msg:None,hu_grids=None):
    if an.shape!=ct.shape:raise ValueError('TK i anatomia wymagają wspólnej siatki.')
    if np.issubdtype(ct.dtype,np.floating) and not np.isfinite(ct).all():raise ValueError('TK zawiera NaN/Inf.')
    td,anchor=lattice('source_edge_iso_05',d,o,ct.shape)
    log('Obwiednie prawej i lewej nerki…')
    bounds,org,hulls=anatomy_geometry(an,names,d,o);spacing=np.linalg.norm(d,axis=1)[::-1]
    dist=[ndi.distance_transform_edt(~h,sampling=spacing) for h in hulls]
    regions=[f<=5 for f in dist];overlap=regions[0]&regions[1]
    ties=overlap&np.isclose(dist[0],dist[1],rtol=0,atol=1e-6)
    for i in range(2):
        regions[i]&=~overlap|(dist[i]<dist[1-i]);regions[i][ties]=False
    roi=np.where(regions[0],1,np.where(regions[1],2,0)).astype('u1')
    del dist,regions
    bone=np.isin(an,[v for k,v in names.items() if is_bone(k)])
    if not np.any(bone): raise ValueError('Maska kości jest pusta.')
    bone_roi=ndi.distance_transform_edt(~bone[bounds],sampling=spacing)<=1.0;global_data=None
    for i,side in enumerate(SIDES):
        log(side+' nerka: pomiar kandydatów i kontrola kości…')
        shape,to,_=grid_covering_region(roi,i+1,d,org,td,anchor)
        image=affine_pull(ct,d,o,shape,td,to);region=affine_pull(roi,d,org,shape,td,to,labels=True)
        br=affine_pull(bone_roi,d,org,shape,td,to,labels=True)
        if hu_grids is not None:
            lo,hi=grow(np.zeros(3,int),np.array(shape),np.ones(3,bool),np.ones(3,bool),ct.shape,d,o,td,to)
            hu_grids['manual',side]=(tuple(hi-lo),td.copy(),to+td.T@lo[::-1],d.copy(),o.copy(),ct.shape)
        stats,labels=measure(image,region,i+1,td,to)
        del image,region
        kept=np.ones(len(stats['objects'])+1,bool);kept[0]=False;flags=np.zeros(kept.shape,'u1')
        for obj in stats['objects']:
            num=obj['number'];m=(labels==num);local_frac=float(np.mean(br[m]>0));edge=obj['roi_edge']
            if edge and local_frac>=.5: kept[num]=False;continue
            if edge:
                if global_data is None: global_data=native_bone_association(ct,bone,d)
                assoc,bf=native_votes(np.argwhere(m),td,to,d,o,*global_data)
                if assoc>=.5 and bf>=.5:kept[num]=False;continue
            flags[num]=int(edge) | (2*int(local_frac>0))
        base=kept[labels];flag0=flags[labels];pos=np.argwhere(base)
        initial_bounds=None
        if len(pos):
            lo=pos.min(0)-40;hi=pos.max(0)+41
            first_lo=lo.copy();first_hi=hi.copy()
            for attempt in range(3):
                sh=tuple(hi-lo);fo=to+td.T@lo[::-1]
                im=affine_pull(ct,d,o,sh,td,fo)
                seed=affine_pull(base,td,to,sh,td,fo,labels=True)>0
                reasons=affine_pull(flag0,td,to,sh,td,fo,labels=True)
                flag=reasons>0
                if int(seed.sum())!=len(pos) or not np.all(im[seed]>=250):raise ValueError('Błąd geometrii ogniska na siatce pomiarowej.')
                high=im>=250
                full=ndi.binary_propagation(seed,structure=CONNECTIVITY,mask=high)
                lower=np.array([full.take(0,axis=j).any() for j in range(3)])
                upper=np.array([full.take(-1,axis=j).any() for j in range(3)])
                if attempt==2 or not (lower.any() or upper.any()):break
                new_lo,new_hi=grow(lo,hi,lower,upper,ct.shape,d,o,td,to)
                if np.array_equal(new_lo,lo) and np.array_equal(new_hi,hi):break
                lo,hi=new_lo,new_hi
                log(side+': poszerzam pole w kierunku ogniska…')
                del full,seed,high,flag,im
            if hu_grids is not None:
                im.setflags(write=False)
                hu_grids[side]=(im,td.copy(),fo.copy())
            del im
            initial_bounds=(first_lo-lo,first_hi-lo)
            add=full&~seed;flagadd=add&ndi.binary_propagation(flag,structure=CONNECTIVITY,mask=high)
            old=seed.astype('u1')+2*flagadd.astype('u1')+3*(add&~flagadd).astype('u1')
        else:
            fo=to;old=np.zeros_like(base,'u1');reasons=flag0;flag=reasons>0
        hull=affine_pull(hulls[i],d,org,old.shape,td,fo,labels=True)>0
        new,record=partition(old,hull,td,fo,flag,initial_bounds,reasons)
        yield side,new,td,fo,record,old
