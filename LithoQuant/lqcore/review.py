"""Read-only input masks; one individually addressable segment per connected focus."""
from . import density
from . import language as lang
import csv, gzip, json
import numpy as np
from scipy import ndimage as ndi
from .frozen8.io import CATEGORIES as CATS, read_nrrd
from .frozen8.grid import CONNECTIVITY, header, affine_pull
from .frozen8.cli import run_files

def run_lq(ct,seg,out,case,log,grids):
    base=run_files(ct,seg,out/'8_0',case,log,hu_grids=grids)
    base['_native']=grids.pop('native')
    for side,d in base['sides'].items():
        d['LQ_8_0_mm3']=d['v8_auto_mm3']
        d['maska']='8_0/'+d['mask_file']
    return base

def manual_focus(items,side,geometry,ct):
    shape,v,o,sd,so,ct_shape=geometry
    if tuple(ct.shape)!=tuple(ct_shape):raise ValueError('Niezgodny rozmiar TK.')
    grid=next((x['grid'] for x in items if x.get('manual') and x['side']==side),None)
    if grid is None:grid=affine_pull(ct,sd,so,shape,v,o)
    k=1+max((x['id'] for x in items if x['side']==side),default=0)
    empty=np.empty((0,3),int)
    return dict(manual=True,side=side,id=k,sid=f'R_{side}_{k}',grid=grid,v=v,o=o,shape=shape,
                ars=False,cut=False,border=False,source='ręcznie',decision=True,points=empty,
                initial=empty,original=None,original_hu=None,file='')

def insert_focus(folder,report,items,f,pts,filename):
    trial=f.copy()
    change(folder,report,items+[trial],trial,pts,filename)
    trial.update(initial=pts,first_file=filename)
    items.append(trial)
    return trial


def pending(f):
    return f.get('ukm_far',False) and f['decision'] is None

def ukm_status(f):
    if not f.get('ukm_far'):return ''
    return 'poza maską UKM – do sprawdzenia' if pending(f) else 'poza maską UKM'

def screen_ukm(items,views):
    # Same 1 mm RAS lattice and ellipsoid as ukm.reconstruct.
    from scipy.spatial import cKDTree
    flags=[False]*len(items)
    for side,key in [('Prawa','right'),('Lewa','left')]:
        if key not in views:continue
        a,d,mask,origin,_,_=views[key]
        if mask.shape!=(161,105,117) or mask.sum()<350:continue
        tree=cKDTree(np.argwhere(mask)[:,::-1])
        for i,f in enumerate(items):
            if f['side']!=side or not f['ars'] or f.get('cut') or f.get('manual') or f.get('file'):continue
            xyz=(f['points'][:,::-1]@f['v']+f['o'])*[-1.,-1.,1.]-origin
            if not len(xyz) or not np.isfinite(xyz).all():continue
            if np.any(np.sum(((xyz-[58,52,80])/[54,46,76])**2,axis=1)>=1):continue
            lo=np.floor(xyz.min(0)).astype(int)-2
            hi=np.ceil(xyz.max(0)).astype(int)+3
            region=tuple(slice(x,y) for x,y in zip(lo[::-1],hi[::-1]))
            if any(not np.all(np.isfinite(v[region]) & (v[region]>-1500)) for v in (a,d)):continue
            # Minimum distance over the entire focus, not its centroid.
            flags[i]=bool(tree.query(xyz)[0].min()>2.0)
    return flags

def apply_ukm(folder,report,items,views):
    flags=screen_ukm(items,views)
    before=[f.get('ukm_far',False) for f in items]
    if flags==before:return False
    if any(flags):
        from .export import segmentation
        raw=folder/'LithoQuant_NCCT.seg.nrrd'
        if not raw.exists():
            import tempfile
            with tempfile.TemporaryDirectory(dir=folder) as tmp:
                temp=raw.__class__(tmp)/raw.name
                segmentation(temp,report,[dict(f,points=f['initial']) for f in items if f['ars']])
                temp.replace(raw)
    for f,flag in zip(items,flags):f['ukm_far']=flag
    try:save(folder,report,items)
    except Exception:
        for f,flag in zip(items,before):f['ukm_far']=flag
        raise
    return True

def included(f):
    if f.get('cut'):return f['decision'] is True
    if pending(f):return False
    return f['ars'] if f['decision'] is None else f['decision']

def total(items,side):
    return sum(f['mm3'] for f in items if f['side']==side and included(f))

def hu_stats(grid,pts):
    if not len(pts):return None
    data=grid[tuple(pts.T)].astype(np.float64)
    return (len(data),float(data.mean()),float(data.std(ddof=0)),float(data.max()),float(data.min()))

def pooled(items,side=None,method=None):
    rows=[f['original_hu'] if method else f['hu'] for f in items
          if (side is None or f['side']==side) and (f[method] if method else included(f))]
    if not rows:return None
    n=sum(r[0] for r in rows)
    mean=sum(r[0]*r[1] for r in rows)/n
    variance=sum(r[0]*(r[2]**2+(r[1]-mean)**2) for r in rows)/n
    return (n,mean,variance**.5,max(r[3] for r in rows),min(r[4] for r in rows))+density.aggregate(rows)

def prepare(folder,report,hu_grids):
    base=json.loads((folder/'8_0'/'wynik.json').read_text(encoding='utf8'))
    if base['input_sha256']!=report['input_sha256']:raise ValueError('Niezgodne badania.')
    items=[]
    for side,d in report['sides'].items():
        a,_,v,o=read_nrrd(folder/d['maska'])
        labels,n=ndi.label(a>0,CONNECTIVITY)
        components=base['sides'][side]['components']
        if n!=len(components) or n>65535:raise ValueError('Niezgodna liczba ognisk.')
        if not n:
            if d['LQ_8_0_mm3']:raise ValueError('Pusta maska przy dodatnim wyniku.')
            continue
        grid,axes,origin=hu_grids[side]
        if grid.shape!=a.shape or not np.allclose(v,axes,atol=1e-7,rtol=0) or not np.allclose(o,origin,atol=1e-6,rtol=0):
            raise ValueError('Niezgodność siatki HU i obrysu: '+side)
        h=header(a.shape,v,o)
        lines=['NRRD0004','type: unsigned short','endian: little','dimension: 3',
               'space: left-posterior-superior','sizes: '+h['sizes'],'space directions: '+h['space directions'],
               'kinds: domain domain domain','encoding: gzip','space origin: '+h['space origin'],
               'Segmentation_ContainedRepresentationNames:=Binary labelmap|',
               'Segmentation_MasterRepresentation:=Binary labelmap','Segmentation_ReferenceImageExtentOffset:=0 0 0']
        for j,(box,c) in enumerate(zip(ndi.find_objects(labels),components)):
            k=j+1
            p=np.argwhere(labels[box]==k)+[s.start for s in box]
            values=a[tuple(p.T)]
            cat=int(values[0])
            ars=cat in (1,2)
            if (not np.all(values==cat) or c['id']!=k or ars!=c['counted'] or
                abs(len(p)*abs(np.linalg.det(v))-c['mm3'])>1e-5):
                raise ValueError('Niezgodna geometria ogniska: '+side+' #'+str(k))
            near=p[np.argmin(np.sum((p-p.mean(0))**2,axis=1))]
            point=(near[::-1]@v+o)*[-1,-1,1]
            sid=f'LQ_{side}_{k}'
            source='LQ 8.0' if ars else 'poza wynikiem'
            if cat==2:source+=' (!)'
            cut=c.get('truncated',False)
            border=c.get('boundary_review',False)
            if border:
                source='UCIĘTE – fragment' if cut else 'POSZERZONE – sprawdź'
            hu=hu_stats(grid,p)+density.measure(grid,p,v,o,report["_native"])
            if hu[4]<250:raise ValueError('Niezgodność progu HU z maską automatyczną.')
            items.append(dict(reason=c.get('review_reason',0),grid=grid,hu=hu,original_hu=hu,cut=cut,border=border,side=side,id=k,sid=sid,mm3=c['mm3'],ars=ars,source=source,
                              point=point.tolist(),decision=None,original=c['mm3'],file='',
                              points=p,initial=p,v=v,o=o,shape=a.shape))
            extent=' '.join(str(x) for s in box[::-1] for x in (s.start,s.stop-1))
            for key,val in dict(ID=sid,Name=lang.tr(f"{side} #{k} | {source.replace('LQ 8.0', 'auto')}"),LabelValue=k,Layer=0,
                                Color=CATS[cat][1],Extent=extent).items():
                lines.append(f'Segment{j}_{key}:={val}')
        if total(items,side)!=d['LQ_8_0_mm3']:
            raise ValueError('Suma ognisk nie odpowiada wynikom automatycznym.')
        with (folder/(side+'_Ogniska.seg.nrrd')).open('wb') as stream:
            stream.write(('\n'.join(lines)+'\n\n').encode())
            with gzip.GzipFile(fileobj=stream,mode='wb',compresslevel=2) as z:
                z.write(np.ascontiguousarray(labels,dtype='<u2'))
    return items

def remove_manual(folder,report,items,index):
    if not 0<=index<len(items) or not items[index].get('manual'):
        raise ValueError('Można usunąć tylko ręcznie dodany złóg.')
    remaining=items[:index]+items[index+1:]
    save(folder,report,remaining)
    return items.pop(index)


def save(folder,report,items):
    from .export import publish
    publish(folder,report,items,write_csv,included)

def write_csv(folder,report,items):
    from .export import metadata
    from .diameter import dmax,largest
    dst=folder/'LithoQuant.csv'
    tmp=dst.with_suffix('.tmp')
    def num(x):return '' if x is None else f'{x:.3f}'.replace('.',',')
    fields=['N wokseli','Średnia HU','SD HU','Max HU','Min HU']
    def values(stats):
        return [stats[0],*map(num,stats[1:5])] if stats else ['']*5
    def extended(stats):
        if not stats:return ['']*4
        count=len(stats[7])
        return [num(stats[5]),num(stats[8]),count,'0' if not count else ('1-4' if count<5 else '5+')]
    def flag(x):return {None:'',True:'tak',False:'nie'}[x]
    try:
        with tmp.open('w',encoding='utf-8-sig',newline='') as stream:
            w=lang.Writer(stream,delimiter=';',patient_data=report.get('patient'),extra=metadata(report))
            w.writerow(['Kod','Nerka','Typ','ID','Źródło','mm3','LQ tak/nie','Decyzja','Wliczone','Wynik mm3','LQ mm3','R','A','S','Pierwotnie mm3','Segment ID']+fields+['Pierwotnie '+k for k in fields]+['LQ '+k for k in fields]+['Core50 HU','P95 HU','N TK','N TK (0 / 1-4 / 5+)','Dmax 3D (mm)'])
            for side,d in report['sides'].items():
                group=[f for f in items if f['side']==side]
                progress=str(sum(f['decision'] is not None for f in group))+'/'+str(len(group))
                if d.get('boundary_count'):
                    progress+='; poza automatem: '+str(d['boundary_count'])+', ucięte: '+str(d['truncated_count'])
                w.writerow([report['case'],side,'SUMA','','','','',progress,'',num(total(items,side)),
                            num(d['LQ_8_0_mm3']),'','','','','']+values(pooled(items,side))+values(None)
                           +values(pooled(items,side,'ars'))+extended(pooled(items,side))+[num(largest(items,side))])
                for f in group:
                    w.writerow([report['case'],side,'Ognisko',f['id'],f['source']+(' · '+ukm_status(f) if ukm_status(f) else ''),num(f['mm3']),flag(f['ars']),
                                {None:'domyślna',True:'włącz',False:'wyłącz'}[f['decision']],flag(included(f)),
                                num(f['mm3'] if included(f) else 0),'',*map(num,f['point']),num(f['original']),f['sid'] if included(f) else '']+values(f['hu'])+values(f['original_hu'])
                               +values(f['original_hu'] if f['ars'] else None)+extended(f['hu'])+[num(dmax(f))])
            partial=any(d.get('boundary_count') for d in report['sides'].values())
            w.writerow([report['case'],'Obie','ŁĄCZNIE','','','','','Graniczne poza automatem' if partial else '','',
                        num(sum(f['mm3'] for f in items if included(f))),
                        num(sum(f['original'] for f in items if f['ars'])),
                        '','','','','']+values(pooled(items))+values(None)+values(pooled(items,method='ars'))+extended(pooled(items))+[num(largest(items))])
        tmp.replace(dst)
    finally:
        tmp.unlink(missing_ok=True)

def view_size(f,minimum):
    xyz=(f['points'][:,::-1]@f['v']+f['o'])*[-1,-1,1]
    return max(minimum,2*np.abs(xyz-f['point']).max()+18)

def matrix(f):
    m=np.eye(4)
    m[:3,:3]=f['v'].T
    m[:3,3]=f['o']
    m[:2]*=-1
    return m

def edited_points(f,mask,extent,ras):
    transform=np.linalg.solve(matrix(f),ras)
    # Slicer may crop or reindex an edited labelmap, but must preserve its 0.5 mm lattice.
    if not np.allclose(transform[:3,:3],np.eye(3),atol=1e-5) or not np.allclose(
        transform[:3,3],np.rint(transform[:3,3]),atol=1e-3,rtol=0):
        raise ValueError('Zmieniona siatka edycji. Anuluj i ponów edycję na siatce LQ.')
    pts=np.argwhere(mask>0)+np.array(extent[::2])[::-1]+np.rint(transform[:3,3]).astype(int)[::-1]
    if not len(pts):raise ValueError('Pusta maska. Aby pominąć ognisko, anuluj i wybierz Wyłącz.')
    if np.any(pts<0) or np.any(pts>=f['shape']):raise ValueError('Korekta wychodzi poza siatkę LQ.')
    return pts

def change(folder,report,items,f,pts,filename):
    if f.get('manual') and (not len(pts) or np.any(pts<=0) or np.any(pts>=np.array(f['shape'])-1)):
        raise ValueError('Pusty obrys lub obrys na granicy pola nerki. Sprawdź stronę i zakres TK.')
    # Reserve the original footprints too: undo must always be possible.
    if filename:
        occupied=set(map(tuple,pts))
        for other in items:
            if other is f:continue
            offset=np.linalg.solve(f['v'].T,other['o']-f['o'])
            if not np.allclose(other['v'],f['v']) or not np.allclose(offset,np.rint(offset),atol=1e-4):
                raise ValueError('Niezgodne siatki ognisk.')
            for group in (other['points'],other['initial']):
                if not occupied.isdisjoint(map(tuple,group+np.rint(offset).astype(int)[::-1])):
                    raise ValueError('Korekta nachodzi na inne ognisko lub jego pierwotny obrys: '+other['sid'])
    prev=f.copy()
    near=pts[np.argmin(np.sum((pts-pts.mean(0))**2,axis=1))]
    f.update(hu=hu_stats(f["grid"],pts)+density.measure(f["grid"],pts,f["v"],f["o"],report["_native"]),points=pts,mm3=round(len(pts)*abs(np.linalg.det(f['v'])),6),file=filename,
             point=((near[::-1]@f['v']+f['o'])*[-1,-1,1]).tolist())
    try:save(folder,report,items)
    except Exception:
        f.update(prev)
        raise


def subtract_points(f,pts):
    original=f['points']
    keep=~np.isin(np.ravel_multi_index(original.T,f['shape']),np.ravel_multi_index(pts.T,f['shape']))
    if keep.all():raise ValueError('Obrys nie przecina wybranego ogniska.')
    if not keep.any():raise ValueError('Usunięto całe ognisko. Anuluj i użyj Wyłącz.')
    return original[keep]


def roi_points(f, seed, pose, size, threshold=250, existing_only=False):
    """Select one connected high-density component seeded by Draw inside an oriented RAS box."""
    from itertools import product
    size=np.asarray(size,float)
    if not np.isfinite(size).all() or np.any(size<0.5):
        raise ValueError('Zbyt mała obwiednia.')
    local=np.linalg.solve(pose,matrix(f))
    corners=np.array(list(product((-1,1),repeat=3)))*size/2
    ijk=np.linalg.solve(local[:3,:3],(corners-local[:3,3]).T).T
    lo=np.maximum(0,np.floor(ijk.min(0)).astype(int)[::-1])
    hi=np.minimum(f['shape'],np.ceil(ijk.max(0)).astype(int)[::-1]+1)
    if np.any(hi<=lo) or np.prod(hi-lo)>8000000:
        raise ValueError('Zmniejsz ramkę lub przesuń ją w pole wybranej nerki.')
    box=tuple(slice(a,b) for a,b in zip(lo,hi))
    if threshold not in (100,150,200,250):raise ValueError('Nieznany próg HU.')
    valid=f['grid'][box]>threshold
    if existing_only:
        original=f['points']
        subset=original[np.all((original>=lo)&(original<hi),axis=1)]-lo
        current=np.zeros(valid.shape,dtype=bool)
        current[tuple(subset.T)]=True
        valid &= current
    xyz=np.ogrid[box][::-1]
    for row,radius in zip(local[:3],size/2):
        coord=sum(c*x for c,x in zip(row,xyz))+row[3]
        valid &= np.abs(coord)<=radius+1e-6
    if seed is None:
        # Direct enlargement includes disconnected fragments in the box.
        pts=np.argwhere(valid)+lo
    else:
        labels,_=ndi.label(valid,CONNECTIVITY)
        inside=seed[np.all((seed>=lo)&(seed<hi),axis=1)]-lo
        hits=np.unique(labels[tuple(inside.T)])
        hits=hits[hits!=0]
        if not len(hits):
            raise ValueError(f'Brak punktów > {threshold} HU we wspólnej części obrysu i ramki. Popraw ramkę lub wróć do Draw.')
        if len(hits)>1:
            raise ValueError(f'Obrys obejmuje kilka ognisk > {threshold} HU. Zawęź ramkę do jednego złogu.')
        pts=np.argwhere(labels==hits[0])+lo
    coords=pts[:,::-1]@local[:3,:3].T+local[:3,3]
    edge=bool(np.any(size/2-np.abs(coords)<=np.abs(local[:3,:3]).sum(1)+1e-6))
    return pts,edge

def box_union(f,items,pose,size,threshold):
    selected,edge=roi_points(f,None,pose,size,threshold)
    flat=lambda p:np.ravel_multi_index(p.T,f['shape'])
    before=flat(f['points'])
    extra=np.setdiff1d(flat(selected),before)
    overlap=len(selected)-len(extra)
    candidates=len(extra)
    for other in items:
        if other is f or not len(extra):continue
        offset=np.linalg.solve(f['v'].T,other['o']-f['o'])
        if not np.allclose(other['v'],f['v']) or not np.allclose(offset,np.rint(offset),atol=1e-4):
            raise ValueError('Niezgodne siatki ognisk.')
        for group in (other['points'],other['initial']):
            local=group+np.rint(offset).astype(int)[::-1]
            local=local[np.all((local>=0)&(local<f['shape']),axis=1)]
            extra=np.setdiff1d(extra,flat(local))
    merged=np.union1d(before,extra)
    pts=np.column_stack(np.unravel_index(merged,f['shape']))
    return pts,edge,(len(selected),overlap,candidates-len(extra),len(extra))

def correct_roi(f,seed,pose,size,threshold,subtract):
    selected,edge=roi_points(f,seed,pose,size,threshold,existing_only=subtract)
    return threshold_edit(f,selected,threshold,subtract),edge

def threshold_edit(f,draft,threshold,subtract):
    """Apply strict HU cutoff only to Draw changes, on the measurement grid."""
    if threshold not in (100,150,200,250):
        raise ValueError('Nieznany próg HU.')
    selected=draft[f['grid'][tuple(draft.T)]>threshold]
    if subtract:
        if not len(selected):
            raise ValueError(f'W obrysie nie ma wokseli > {threshold} HU. Zmień próg lub obrys.')
        return subtract_points(f,selected)
    flat=lambda pts:np.ravel_multi_index(pts.T,f['shape'])
    union=np.union1d(flat(f['points']),flat(selected))
    if len(union)==len(f['points']):
        raise ValueError(f'Brak nowych wokseli > {threshold} HU. Zmień próg lub obrys.')
    return np.column_stack(np.unravel_index(union,f['shape']))



def growth_preview(f,items,threshold):
    """Return additional KJI voxels within 2 mm of the saved mask, never mutate it."""
    if f.get('cut') or threshold not in (100,150,200,250):
        raise ValueError('Nie można rozszerzyć tego ogniska.')
    pts=f['points']
    spacing=np.linalg.norm(f['v'],axis=1)[::-1]
    pad=np.ceil(2/spacing).astype(int)+1
    lo=np.maximum(0,pts.min(0)-pad)
    hi=np.minimum(f['shape'],pts.max(0)+pad+1)
    box=tuple(slice(a,b) for a,b in zip(lo,hi))
    seed=np.zeros(hi-lo,bool)
    seed[tuple((pts-lo).T)]=True
    dist=ndi.distance_transform_edt(~seed,sampling=spacing)
    allowed=(dist<=2.000001)&(f['grid'][box]>threshold)
    for other in items:
        if other is f:continue
        offset=np.linalg.solve(f['v'].T,other['o']-f['o'])
        if not np.allclose(other['v'],f['v']) or not np.allclose(offset,np.rint(offset),atol=1e-4):
            raise ValueError('Niezgodne siatki ognisk.')
        for group in (other['points'],other['initial']):
            local=group+np.rint(offset).astype(int)[::-1]-lo
            local=local[np.all((local>=0)&(local<hi-lo),axis=1)]
            allowed[tuple(local.T)]=False
    grown=ndi.binary_propagation(seed,structure=ndi.generate_binary_structure(3,1),mask=allowed|seed)
    extra=np.argwhere(grown&~seed)+lo
    if np.any(extra<=0) or np.any(extra>=np.asarray(f['shape'])-1):
        raise ValueError('Rozszerzenie dochodzi do brzegu pola. Użyj ręcznego obrysu.')
    return extra
