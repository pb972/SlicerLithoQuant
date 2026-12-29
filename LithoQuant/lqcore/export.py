"""One anatomy snapshot and two editable results. Internal grids use KJI indices and LPS geometry."""
import gzip, tempfile, shutil
import numpy as np
from .frozen8.grid import header
from . import language as lang
from .patient import safe

def acquisition(vol,db):
    spacing=vol.GetSpacing()
    result=['%.6g'%float(x) for x in spacing]+['']*4
    try:
        uid=vol.GetAttribute('DICOM.instanceUIDs').split()[0]
        path=db.fileForInstance(uid)
        if path and str(db.fileValue(path,'0008,0018')).strip()==uid:
            for i,t in enumerate(('0018,0050','0008,1090','0018,0060','0018,1210')):
                result[3+i]=safe(str(db.fileValue(path,t) or ''))
    except Exception:pass
    return result

def metadata(report):
    t=report.get('timing',{})
    names=['Wersja','Tryb','Force CPU','TS s','LQ s','Razem s','X mm','Y mm','Z mm','Grubość warstwy mm','Model TK','kVp','Kernel']
    def num(x):return '' if x is None else ('%.3f'%x).replace('.',',')
    vals=[t.get('wersja',''),t.get('tryb',''),{True:'tak',False:'nie',None:''}[t.get('force_cpu')]]+[num(t.get(k)) for k in ('TS_s','LQ_s','razem_s')]
    tech=list(report.get('acquisition',['']*7))
    if lang.english:
        names=['Version','Mode','Force CPU','TS s','LQ s','Total s','X mm','Y mm','Z mm','Slice thickness mm','CT model','kVp','Kernel']
        vals=list(map(lang.tr,vals))
    else:
        for i in (0,1,2,3,5):tech[i]=tech[i].replace('.',',')
    return names,vals+tech

def segmentation(path,report,items):
    if items:v,o=items[0]['v'],items[0]['o']
    else:_,v,o,*_=report['manual_geometry']['Prawa']
    aligned=[]
    for f in items:
        shift=np.linalg.solve(v.T,f['o']-o)
        if not np.allclose(v,f['v']) or not np.allclose(shift,np.rint(shift),atol=1e-4,rtol=0):
            raise ValueError('Niezgodne siatki ognisk.')
        aligned.append(f['points']+np.rint(shift).astype(int)[::-1])
    if aligned:
        lo=np.min([a.min(0) for a in aligned],0)-1
        shape=np.max([a.max(0) for a in aligned],0)-lo+2
        o=o+lo[::-1]@v
    else:shape=(1,1,1)
    if len(items)>65535:raise ValueError('Niezgodna liczba ognisk.')
    mask=np.zeros(shape,dtype='<u2')
    h=header(shape,v,o)
    lines=['NRRD0004','type: unsigned short','endian: little','dimension: 3',
           'space: left-posterior-superior','sizes: '+h['sizes'],'space directions: '+h['space directions'],
           'kinds: domain domain domain','encoding: gzip','space origin: '+h['space origin'],
           'Segmentation_ContainedRepresentationNames:=Binary labelmap|',
           'Segmentation_MasterRepresentation:=Binary labelmap','Segmentation_ReferenceImageExtentOffset:=0 0 0']
    for j,(f,a) in enumerate(zip(items,aligned)):
        q=a-lo
        if mask[tuple(q.T)].any():raise ValueError('Niezgodna maska wynikowa.')
        mask[tuple(q.T)]=j+1
        extent=' '.join(str(x) for pair in zip(q.min(0)[::-1],q.max(0)[::-1]) for x in pair)
        color='0.16 0.8 0.56' if f['side']=='Prawa' else '0.22 0.65 1'
        for k,x in dict(ID=f['sid'],Name=lang.tr(f['side'])+' #'+str(f['id'])+(' - '+lang.tr('UCIĘTE') if f.get('cut') else ''),LabelValue=j+1,Layer=0,Color=color,Extent=extent).items():
            lines.append(f'Segment{j}_{k}:={x}')
    with path.open('wb') as stream:
        stream.write(('\n'.join(lines)+'\n\n').encode())
        with gzip.GzipFile(fileobj=stream,mode='wb',compresslevel=2) as z:z.write(mask)

def publish(folder,report,items,write_csv,included):
    folder.mkdir(exist_ok=True,parents=True)
    mask=folder/'LithoQuant.seg.nrrd'
    csv=folder/'LithoQuant.csv'
    with tempfile.TemporaryDirectory(dir=folder) as temp:
        from pathlib import Path
        tmp=Path(temp)
        write_csv(tmp,report,items)
        segmentation(tmp/mask.name,report,[f for f in items if included(f)])
        backup=tmp/'previous'
        if mask.exists():shutil.copyfile(mask,backup)
        (tmp/mask.name).replace(mask)
        try:(tmp/csv.name).replace(csv)
        except Exception:
            if backup.exists():backup.replace(mask)
            else:mask.unlink()
            raise

def save_initial(folder, anatomy, report, items, save_results):
    """Publish a new study only once all three files are ready."""
    from pathlib import Path
    folder.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=folder.parent, prefix='.lq_') as tmp:
        staged = Path(tmp) / 'results'
        staged.mkdir()
        # Copy the exact compressed input used by run_lq, including hidden organs.
        target = staged / 'TotalSegmentator.seg.nrrd'
        shutil.copyfile(anatomy, target)
        if not target.stat().st_size or target.stat().st_size != anatomy.stat().st_size:
            raise OSError('TotalSegmentator.seg.nrrd — incomplete file / niepełny plik')
        save_results(staged, report, items)
        if folder.exists():
            raise FileExistsError(str(folder))
        staged.rename(folder)
