"""Read 3-D scalar Slicer NRRD and same-series, one-layer TotalSegmentator anatomy."""
from pathlib import Path
import math, gzip, re, hashlib
import numpy as np
from .grid import header

def sha(path):
    with open(path,'rb') as f: return hashlib.file_digest(f,'sha256').hexdigest() if hasattr(hashlib,'file_digest') else _sha(f)
def _sha(f):
    h=hashlib.sha256()
    for b in iter(lambda:f.read(1024*1024),b''): h.update(b)
    return h.hexdigest()
def read_nrrd(path):
    with open(path,'rb') as f:
        if not f.readline().startswith(b'NRRD000'): raise ValueError('Oczekiwano NRRD.')
        h={}
        while True:
            b=f.readline()
            if b in (b'\n',b'\r\n'): break
            if not b: raise ValueError('Niekompletny nagłówek NRRD.')
            line=b.decode('utf-8').strip()
            if line.startswith('#'): continue
            k,sep,v=line.partition(':'); h[k]=v.lstrip('= ').strip()
        if h.get('dimension')!='3' or h.get('space','').lower() not in ('left-posterior-superior','lps'):
            raise ValueError('Potrzebny pojedynczy trójwymiarowy wolumen LPS (segmentacja jednowarstwowa).')
        if any(k in h for k in ('data file','datafile','byte skip','line skip')): raise ValueError('Wymagany samodzielny NRRD.')
        types={k:t for keys,t in [('int int32 int32_t','i4'),('short int16 int16_t','i2'),('ushort uint16 uint16_t','u2'),('uchar uint8 uint8_t','u1'),('uint uint32 uint32_t','u4'),('char int8 int8_t','i1'),('float','f4'),('double','f8')] for k in keys.split()}
        types.update({'unsigned char':'u1','unsigned short':'u2','unsigned short int':'u2','short int':'i2','signed short':'i2','signed short int':'i2','signed int':'i4','unsigned int':'u4','signed char':'i1'})
        shape=tuple(map(int,h['sizes'].split()))[::-1]
        if len(shape)!=3 or min(shape)<1: raise ValueError('Nieprawidłowy rozmiar NRRD.')
        enc=h.get('encoding','').lower()
        if enc not in ('gzip','gz','raw'): raise ValueError('Obsługiwane kodowanie: gzip lub raw.')
        endian=h.get('endian','little')
        if endian not in ('little','big'): raise ValueError('Nieznana kolejność bajtów.')
        dt=np.dtype(('<' if endian=='little' else '>')+types[h['type'].lower()])
        if enc=='raw': payload=f.read()
        else:
            with gzip.GzipFile(fileobj=f) as g: payload=g.read()
        if len(payload)!=math.prod(shape)*dt.itemsize: raise ValueError('Niepełne dane NRRD.')
        a=np.frombuffer(payload,dt).reshape(shape)
        d=np.asarray([[float(i) for i in t.split(',')] for t in re.findall(r'\(([^)]+)\)',h['space directions'])])
        o=np.asarray([float(i) for i in h['space origin'].strip('()').split(',')])
        if d.shape!=(3,3) or o.shape!=(3,) or not np.isfinite(d).all() or not np.isfinite(o).all() or abs(np.linalg.det(d))<1e-10: raise ValueError('Nieprawidłowa geometria NRRD.')
        return a,h,d,o

def anatomy_labels(h,seg):
    from .grid import is_bone
    result={}; used=set()
    for k in h:
        if not re.fullmatch(r'Segment\d+_LabelValue',k): continue
        pre=k.rsplit('_',1)[0]
        if h.get(pre+'_Layer','0')!='0': raise ValueError('Wymagana jest jednowarstwowa, rozłączna segmentacja anatomiczna.')
        aliases=[re.sub(r'[^a-z0-9]+','_',h.get(pre+s,'').lower()).strip('_') for s in ('_ID','_Name')]
        aliases=[{'right_kidney':'kidney_right','left_kidney':'kidney_left'}.get(x,x) for x in aliases]
        keys=list(dict.fromkeys(x for x in aliases if x in ('kidney_right','kidney_left') or is_bone(x)))
        if not keys: continue
        key=keys[0]; val=int(h[k])
        if val<=0 or key in result or val in used: raise ValueError('Powielona etykieta nerki lub kości.')
        result[key]=val; used.add(val)
    if not all(x in result and np.any(seg==result[x]) for x in ('kidney_right','kidney_left')): raise ValueError('Brak dwóch niepustych masek nerek.')
    if not any(x.startswith('rib_') for x in result) or not any(x.startswith('vertebra') for x in result):
        raise ValueError('Wybierz pełną segmentację TotalSegmentator (obie nerki, żebra i kręgi), nie tylko maski nerek.')
    return result

def align_labels(a,sd,so,shape,d,o):
    if not np.allclose(sd,d,atol=1e-7,rtol=0): raise ValueError('TK i anatomia mają inne osie lub odstępy. Sprawdź serię i geometrię.')
    q=np.linalg.solve(d.T,so-o)[::-1]; offset=np.rint(q).astype(int)
    if not np.allclose(q,offset,atol=1e-5,rtol=0): raise ValueError('Siatki nie są wyrównane do pełnych wokseli; sprawdź rejestrację.')
    if a.shape==tuple(shape) and not offset.any(): return a,'identyczne siatki'
    shape=np.array(shape); a_shape=np.array(a.shape); lo=np.maximum(0,offset);hi=np.minimum(shape,offset+a_shape)
    if (hi<=lo).any(): raise ValueError('Brak wspólnego pola TK i segmentacji.')
    src=tuple(slice(x,y) for x,y in zip(lo-offset,hi-offset)); dst=tuple(slice(x,y) for x,y in zip(lo,hi)); common=a[src]
    if np.count_nonzero(common)!=np.count_nonzero(a): raise ValueError('Niepuste etykiety poza TK; wymagana kontrola właściwej serii.')
    if not lo.any() and np.array_equal(hi,shape): return common,'usunięto wyłącznie puste dopełnienie, bez interpolacji'
    b=np.zeros(tuple(shape),a.dtype);b[dst]=common;return b,'umieszczono etykiety na siatce TK bez interpolacji; poza zapisaną maską tło'

CATEGORIES={1:('Wliczone','0.15 0.79 0.57'),2:('Wliczone - flaga v0.7','0.30 0.68 1'),3:('Poza wynikiem - do oceny, niewliczone','1 0.49 0.17')}
def write_seg(path,vol,d,o,side):
    h=header(vol.shape,d,o); lines=['NRRD0004','type: unsigned char','dimension: 3','space: left-posterior-superior','sizes: '+h['sizes'],'space directions: '+h['space directions'],'kinds: domain domain domain','encoding: gzip','space origin: '+h['space origin'],'Segmentation_ContainedRepresentationNames:=Binary labelmap|','Segmentation_MasterRepresentation:=Binary labelmap','Segmentation_ReferenceImageExtentOffset:=0 0 0']
    for i,(val,(name,col)) in enumerate(CATEGORIES.items()):
        pos=np.nonzero(vol==val)
        extent=' '.join(str(v) for ax in pos[::-1] for v in (ax.min(),ax.max())) if pos[0].size else '0 -1 0 -1 0 -1'
        lines.extend([f'Segment{i}_ID:=LQ8_{side}_{val}',f'Segment{i}_Name:={side}: {name}',f'Segment{i}_LabelValue:={val}',f'Segment{i}_Layer:=0',f'Segment{i}_Color:={col}',f'Segment{i}_Extent:={extent}'])
    with open(path,'wb') as f:
        f.write(('\n'.join(lines)+'\n\n').encode())
        with gzip.GzipFile(fileobj=f,mode='wb',mtime=0,compresslevel=2) as g: g.write(np.ascontiguousarray(vol,dtype='u1'))
