"""CLI: python -m lqcore.frozen8.cli CT.nrrd Anatomy.seg.nrrd --out NEW_DIR [--case ARS020]"""
from .. import language as lang
import argparse, csv, json, os, re, tempfile, itertools
import numpy as np
from pathlib import Path
from . import __version__
from .engine import measure8
from .io import read_nrrd,anatomy_labels,align_labels,sha,write_seg

def run_files(ct_path, anatomy_path, output, case='Badanie', log=print, observer=None, hu_grids=None):
    if not re.fullmatch(r'[A-Za-z0-9_-]{1,60}',case): raise ValueError('Identyfikator badania: litery ASCII, cyfry, _ lub -.')
    dst=Path(output);dst.parent.mkdir(parents=True,exist_ok=True)
    if dst.exists() and (not dst.is_dir() or any(dst.iterdir())): raise ValueError('Wybierz nowy lub pusty katalog wyników.')
    with tempfile.TemporaryDirectory(dir=dst.parent,prefix='lqcore.frozen8_') as tmp:
        tmp=Path(tmp); ct,_,d,o=read_nrrd(ct_path);a,h,sd,so=read_nrrd(anatomy_path)
        an,align=align_labels(a,sd,so,ct.shape,d,o);names=anatomy_labels(h,an)
        gram=d@d.T; sp=np.linalg.norm(d,axis=1);corner_shift=0.
        if not np.allclose(gram,np.diag(sp**2),atol=1e-8,rtol=0):
            # Same rotation-only correction as archived ARS016; bound any metadata displacement.
            u,_,v=np.linalg.svd(d/sp[:,None]); corrected=(u@v)*sp[:,None]
            corners=itertools.product(*[(0,int(n)-1) for n in ct.shape[::-1]])
            corner_shift=max(float(np.linalg.norm(np.asarray(q)@(corrected-d))) for q in corners)
            if corner_shift>0.001: raise ValueError('Siatka TK nie jest ortogonalna; odchylenie przekracza 0,001 mm w narożnikach. Wymagana kontrola geometrii.')
            d=corrected
        if hu_grids is not None:hu_grids['native']=(ct,d,o)
        report={'algorithm_version':__version__,'case':case,'geometry':align,'orthogonalization_max_corner_shift_mm':corner_shift,'hu_threshold':250,'grid_mm':0.5,
                'margin_mm':5,'anchor':'at least one voxel centre in the undilated same-side convex hull, after v0.7 26-connected extension','input_sha256':{'ct':sha(ct_path),'anatomy':sha(anatomy_path)},'sides':{}}
        for side,new,td,to,rec,old in measure8(ct,an,names,d,o,log,hu_grids):
            name=side+'_8_0.seg.nrrd';write_seg(tmp/name,new,td,to,side)
            rec['mask_file']=name;report['sides'][side]=rec
            if observer:observer(side,new,td,to,rec,old)
        (tmp/'wynik.json').write_text(json.dumps(report,indent=2,ensure_ascii=False,allow_nan=False)+'\n',encoding='utf-8')
        with (tmp/'wynik.csv').open('w',encoding='utf-8-sig',newline='') as f:
            w=lang.Writer(f,delimiter=';');w.writerow(['Badanie','Wersja','Nerka','Automat_mm3','Poza_obwiednia_do_oceny_niewliczone_mm3','W_tym_wliczone_z_flaga_v07_mm3','Surowe_v07_mm3','Graniczne poza sumą','W tym ucięte'])
            for side,r in report['sides'].items():
                nums=[r[k] for k in ('v8_auto_mm3','outside_review_not_counted_mm3','counted_with_v07_flag_mm3','v07_candidate_mm3')]
                w.writerow([case,__version__,side,*[f'{x:.3f}'.replace('.',',') for x in nums],r['boundary_count'],r['truncated_count']])
        if dst.exists(): dst.rmdir()
        os.replace(tmp,dst)
    return report

if __name__=='__main__':
    p=argparse.ArgumentParser(description='LithoQuant 8.0 – TK bez kontrastu i pełna segmentacja anatomiczna TotalSegmentator.')
    p.add_argument('ct');p.add_argument('anatomy');p.add_argument('--out',required=True);p.add_argument('--case',default='Badanie');a=p.parse_args()
    res=run_files(a.ct,a.anatomy,a.out,a.case,lambda msg:print(msg,flush=True))
    for side,r in res['sides'].items():print(f"{side}: {r['v8_auto_mm3']:.3f} mm3 (poza obwiednią do oceny: {r['outside_review_not_counted_mm3']:.3f} mm3)",flush=True)
