"""Research-only suggestions. Never load a phase without explicit confirmation."""
import re
import numpy as np


def time_seconds(value):
    try:
        s=str(value).split('.')[0]
        if len(s)==6:
            h,m,t=int(s[:2]),int(s[2:4]),int(s[4:])
            if h<24 and m<60 and t<60:return h*3600+m*60+t
    except ValueError:pass
    return None


def auxiliary(ds):
    label=' '.join(str(ds.get(k,'')) for k in ('ImageType','SeriesDescription'))
    return bool(re.search(r'locali[sz]er|scout|sur[ -]?view|topogram|scanogram|dose[ _-]*(?:info|sr|report|summary)|screen[ _-]*save',label,re.I))


def record(rows,ds,path):
    try:
        if int(ds.get('NumberOfFrames',1))!=1 or auxiliary(ds):return
        orientation=np.asarray(ds.ImageOrientationPatient,float).reshape(2,3)
        pos=np.asarray(ds.ImagePositionPatient,float).reshape(3)
        spacing=np.asarray(ds.PixelSpacing,float).reshape(2)
        dims=(int(ds.Rows),int(ds.Columns))
        if min(dims)<2 or not (spacing>0).all():return
        if not all(np.isfinite(v).all() for v in (orientation,pos,spacing)):return
        if not np.allclose(orientation@orientation.T,np.eye(2),atol=.001):return
        rows.setdefault(str(ds.SeriesInstanceUID),[]).append(
            (pos,path,orientation,spacing,dims,str(ds.get('FrameOfReferenceUID',''))))
    except (AttributeError,TypeError,ValueError):return


def stack(rows):
    if len(rows)<3:return []
    _,_,axes,spacing,dims,frame=rows[0]
    normal=np.cross(*axes)
    out=[]
    for pos,path,o,sp,d,f in rows:
        if d!=dims or frame!=f or not np.allclose(o,axes,atol=.0001) or not np.allclose(sp,spacing):return []
        out.append((float(pos@normal),path))
    out.sort()
    gaps=np.diff([z for z,_ in out])
    if gaps.min()<.01 or not np.allclose(gaps,np.median(gaps),atol=.05,rtol=.02):return []
    return out


def score(a):
    # Fraction of moderately dense tissue in the central half of an axial image.
    from scipy.ndimage import gaussian_filter
    h,w=a.shape
    b=gaussian_filter(a[h//4:3*h//4,w//4:3*w//4].astype('f'),1.4)
    return 100*float(np.mean((b>90)&(b<190)))


def sample_indices(n):
    return np.linspace(.18*n,.77*n,15).astype(int)


def summarize(uid,rows):
    import pydicom
    rows=sorted(rows,reverse=True)
    if len(rows)<20 or rows[0][0]-rows[-1][0]<60:return None
    if len({z for z,_ in rows})!=len(rows):return None
    images=[]
    for i in sample_indices(len(rows)):
        ds=pydicom.dcmread(rows[i][1])
        if "DERIVED" in str(ds.get("ImageType","")).upper():return None
        if abs(np.cross(*np.asarray(ds.ImageOrientationPatient,float).reshape(2,3))[2])<.9:return None
        if str(ds.SeriesInstanceUID)!=uid or str(ds.get('RescaleType','HU')).upper() not in ('HU',''):return None
        a=ds.pixel_array.astype('f')*float(ds.RescaleSlope)+float(ds.RescaleIntercept)
        if a.ndim!=2:return None
        images.append(a)
    label=str(ds.get('SeriesDescription','')).strip()
    tm=time_seconds(ds.get('AcquisitionTime') or ds.get('SeriesTime'))
    return dict(uid=uid,number=str(ds.get('SeriesNumber','?')),label=label,
                tm=tm,thick=str(ds.get('SliceThickness','?')),n=len(rows),
                value=float(np.mean([score(x) for x in images])),images=images)


def suggest(series):
    native=[];late=[]
    for i,s in enumerate(series):
        label=s['label'].casefold().replace('_',' ')
        pattern=r'\b(?:(?:w\s*/\s*o|wo)(?:\s+(?:iv\s+)?contrast)?|ncct|nect|nct|plain|unenhanced|native?|pre[ -]?contrast|non[ -]?contrast|without(?: iv)? contrast|bez(?: podania)? (?:kontr\w*|środka kontr\w*|k\.?|sk)|natyw\w*|przegl\w*)\b'
        rest=re.sub(pattern,' ',label)
        conflict=re.search(r'arter|t[eę]tn|venous|[żz]yln|portal|nefro|nephro|contrast|kontr|enhanc|\bw\s*/|\bc\+|\+\s*(?:c\b|iv\b|sk\b)|\bpost\b',rest)
        if rest!=label and not conflict:
            native.append(i)
        elif conflict and rest!=label:
            return None,None
        if re.search(r'op[oó][zź]|wydal|p[oó][zź]n|delay|excret|urogra|\b(?:[5-9]|1\d)\s*min',label):
            late.append(i)
    if set(native)&set(late) or len(native)>1:return None,None
    timed=all(s['tm'] is not None for s in series)
    order=sorted(range(len(series)),key=lambda i:series[i]['tm']) if timed else []
    values=[s['value'] for s in series]
    first=native[0] if native else None
    if first is None and len(order)>=2 and not re.search(r'wydal|op[oó][zź]|delay|excret|t[eę]tn|[żz]yln|enhanc|post|w\s*/|c\+',series[order[0]]['label'],re.I):
        i=order[0]
        if (i not in late and series[i]['tm']<series[order[1]]['tm']
                and values[i]<=5 and min(values[j] for j in order[1:])>=max(values[i]+1,1.3*values[i])
                and not re.search('arter|venous|portal|nefro|nephro|contrast|kontr',series[i]['label'].lower())):
            first=i
    if first is None or values[first]>5 or values[first]>min(values)+.5:return None,None
    last=late[0] if len(late)==1 else None
    if last is None and not late and len(order)>=3 and first==order[0]:
        i,j=order[-1],order[-2]
        if (180<=series[i]['tm']-series[j]['tm']<=3600 and
                values[j]>=values[first]+1 and
                not re.search('arter|venous|portal|nefro|nephro',series[i]['label'].lower())):
            last=i
    if last is not None and (values[last]<values[first]+.7 or
           (timed and series[last]['tm']<=series[first]['tm'])):last=None
    return first,last


def choose(parent,series,en,auto=True):
    import qt, vtk, tempfile, os
    from vtk.util.numpy_support import numpy_to_vtk
    first,last=suggest(series) if auto else (None,None)
    dlg=qt.QDialog(parent)
    dlg.setWindowTitle('LithoQuant · CT' if en else 'LithoQuant · Wybór faz TK')
    form=qt.QVBoxLayout(dlg)
    def tr(pl,eng):return eng if en else pl
    note=qt.QLabel(tr('Sprawdź obie fazy. Możesz zmienić serię na liście.','Review both phases. Change the series in either list.'))
    if first is None:
        note.text=tr('Brak jednoznacznego wyboru. Wskaż TK bez kontrastu i opcjonalnie fazę wydalniczą.','Uncertain phases. Choose noncontrast CT and optionally an excretory series.')
    elif last is None:
        note.text=tr('Sprawdź TK bez kontrastu. Nie rozpoznano pewnej fazy wydalniczej. Możesz ją wskazać ręcznie.','Check noncontrast CT. No clear excretory series. Select it manually if available.')
    note.setWordWrap(True)
    form.addWidget(note)
    form.addWidget(qt.QLabel(tr('Zaimportowane zostaną tylko wybrane serie.', 'Only selected series will be imported.')))
    spacingHint=qt.QLabel(tr(
        'Jeśli wybierasz obie fazy, zalecamy serie z takim samym odstępem między warstwami i porównywalną liczbą obrazów.',
        'If you select both phases, we recommend series with the same slice spacing and a similar number of images.'))
    spacingHint.setWordWrap(True)
    form.addWidget(spacingHint)
    grid=qt.QGridLayout()
    form.addLayout(grid)
    boxes=[];views=[];details=[]
    for j,title in enumerate([tr('TK bez kontrastu','Noncontrast CT'),tr('Faza wydalnicza','Excretory phase')]):
        grid.addWidget(qt.QLabel('<b>'+title+'</b>'),0,j)
        box=qt.QComboBox()
        box.addItem(tr('Wybierz serię','Choose a series') if not j else tr('Bez fazy wydalniczej','No excretory phase'))
        for s in series:
            t=s['tm']
            clock='—' if t is None else '%02d:%02d:%02d'%(t//3600,t//60%60,t%60)
            box.addItem('#%s  ·  %s  ·  %s  ·  %s mm'%(s['number'],clock,s['n'],s['thick']))
        pos=(first,last)[j]
        box.setCurrentIndex(0 if pos is None else pos+1)
        grid.addWidget(box,1,j);boxes.append(box)
        detail=qt.QLabel();detail.setTextFormat(qt.Qt.PlainText);details.append(detail)
        grid.addWidget(detail,2,j)
        view=qt.QLabel();view.setFixedSize(340,340);view.setAlignment(qt.Qt.AlignCenter)
        view.setStyleSheet('background:#111;color:#ddd')
        views.append(view);grid.addWidget(view,3,j)
    slider=qt.QSlider(qt.Qt.Horizontal)
    slider.setRange(0,14);slider.value=5
    form.addWidget(slider)
    form.addWidget(qt.QLabel(tr('15 przekrojów poglądowych. Obrazy nie są dopasowane przestrzennie.','15 sample slices. Images are not spatially registered.')))
    buttons=qt.QHBoxLayout();form.addLayout(buttons)
    manual=qt.QPushButton('DICOM Database')
    ok=qt.QPushButton(tr('Potwierdzam TK bez kontrastu w HU i wybór faz\nRozpocznij analizę','Confirm phases and noncontrast CT in HU\nStart analysis'))
    ok.setStyleSheet("""
        QPushButton {
            border: 4px solid #159447;
            border-radius: 7px;
            padding: 6px 10px;
            background-color: palette(button);
            color: palette(button-text);
            font-weight: bold;
        }
        QPushButton:enabled:hover { border-color: #12ad50; }
        QPushButton:enabled:focus { border-style: double; }
        QPushButton:enabled:pressed { background-color: #106834; color: white; }
        QPushButton:disabled { border-color: #a4aca8; color: palette(mid); }
    """)
    cancel=qt.QPushButton(tr('Anuluj','Cancel'))
    for b in (cancel,manual,ok):
        buttons.addWidget(b);b.setAutoDefault(False)
    cancel.connect('clicked()',dlg.reject)
    manual.connect('clicked()',lambda:dlg.done(2))
    ok.connect('clicked()',dlg.accept)
    with tempfile.TemporaryDirectory() as tmp:
        def update(*args):
            ok.enabled=False
            for j,box in enumerate(boxes):
                idx=box.currentIndex-1
                views[j].clear();details[j].clear()
                if idx<0:
                    views[j].text=box.currentText
                    continue
                s=series[idx]
                details[j].text=s['label'][:40] or '—'
                a=s['images'][slider.value]
                data=vtk.vtkImageData()
                data.SetDimensions(a.shape[1],a.shape[0],1)
                data.GetPointData().SetScalars(numpy_to_vtk(np.clip(a[::-1]*.4+65,0,255).astype('uint8').ravel(),deep=True))
                path=os.path.join(tmp,'%d_%d.png'%(idx,slider.value))
                writer=vtk.vtkPNGWriter();writer.SetInputData(data);writer.SetFileName(path);writer.Write()
                pix=qt.QPixmap(path)
                if pix.isNull():raise RuntimeError('CT preview')
                views[j].setPixmap(pix.scaled(340,340,qt.Qt.KeepAspectRatio,qt.Qt.SmoothTransformation))
            ok.enabled=boxes[0].currentIndex>0 and boxes[0].currentIndex!=boxes[1].currentIndex
        slider.connect('valueChanged(int)',update)
        for b in boxes:b.connect('currentIndexChanged(int)',update)
        update()
        code=dlg.exec_() if hasattr(dlg,'exec_') else dlg.exec()
        if code!=1:return 'manual' if code==2 else None
        return tuple(series[b.currentIndex-1]['uid'] if b.currentIndex else None for b in boxes)


def manual_series(series,en):
    # The manual DICOM handoff loads a single CT volume picked by the user.
    import qt,slicer
    ids=list(series)
    labels=['#%s · %d · %d' % (series[k][0],len(series[k][1]),i+1) for i,k in enumerate(ids)]
    title='Select one series for DICOM Database' if en else 'Wybierz jedną serię do DICOM Database'
    caption='Series · images · list index' if en else 'Seria · liczba obrazów · pozycja na liście'
    item=qt.QInputDialog.getItem(slicer.util.mainWindow(),title,caption,labels,0,False)
    if isinstance(item,tuple):item=item[0] if item[1] else None
    return (ids[labels.index(item)],None) if item else None
