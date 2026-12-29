"""Research UKM preview and provisional focus review."""
import logging, tempfile, os
import numpy as np
import vtk
from vtk.util.numpy_support import numpy_to_vtk
from scipy import ndimage as nd
from .ukm import coarse,reconstruct,renal_support,filter_ukm

def volume(node):
    import slicer
    if not node or node.GetParentTransformNode() or not node.GetImageData():
        raise ValueError('Check volumes / sprawdź serie i transformacje')
    m=vtk.vtkMatrix4x4()
    node.GetIJKToRASMatrix(m)
    a=slicer.util.arrayFromVolume(node)
    if a.ndim!=3:raise ValueError('3D CT only / tylko TK 3D')
    return a,np.array([[m.GetElement(i,j) for j in range(4)] for i in range(4)])

def check_pair(fixed,moving):
    if not fixed or not moving or fixed.GetID()==moving.GetID():
        raise ValueError('Wybierz dwie różne fazy / Select different phases')
    if moving.IsA('vtkMRMLLabelMapVolumeNode') or not moving.IsA('vtkMRMLScalarVolumeNode'):
        raise ValueError('Wymagany obraz TK / CT volume required')
    f,b=volume(fixed),volume(moving)
    if min(b[0].shape)<2 or np.max(b[0])<240:
        raise ValueError('Sprawdź zakres HU fazy wydalniczej / Check delayed CT HU range')
    if f[0].shape==b[0].shape and np.array_equal(f[0],b[0]):
        raise ValueError('Identyczne obrazy TK / Identical CT images')
    return f,b

def stone_grid(targets,side,origin,shape,labels=None):
    from .review import included
    grid=np.zeros(shape,bool)
    for f in targets:
        if f['side']!=side or not included(f):continue
        ras=(f['points'][:,::-1]@f['v']+f['o'])*[-1.,-1.,1.]
        ijk=np.rint(ras-origin).astype(int)[:,::-1]
        valid=ijk[((ijk>=0)&(ijk<shape)).all(axis=1)]
        grid[tuple(valid.T)]=True
        if labels is not None:
            for k in np.unique(valid[:,0]):
                yx=np.unique(valid[valid[:,0]==k,1:],axis=0)
                # Select a real voxel, even for concave or split cross-sections.
                y,x=yx[np.argmin(((yx-yx.mean(0))**2).sum(1))]
                labels.setdefault(int(k),[]).append((str(f['id']),int(y),int(x)))
    return grid

def tag_positions(items,shape,width,height):
    rows,cols=shape
    scale=width/(3*cols+6)
    left=2
    width=cols*scale
    anchors=[(n,int(width-(x+.5)*scale),int((rows-y-.5)*height/rows)) for n,y,x in items]
    used=[]
    for n,x,y in anchors:
        w=5+9*len(n)
        for radius in range(10,int(width),12):
            choices=[(x+radius,y-9),(x-radius-w,y-9),(x-w//2,y-radius-18),(x-w//2,y+radius),
                     (x+radius,y-radius-18),(x-radius-w,y-radius-18),(x+radius,y+radius),(x-radius-w,y+radius)]
            for a,b in choices:
                if a<left or b<1 or a+w>=width or b+18>=height:continue
                if any(a-5<=xx<=a+w+5 and b-5<=yy<=b+23 for _,xx,yy in anchors):continue
                if any(a<u+v+2 and a+w+2>u and b<t+20 and b+20>t for u,t,v in used):continue
                used.append((a,b,w))
                yield n,x,y,a,b,w
                break
            else:continue
            break

def draw_tags(pix,items,shape):
    import qt
    painter=qt.QPainter(pix)
    try:
        font=qt.QFont()
        font.setPixelSize(12)
        font.setBold(True)
        painter.setFont(font)
        width=855
        height=round(width*shape[0]/(3*shape[1]+6))
        tags=list(tag_positions(items,shape,width,height))
        for n,x,y,a,b,w in tags:
            painter.setPen(qt.QColor('#101010'))
            for dx,dy in ((-1,0),(1,0),(0,1),(0,-1)):
                painter.drawText(a+2+dx,b+13+dy,n)
            painter.setPen(qt.QColor('#ffdc58'))
            painter.drawText(a+2,b+13,n)
    finally:
        painter.end()

def review(a,b,m,side,en,shift,stones,state,readonly=False,labels=None):
    import qt
    dlg=qt.QDialog()
    dlg.windowTitle='UKM | '+side
    form=qt.QVBoxLayout(dlg)
    headers=qt.QHBoxLayout()
    headers.setSpacing(0)
    for title in (('Native CT','Registered delayed CT','Native CT + overlay') if en else
                  ('TK bez kontrastu','Dopasowana faza wydalnicza','TK bez kontrastu + obrysy')):
        header=qt.QLabel(title)
        header.setFixedWidth(285)
        header.setAlignment(qt.Qt.AlignCenter)
        headers.addWidget(header)
    form.addLayout(headers)
    form.addWidget(qt.QLabel(('Cyan – collecting system   |   Orange – included stones' if en else
        'Turkus – obrys UKM   |   Pomarańczowy – wliczone złogi')))
    image=qt.QLabel()
    form.addWidget(image)
    slider=qt.QSlider(qt.Qt.Horizontal)
    slider.setRange(0,len(m)-1)
    form.addWidget(slider)
    label=qt.QLabel()
    form.addWidget(label)
    if not readonly:
        form.addWidget(qt.QLabel('Check the collecting system overlay against the CT images.' if en else
                                'Sprawdź dopasowanie obrysu UKM do obrazów TK.'))
    button=qt.QPushButton(('Close' if en else 'Zamknij') if readonly else ('Continue' if en else 'Kontynuuj'))
    button.setDefault(True)
    button.connect('clicked()',dlg.accept)
    form.addWidget(button)
    with tempfile.TemporaryDirectory() as tmp:
        path=os.path.join(tmp,'slice.png')
        def render(k):
            def rgb(v):
                g=np.clip(v[k]*.32+61,0,255).astype('uint8')
                return np.repeat(g[:,:,None],3,axis=2)
            native=rgb(a)
            delayed=rgb(b)
            overlay=native.copy()
            edge=m[k]^nd.binary_erosion(m[k])
            overlay[edge]=[0,240,255]
            overlay[stones[k]]=[255,85,0]
            sep=np.zeros((len(edge),3,3),'uint8')
            pixels=np.hstack([native[:,::-1],sep,delayed[:,::-1],sep,overlay[:,::-1]])
            data=vtk.vtkImageData()
            data.SetDimensions(pixels.shape[1],pixels.shape[0],1)
            data.GetPointData().SetScalars(numpy_to_vtk(pixels.copy().reshape(-1,3),deep=True))
            writer=vtk.vtkPNGWriter()
            writer.SetInputData(data)
            writer.SetFileName(path)
            writer.Write()
            reader=qt.QImageReader()
            reader.setFileName(path)
            pic=reader.read()
            if pic.isNull():raise ValueError('PNG')
            pix=qt.QPixmap.fromImage(pic).scaledToWidth(855)
            items=(labels or {}).get(k,[])
            if items:draw_tags(pix,items,edge.shape)
            image.setPixmap(pix)
            state['slice']=k
            label.text='%d / %d    Δ RAS [mm]   %.1f   %.1f   %.1f'%((k+1,len(m))+tuple(shift))
        k=state.get('slice',int(np.argmax((stones if stones.any() else m).sum((1,2)))))
        slider.setValue(k)
        render(k)
        slider.connect('valueChanged(int)',render)
        if hasattr(dlg,"exec_"):dlg.exec_()
        else:dlg.exec()

class Panel:
    def __init__(self,scene,form):
        import qt,slicer,ctk
        self.scene=scene
        self.models={}
        self.box=ctk.ctkCollapsibleButton()
        form.addRow(self.box)
        self.box.collapsed=True
        layout=qt.QFormLayout(self.box)
        self.load=qt.QPushButton()
        layout.addRow(self.load)
        self.load.connect('clicked()',lambda:scene.w.browser.open(True))
        self.node=slicer.qMRMLNodeComboBox()
        self.node.nodeTypes=['vtkMRMLScalarVolumeNode']
        self.node.noneEnabled=True
        self.node.addEnabled=False
        self.node.removeEnabled=False
        self.node.selectNodeUponCreation=False
        self.node.setMRMLScene(slicer.mrmlScene)
        self.node.setCurrentNode(None)
        self.node.setParent(self.box)
        self.node.hide()
        self.label=qt.QLabel()
        self.label.setTextFormat(qt.Qt.PlainText)
        self.label.wordWrap=True
        layout.addRow(self.label)
        self.views={}
        self.buttons={}
        for key in ('right','left'):
            btn=qt.QPushButton()
            btn.connect('clicked()',lambda k=key:self.reopen(k))
            layout.addRow(btn)
            btn.hide()
            self.buttons[key]=btn
        self.filterBox=qt.QCheckBox()
        self.filterBox.checked=True
        layout.addRow(self.filterBox)
        self.filterBox.connect('toggled(bool)',self.toggleFilter)
        self.show=qt.QCheckBox()
        self.show.checked=True
        layout.addRow(self.show)
        self.alpha=qt.QSlider(qt.Qt.Horizontal)
        self.alpha.setRange(0,100)
        self.alpha.setValue(45)
        self.trans=qt.QLabel()
        layout.addRow(self.trans,self.alpha)
        self.msg=qt.QLabel()
        self.msg.wordWrap=True
        layout.addRow(self.msg)
        self.node.connect('currentNodeChanged(vtkMRMLNode*)',self.changed)
        self.show.connect('toggled(bool)',lambda *_:scene.sync())
        self.alpha.connect('valueChanged(int)',lambda *_:scene.sync())

    def language(self,en):
        self.en=en
        self.buttons['right'].text='Review slices – right' if en else 'Przekroje UKM – prawa nerka'
        self.buttons['left'].text='Review slices – left' if en else 'Przekroje UKM – lewa nerka' 
        self.load.text='Select delayed CT — DICOM Database' if en else 'Wybierz fazę opóźnioną — DICOM Database'
        self.box.text='Collecting system • experimental' if en else 'Rekonstrukcja UKM • eksperymentalna'
        self.selectionLabel()
        self.filterBox.text='Hold foci >2 mm from mask for review' if en else 'Pomiń do weryfikacji ogniska >2 mm od maski UKM'
        self.filterBox.setToolTip('Experimental. Disable if contrast filling or registration is incomplete.' if en else 'Eksperymentalne. Wyłącz przy niepełnym zakontrastowaniu lub błędnym dopasowaniu faz.')
        self.show.text='Show collecting system' if en else 'Pokaż UKM'
        self.trans.text='Transparency' if en else 'Przezroczystość UKM'

    def toggleFilter(self,on):
        import slicer
        try:
            if on and self.views and self.signature()!=self.stamp:
                raise ValueError('Repeat registration / powtórz dopasowanie')
            self.scene.w.updateUKM(self.views if on else {})
        except Exception as exc:
            old=self.filterBox.blockSignals(True)
            self.filterBox.checked=not on
            self.filterBox.blockSignals(old)
            slicer.util.warningDisplay('UKM: '+str(exc))
        self.scene.sync()

    def selectionLabel(self):
        node=self.node.currentNode()
        self.label.text=node.GetName() if node else '—'

    def question(self):
        import qt,slicer
        dlg=qt.QDialog(slicer.util.mainWindow())
        dlg.windowTitle='LithoQuant • UKM'
        layout=qt.QVBoxLayout(dlg)
        layout.addWidget(qt.QLabel('<b>'+('Would you like to load the delayed phase?' if self.en else
            'Czy chcesz wczytać fazę opóźnioną?')+'</b>'))
        note=qt.QLabel('Select only the delayed CT from the same patient and exam. Click Load to start registration.' if self.en else
            'Wybierz fazę wydalniczą tego samego pacjenta i badania. Kliknij Load, aby uruchomić dopasowanie.')
        note.wordWrap=True
        note.setMinimumWidth(365)
        layout.addWidget(note)
        row=qt.QHBoxLayout()
        layout.addLayout(row)
        yes=qt.QPushButton('Yes' if self.en else 'Tak')
        no=qt.QPushButton('No' if self.en else 'Nie')
        row.addWidget(yes)
        row.addWidget(no)
        no.setDefault(True)
        no.setFocus()
        yes.connect('clicked()',dlg.accept)
        no.connect('clicked()',dlg.reject)
        return bool(dlg.exec_() if hasattr(dlg,'exec_') else dlg.exec())

    def offer(self,fixed,report):
        w=self.scene.w
        if report is not None and self.scene.active and self.question() and w.report is report:
            w.browser.open(True)

    def preview(self,moving):
        import slicer
        sc=self.scene
        self.node.setCurrentNode(moving)
        if not self.node.currentNode() or self.node.currentNode().GetID()!=moving.GetID():
            raise ValueError('Błąd wyboru serii / Series selection failed')
        sc.panel.collapsed=False
        self.box.collapsed=False
        if sc.mode.currentIndex not in (0,1):sc.mode.setCurrentIndex(0)
        self.build()
        if not self.models and self.msg.text:slicer.util.warningDisplay(self.msg.text)

    def reopen(self,key):
        import slicer
        try:
            if key not in self.views:return
            if self.signature()!=self.stamp:
                self.clear()
                self.scene.w.updateUKM({})
                self.scene.sync()
                raise ValueError('Repeat registration / powtórz dopasowanie')
            self.inspect(key,self.views[key],True)
        except Exception as exc:
            logging.exception('UKM review')
            slicer.util.warningDisplay(str(exc))

    def inspect(self,key,data,readonly=False):
        a,d,mask,origin,shift,state=data
        pl='Prawa' if key=='right' else 'Lewa'
        labels={}
        stones=stone_grid(self.scene.w.targets,pl,origin,mask.shape,labels)
        return review(a,d,mask,key if self.en else pl,self.en,shift,stones,state,readonly,labels)

    def clear(self):
        self.views.clear()
        for btn in self.buttons.values():btn.hide()
        self.models.clear()
        self.msg.text=''

    def changed(self,*args):
        self.selectionLabel()
        self.clear()
        try:self.scene.w.updateUKM({})
        except Exception as exc:
            self.msg.text='UKM – CSV: '+str(exc)
        self.scene.sync()

    def signature(self):
        import slicer
        def stamp(n):
            if not n or n.GetParentTransformNode() or not n.GetImageData():return None
            return n.GetID(),n.GetImageData().GetMTime(),tuple(volume(n)[1].ravel())
        return stamp(slicer.mrmlScene.GetNodeByID(self.scene.w.volumeId)),stamp(self.node.currentNode())

    def actors(self,sides):
        if not self.models:return []
        if self.signature()!=self.stamp:
            self.clear()
            self.scene.w.updateUKM({})
            self.msg.text='Repeat registration / powtórz dopasowanie'
            return []
        if not self.show.checked:return []
        result=[]
        for side in sides:
            if side in self.models:
                actor=self.models[side]
                actor.GetProperty().SetOpacity(1-self.alpha.value/100.)
                result.append(actor)
        return result

    def build(self):
        import slicer
        from .scene3d import names,organ,surface,organ_grid
        from .activity import compute
        sc=self.scene
        if sc.w.running or sc.w.draft is not None:return
        self.clear()
        try:
            sc.w.updateUKM({})
            sc.sync()
            fixed=slicer.mrmlScene.GetNodeByID(sc.w.volumeId)
            moving=self.node.currentNode()
            if not fixed or not moving or fixed.GetID()==moving.GetID():
                raise ValueError('Select a different phase / wybierz inną fazę')
            if not sc.an or sc.an.GetParentTransformNode():raise ValueError('Anatomy / anatomia')
            f,b=check_pair(fixed,moving)
            self.stamp=self.signature()
            ids=names(sc.an)
            notes=[]
            for side,pl in [('right','Prawa'),('left','Lewa')]:
                name=side if self.en else pl
                try:
                    if sc.w.browser.activity:sc.w.browser.activity.stage(side)
                    key='kidney_'+side
                    if key not in ids:raise ValueError('No mask / brak maski')
                    kidney=sc.cache.get(key) or organ(sc.an,ids[key])
                    center=np.array(kidney.GetBounds()).reshape(3,2).mean(1)
                    mid=(f[1]@np.r_[np.array(f[0].shape[::-1])/2,1])[:3]
                    mid[2]=center[2]
                    self.msg.text=name+' …'
                    self.msg.repaint()
                    off=compute(coarse,f,b,mid)
                    mask,origin,p,a,d,_,_=compute(reconstruct,f,b,center,240,off)
                    support=renal_support(organ_grid(sc.an,ids[key]),origin,mask.shape)
                    raw_count=int(mask.sum())
                    mask=filter_ukm(mask,a,support)
                    logging.info("UKM %s: %d -> %d voxels", side,raw_count,int(mask.sum()))
                    data=(a,d,mask,origin,p[:3]+off,{})
                    actor=surface(mask,np.eye(3),origin,True)
                    actor.PickableOff()
                    actor.GetProperty().SetColor(.05,.75,1)
                    self.models[side]=actor
                    self.views[side]=data
                    self.buttons[side].show()
                    notes.append(name+(' – preview' if self.en else ' – podgląd'))
                except Exception as exc:
                    logging.exception('UKM')
                    notes.append(name+' – '+str(exc))
            if sc.w.browser.activity:sc.w.browser.activity.close()
            for side,data in list(self.views.items()):
                try:
                    self.inspect(side,data)
                except Exception as exc:
                    logging.exception('UKM review')
                    self.models.pop(side,None)
                    self.views.pop(side,None)
                    self.buttons[side].hide()
                    notes.append(side+' – '+str(exc))
            if self.signature()!=self.stamp:raise ValueError('Repeat registration / powtórz dopasowanie')
            if self.filterBox.checked:
                sc.w.updateUKM(self.views)
            self.msg.text=' | '.join(notes)+(' • Research only' if self.en else ' • Tylko do badań')
            self.show.checked=True
        except Exception as exc:
            self.msg.text=str(exc)
            slicer.util.warningDisplay('UKM: '+str(exc))
        finally:
            sc.sync()
