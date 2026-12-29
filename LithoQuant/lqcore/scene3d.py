"""Transient RAS surfaces, independent of MRML label visibility and measurement."""
import re, logging
import numpy as np
import vtk
from vtk.util.numpy_support import numpy_to_vtk, vtk_to_numpy

def surface(mask,axes,origin,smooth=False):
    data=np.pad(mask.astype('uint8'),1)
    image=vtk.vtkImageData()
    image.SetDimensions(*data.shape[::-1])
    image.GetPointData().SetScalars(numpy_to_vtk(data.ravel(),deep=True))
    mc=vtk.vtkFlyingEdges3D()
    mc.SetInputData(image)
    mc.SetValue(0,.5)
    mc.ComputeNormalsOff()
    matrix=vtk.vtkMatrix4x4()
    for i in range(3):
        for j in range(3):matrix.SetElement(i,j,axes[j,i])
        matrix.SetElement(i,3,origin[i]-axes[:,i].sum())
    tr=vtk.vtkTransform()
    tr.SetMatrix(matrix)
    filt=vtk.vtkTransformPolyDataFilter()
    filt.SetTransform(tr)
    filt.SetInputConnection(mc.GetOutputPort())
    if smooth:
        # Display mesh only, in physical coordinates. Never resample a labelmap.
        sinc=vtk.vtkWindowedSincPolyDataFilter()
        sinc.SetInputConnection(filt.GetOutputPort())
        sinc.SetNumberOfIterations(20)
        sinc.SetPassBand(.08)
        sinc.BoundarySmoothingOff()
        sinc.FeatureEdgeSmoothingOff()
        sinc.NonManifoldSmoothingOn()
        sinc.NormalizeCoordinatesOn()
        filt=sinc
    normals=vtk.vtkPolyDataNormals()
    normals.SetInputConnection(filt.GetOutputPort())
    normals.SplittingOff()
    normals.AutoOrientNormalsOn()
    normals.Update()
    if not normals.GetOutput().GetNumberOfPoints():raise ValueError('Empty mesh')
    mapper=vtk.vtkPolyDataMapper()
    mapper.SetInputData(normals.GetOutput())
    mapper.ScalarVisibilityOff()
    actor=vtk.vtkActor()
    actor.SetMapper(mapper)
    actor.GetProperty().SetAmbient(.29)
    actor.GetProperty().SetDiffuse(.71)
    return actor

def stone(f):
    pts=f['points']
    low=pts.min(0)
    rel=pts-low
    mask=np.zeros(rel.max(0)+1,'uint8')
    mask[tuple(rel.T)]=1
    flip=np.array([-1.,-1.,1.])
    return surface(mask,f['v']*flip,(low[::-1]@f['v']+f['o'])*flip)

def organ_grid(node,sid):
    import slicer
    img=slicer.vtkOrientedImageData()
    node.GetBinaryLabelmapRepresentation(sid,img)
    if not img.GetNumberOfPoints():raise ValueError(sid)
    mat=vtk.vtkMatrix4x4()
    img.GetImageToWorldMatrix(mat)
    m=np.array([[mat.GetElement(i,j) for j in range(4)] for i in range(3)])
    a=vtk_to_numpy(img.GetPointData().GetScalars()).reshape(img.GetDimensions()[::-1])
    start=np.array(img.GetExtent()[::2])
    from scipy.ndimage import find_objects
    box=find_objects(a>0,max_label=1)[0]
    if box is None:raise ValueError(sid)
    start+=np.array([b.start for b in box][::-1])
    affine=np.eye(4)
    affine[:3,:3]=m[:,:3]
    affine[:3,3]=m[:,:3]@start+m[:,3]
    return a[box]>0,affine

def organ(node,sid):
    mask,affine=organ_grid(node,sid)
    return surface(mask,affine[:3,:3].T,affine[:3,3],smooth=True)

def names(node):
    seg=node.GetSegmentation()
    out={}
    for i in range(seg.GetNumberOfSegments()):
        sid=seg.GetNthSegmentID(i)
        for raw in [sid,seg.GetSegment(sid).GetName()]:
            k=re.sub('[^a-z0-9]+','_',raw.lower()).strip('_')
            out[{'left_kidney':'kidney_left','right_kidney':'kidney_right'}.get(k,k)]=sid
    return out

def parts(sides,mode):
    if mode==2:return
    for side in sides:
        yield 'kidney_'+side,(.59,.09,.19),.2
        if mode==1:
            for n in (11,12):yield 'rib_'+side+'_'+str(n),(1,.96,.83),.6
            yield 'lung_lower_lobe_'+side,(.49,.81,1),.2
            if side=='right':yield 'liver',(.62,.32,.16),.3
            else:yield 'spleen',(.64,.34,.86),.3
    if mode==1:
        yield 'colon',(.18,.76,.35),.6
        for n in ('t11','t12','l1','l2','l3','l4','l5'):
            yield 'vertebrae_'+n,(.93,.89,.76),.4

LAYERS=[
    ('kidney','Nerki','Kidneys'),('stones','Kamienie','Stones'),
    ('rib','Żebra XI–XII','Ribs XI–XII'),('vertebrae','Kręgosłup','Spine'),
    ('colon','Okrężnica','Colon'),('lung','Płaty dolne płuc','Lower lung lobes'),
    ('liver','Wątroba','Liver'),('spleen','Śledziona','Spleen')]

def table_pose(flank,supine):
    """RAS camera offset and screen up. Keep superior horizontal, no reflection."""
    sign=1. if flank=='right' else -1.
    if not supine:
        return np.array([0.,-1.,0.]),np.array([-sign,0.,0.])
    t=np.deg2rad(20.)
    return (np.array([sign*np.cos(t),-np.sin(t),0.]),
            np.array([sign*np.sin(t),np.cos(t),0.]))

class Scene:
    def __init__(self,w,form):
        import qt,slicer,ctk
        self.w=w
        self.an=None
        self.ren=None
        self.actors=[]
        self.obs=None
        self.numbers={}
        self.numberObserver=None
        self.active=True
        self.cache={}
        self.stones={}
        self.last=None
        self.timer=qt.QTimer()
        self.timer.setInterval(25)
        self.timer.connect('timeout()',self.release)
        self.panel=ctk.ctkCollapsibleButton()
        form.addRow(self.panel)
        layout=qt.QFormLayout(self.panel)
        self.mode=qt.QComboBox()
        self.side=qt.QComboBox()
        self.alpha=qt.QSlider(qt.Qt.Horizontal)
        self.alpha.setRange(0,100)
        self.alpha.setValue(80)
        self.labels=[]
        for ctrl,n in [(self.mode,3),(self.side,4),(self.alpha,0)]:
            for i in range(n):ctrl.addItem('-')
            label=qt.QLabel()
            layout.addRow(label,ctrl)
            self.labels.append(label)
        self.position=qt.QComboBox()
        self.position.addItem('-')
        self.position.addItem('-')
        self.positionLabel=qt.QLabel()
        layout.addRow(self.positionLabel,self.position)
        from .ukm_panel import Panel
        self.ukm=Panel(self,layout)
        self.layers=qt.QWidget()
        grid=qt.QGridLayout(self.layers)
        grid.setContentsMargins(0,0,0,0)
        self.checks={}
        for i,(key,_,_) in enumerate(LAYERS):
            box=qt.QCheckBox()
            box.checked=True
            grid.addWidget(box,i//2,i%2)
            self.checks[key]=box
            box.connect('toggled(bool)',lambda *_:self.sync())
        layout.addRow(self.layers)
        row=qt.QHBoxLayout()
        self.back=qt.QPushButton()
        self.reset=qt.QPushButton()
        row.addWidget(self.back)
        row.addWidget(self.reset)
        layout.addRow(row)
        self.expand=qt.QPushButton()
        layout.addRow(self.expand)
        self.expand.connect('clicked()',self.toggleLayout)
        self.status=qt.QLabel()
        self.status.wordWrap=True
        layout.addRow(self.status)
        self.localize()
        self.panel.hide()
        for ctrl in [self.mode,self.side,self.position]:
            ctrl.connect('currentIndexChanged(int)',lambda *_:self.sync(True))
        self.alpha.connect('valueChanged(int)',lambda *_:self.sync())
        self.back.connect('clicked()',lambda:self.sync(True,True))
        self.reset.connect('clicked()',lambda:self.sync(True))
        slicer.app.layoutManager().connect('layoutChanged(int)',self.layout)
        self.tag=slicer.mrmlScene.AddObserver(slicer.mrmlScene.StartCloseEvent,self.clear)

    def localize(self):
        from .language import english as en
        self.en=en
        self.ukm.language(en)
        for key,pl,eng in LAYERS:self.checks[key].text=eng if en else pl
        self.updateControls()
        self.panel.text='3D view' if en else 'Wizualizacja 3D'
        for l,t in zip(self.labels,['Mode','Side','Kidney transparency'] if en else ['Tryb','Strona','Przezroczystość nerki']):l.text=t
        for i,t in enumerate(['RIRS','PCNL','Stones only' if en else 'Tylko kamienie']):self.mode.setItemText(i,t)
        for i,t in enumerate(['Automatic','Right','Left','Both'] if en else ['Automatycznie','Prawa','Lewa','Obie']):self.side.setItemText(i,t)
        self.positionLabel.text='PCNL view' if en else 'Widok PCNL'
        self.position.setItemText(0,'Supine – Galdakao-Valdivia')
        self.position.setItemText(1,'Prone – posterior' if en else 'Prone – od tyłu')
        self.position.toolTip=('Supine: flank view, 20° posterior to lateral. Camera only. No organ displacement.'
                               if en else 'Supine: widok od boku, 20° ku tyłowi. Zmiana kamery bez symulacji przesunięcia narządów.')
        self.back.text='Posterior' if en else 'Widok od tyłu'
        self.reset.text='Reset view' if en else 'Resetuj widok'
        self.sync()

    def expanded(self):
        import slicer
        return slicer.app.layoutManager().layout==slicer.vtkMRMLLayoutNode.SlicerLayoutOneUp3DView

    def toggleLayout(self):
        import slicer
        layouts=slicer.vtkMRMLLayoutNode
        slicer.app.layoutManager().setLayout(layouts.SlicerLayoutFourUpView if self.expanded()
                                            else layouts.SlicerLayoutOneUp3DView)

    def updateControls(self):
        mode=self.mode.currentIndex
        self.ukm.box.setVisible(mode in (0,1))
        self.layers.setVisible(mode==1)
        self.positionLabel.setVisible(mode==1)
        self.position.setVisible(mode==1)
        self.back.setVisible(mode!=1)
        self.alpha.enabled=mode==0 or (mode==1 and self.checks['kidney'].checked)
        large=self.expanded()
        self.expand.enabled=True
        self.expand.text=(('Back to four views' if self.en else 'Wróć do 4 widoków') if large
                          else ('Enlarge 3D' if self.en else 'Powiększ 3D'))

    def layout(self,*args):
        self.updateControls()
        self.detach()
        if self.an:
            import qt
            qt.QTimer.singleShot(0,self.sync)

    def updateNumbers(self,ren,event=None):
        width,height=ren.GetSize()
        boxes=[]
        scale=max(1.,min(2.,height/500.))
        size=round(16*scale)
        for text,actor in self.numbers.values():
            text.VisibilityOff()
            if not actor.GetVisibility() or not width or not height:continue
            def project(x,y,z):
                ren.SetWorldPoint(x,y,z,1.)
                ren.WorldToDisplay()
                return ren.GetDisplayPoint()
            x,y,z=project(*actor.GetCenter())
            if not (0<=x<width and 0<=y<height and 0<=z<=1):continue
            b=actor.GetBounds()
            corners=[project(i,j,k) for i in b[:2] for j in b[2:4] for k in b[4:]]
            xx,yy,_=zip(*corners)
            bounds=(min(xx),min(yy),max(xx),max(yy))
            boxes.append((text,x,y,bounds))
        occupied=[item[3] for item in boxes]
        for text,x,y,(l,b,r,t) in boxes:
            prop=text.GetTextProperty()
            if prop.GetFontSize()!=size:prop.SetFontSize(size)
            w=int(size*.68*len(text.GetInput()))+4
            h=size+4
            for gap in (4,4+h,4+2*h):
                choices=[(r+gap,y-h/2),(l-gap-w,y-h/2),(x-w/2,t+gap),(x-w/2,b-gap-h),
                         (r+gap,t+gap),(l-gap-w,t+gap),(r+gap,b-gap-h),(l-gap-w,b-gap-h)]
                for u,v in choices:
                    if u<2 or v<2 or u+w>=width or v+h>=height:continue
                    if any(u<right+2 and u+w>left-2 and v<top+2 and v+h>bottom-2
                           for left,bottom,right,top in occupied):continue
                    occupied.append((u,v,u+w,v+h))
                    text.SetDisplayPosition(round(u),round(v))
                    text.VisibilityOn()
                    break
                if text.GetVisibility():break

    def syncNumbers(self):
        for key in list(self.numbers):
            if key not in self.stones:
                self.ren.RemoveActor2D(self.numbers.pop(key)[0])
        for key,(_,actor,i) in self.stones.items():
            if key not in self.numbers:
                text=vtk.vtkTextActor()
                text.PickableOff()
                text.UseBoundsOff()
                text.SetTextScaleModeToNone()
                prop=text.GetTextProperty()
                prop.SetColor(1.,.86,.345)
                prop.BoldOn()
                prop.ShadowOn()
                prop.SetShadowOffset(1,-1)
                self.numbers[key]=(text,actor)
                self.ren.AddActor2D(text)
            self.numbers[key][0].SetInput(str(self.w.targets[i]['id']))
        self.updateNumbers(self.ren)

    def detach(self):
        self.timer.stop()
        if self.obs:
            self.iren.RemoveObserver(self.obs)
            self.obs=None
        if self.ren:
            if self.numberObserver is not None:
                self.ren.RemoveObserver(self.numberObserver)
                self.numberObserver=None
            for text,_ in self.numbers.values():self.ren.RemoveActor2D(text)
            self.numbers.clear()
            for a in self.actors:self.ren.RemoveActor(a)
            if self.ren.GetRenderWindow():self.ren.GetRenderWindow().Modified()
            try:
                import slicer
                widget=slicer.app.layoutManager().threeDWidget(0)
                if widget:widget.threeDView().scheduleRender()
            except Exception:pass
        self.actors=[]
        self.ren=None
        self.last=None

    def clear(self,*args):
        self.detach()
        self.an=None
        self.ukm.clear()
        self.cache.clear()
        self.stones.clear()
        self.panel.hide()

    def cleanup(self):
        import slicer
        self.clear()
        slicer.mrmlScene.RemoveObserver(self.tag)
        slicer.app.layoutManager().disconnect('layoutChanged(int)',self.layout)

    def begin(self,an):
        self.an=an
        self.panel.show()
        self.sync(True)

    def sync(self,reset=False,back=False):
        self.updateControls()
        if not self.an or not self.active:return
        try:self.draw(reset,back)
        except Exception as exc:
            logging.exception('LithoQuant 3D')
            self.detach()
            self.status.text='3D: '+str(exc)

    def draw(self,reset,back):
        import slicer
        from .review import included,pending
        w=self.w
        mode=self.mode.currentIndex
        lm=slicer.app.layoutManager()
        count=lm.threeDViewCount
        if callable(count):count=count()
        if not count:
            self.detach()
            self.status.text=''
            return
        vol=slicer.mrmlScene.GetNodeByID(w.volumeId)
        if not vol or not self.an.GetScene() or vol.GetParentTransformNode() or self.an.GetParentTransformNode():
            raise ValueError('Check CT / anatomy geometry')
        view=lm.threeDWidget(0).threeDView()
        win=view.renderWindow()
        ren=win.GetRenderers().GetFirstRenderer()
        if ren!=self.ren:
            self.detach()
            self.ren=ren
            self.numberObserver=ren.AddObserver("StartEvent",self.updateNumbers)
            self.iren=win.GetInteractor()
            self.obs=self.iren.AddObserver('LeftButtonPressEvent',self.press,1.0)
        idx=w.focusList.currentRow
        focus=w.targets[idx] if 0<=idx<len(w.targets) else None
        side=lambda f:'right' if f['side']=='Prawa' else 'left'
        both=('right','left')
        browse={'Prawa':('right',),'Lewa':('left',)}.get(w.kidneySide,both)
        sides=((side(focus),) if focus else browse,('right',),('left',),both)[self.side.currentIndex]
        supine=mode==1 and self.position.currentIndex==0
        flank=(sides[0] if len(sides)==1 else side(focus) if focus else None) if mode==1 else None
        preset=(sides,mode,supine,flank)
        ids=names(self.an)
        visible=[]
        main=[]
        missing=[]
        shown=lambda group:mode!=1 or self.checks[group].checked
        for k,rgb,opacity in parts(sides,mode):
            enabled=shown(k.split('_')[0])
            # Keep kidney bounds for a stable camera even with hidden kidneys.
            if not enabled and not k.startswith('kidney'):continue
            if k not in ids:
                missing.append(k)
                continue
            if k not in self.cache:
                try:self.cache[k]=organ(self.an,ids[k])
                except Exception:
                    logging.exception(k)
                    missing.append(k)
                    continue
            a=self.cache[k]
            if k.startswith('kidney'):
                main.append(a)
                opacity=1-self.alpha.value/100.
            if not enabled:continue
            a.PickableOff()
            a.GetProperty().SetOpacity(opacity)
            a.GetProperty().SetColor(*rgb)
            visible.append(a)
        new={}
        total=0
        for i,f in enumerate(w.targets):
            if side(f) not in sides or not (included(f) or pending(f)) or not len(f['points']):continue
            total+=int(included(f))
            if not shown('stones'):continue
            key=id(f['points'])
            entry=self.stones.get(key)
            a=entry[1] if entry and entry[0] is f['points'] else stone(f)
            new[key]=(f['points'],a,i)
            a.GetProperty().SetColor(*((1,.08,.07) if i==idx else (1,.45,.04) if pending(f) else (1,.96,.02)))
            visible.append(a)
            main.append(a)
        if mode in (0,1):visible.extend(self.ukm.actors(sides))
        self.stones=new
        for a in self.actors:
            if a not in visible:ren.RemoveActor(a)
        for a in visible:
            if a not in self.actors:ren.AddActor(a)
        self.actors=visible
        if not main:main=visible
        if main and (reset or self.last!=preset):
            b=np.array([a.GetBounds() for a in main])
            lo=b[:,::2].min(0)
            hi=b[:,1::2].max(0)
            mid=(hi+lo)/2
            half=np.maximum((hi-lo)/2,8)+(25 if mode==1 else 2)
            cam=ren.GetActiveCamera()
            cam.SetFocalPoint(*mid)
            offset=np.array([0.,-1. if back or mode==1 else 1.,0.])
            up=np.array([0.,0.,1.])
            if flank:
                offset,up=table_pose(flank,supine)
            cam.SetPosition(*(mid+500*offset))
            cam.SetViewUp(*up)
            cam.OrthogonalizeViewUp()
            ren.ResetCamera(*np.column_stack((mid-half,mid+half)).ravel())
        self.last=preset if main else None
        if visible:ren.ResetCameraClippingRange()
        self.syncNumbers()
        view.scheduleRender()
        msg=('Included foci: ' if self.en else 'Wliczone ogniska: ')+str(total)
        waiting=sum(pending(f) for f in w.targets if side(f) in sides)
        if waiting:msg+=(" · Review: " if self.en else " · Do sprawdzenia: ")+str(waiting)
        if not shown('stones'):msg+=(' · Stones hidden' if self.en else ' · Kamienie ukryte')
        if mode==1 and not flank:
            msg+=(' · Posterior, head up. Select a side or focus for table view.' if self.en else
                  ' · Widok od tyłu, głowa u góry. Wybierz stronę lub ognisko dla widoku ze stołu.')
        if mode==1:msg+=(' · Orientation only. Verify on CT.' if self.en else ' · Widok orientacyjny. Zweryfikuj w TK.')
        if missing:msg+=('  Missing: ' if self.en else '  Brak: ')+', '.join(missing)
        self.status.text=msg

    def press(self,obj,event):
        import qt
        if self.w.draft is not None or self.w.running or not self.stones:return
        self.start=qt.QCursor.pos()
        self.xy=obj.GetEventPosition()
        self.timer.start()

    def release(self):
        import qt
        if (qt.QCursor.pos()-self.start).manhattanLength()>4:
            self.timer.stop()
            return
        buttons=qt.QApplication.mouseButtons
        if callable(buttons):buttons=buttons()
        if int(buttons) & int(qt.Qt.LeftButton):return
        self.timer.stop()
        if not self.ren or self.w.draft is not None or self.w.running:return
        picker=vtk.vtkCellPicker()
        picker.PickFromListOn()
        picker.SetTolerance(.001)
        for _,a,_ in self.stones.values():picker.AddPickList(a)
        if not picker.Pick(*self.xy,0,self.ren):return
        for _,a,i in self.stones.values():
            if picker.GetActor()==a:
                if self.w.zoom.currentIndex==3:self.w.zoom.setCurrentIndex(0)
                if self.w.focusList.currentRow==i:self.w.onJump()
                else:self.w.focusList.setCurrentRow(i)
                return
