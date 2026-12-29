"""LithoQuant: Automated Kidney Stone Volumetry and Attenuation Analysis."""
import datetime, time
import re
import sys
import tempfile
from pathlib import Path
import ctk
import qt
import slicer
from slicer.ScriptedLoadableModule import ScriptedLoadableModule, ScriptedLoadableModuleLogic, ScriptedLoadableModuleWidget

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
import inspect, json, csv
from lqcore import language as lang

def launchEnabled():
    return str(qt.QSettings().value('LithoQuant/AutoOpen','0')).lower() in ('true','1')

def openOnStartup():
    if slicer.util.mainWindow() and launchEnabled():
        qt.QTimer.singleShot(0,lambda:slicer.util.selectModule('LithoQuant'))

class LithoQuant(ScriptedLoadableModule):
    def __init__(self,parent):
        super().__init__(parent)
        slicer.app.connect('startupCompleted()',openOnStartup)
        parent.title = 'LithoQuant'
        parent.icon = qt.QIcon(str(HERE / 'Resources' / 'Icons' / 'LithoQuant.png'))
        parent.categories = ['Urology']
        parent.dependencies = []
        parent.contributors = ['Piotr Bryniarski, MD, PhD']
        parent.helpText = ('Research module for non-contrast CT. Measure and review renal stones.' if str(qt.QSettings().value('LithoQuant/Language','en'))=='en' else 'Pomiar badawczy obu nerek z TK bez kontrastu i pełnej anatomii TotalSegmentator. '
                           'auto i ręczna korekta złogów.')
        parent.acknowledgementText = '3D Slicer, TotalSegmentator, NumPy, SciPy.'

class LithoQuantLogic(ScriptedLoadableModuleLogic):
    def segment(self,vol,case,mode="fast",force_cpu=False,pulse=None):
        if mode not in ("normal","fast","faster"):
            raise ValueError("Nieznany tryb segmentacji.")
        try:
            from TotalSegmentator import TotalSegmentatorLogic
            ts=TotalSegmentatorLogic()
        except ImportError as exc:
            raise RuntimeError("Zainstaluj i uruchom TotalSegmentator (total) lub wybierz gotową anatomię.") from exc
        # Forward activity only; do not expose paths or patient metadata from logs.
        if pulse and hasattr(ts,"logCallback") and getattr(ts,"logCallback") is None:
            ts.logCallback=pulse
        sig=inspect.signature(ts.process)
        params=sig.parameters
        names=list(params)
        opts={}
        if "interactive" in params: opts["interactive"]=False
        if "sequenceBrowserNode" in params: opts["sequenceBrowserNode"]=None
        if "subset" in params: opts["subset"]=None
        # Both published Slicer interfaces use volume and segmentation first.
        def arguments(node):
            args=[vol,node]
            kw=opts.copy()
            quality="quality" if "quality" in params else "qualityMode" if "qualityMode" in params else None
            supported=getattr(ts,"getSupportedQualityModesForTask",None)
            if callable(supported) and mode not in supported("total"):
                raise ValueError("Tryb "+mode+" niedostępny dla total. Wybierz inny tryb.")
            if quality or "fast" in params:
                if quality:
                    kw[quality]=mode
                else:
                    if mode=="faster":
                        raise ValueError("Starszy TotalSegmentator nie obsługuje Faster. Wybierz Fast lub Normal.")
                    kw["fast"]=mode=="fast"
                cpu_arg=next((k for k in ("cpu","forceCPU","forceCpu","force_cpu") if k in params),None)
                if cpu_arg: kw[cpu_arg]=force_cpu
                elif force_cpu: raise ValueError("Brak obsługi Force CPU w tej wersji API.")
                if "task" in params: kw["task"]="total"
                elif "taskName" in params: kw["taskName"]="total"
                else: raise ValueError("Brak parametru task")
            elif hasattr(ts,"getSupportedQualityModesForTask") and (len(names)>=5 or any(p.kind==p.VAR_POSITIONAL for p in params.values())):
                args.extend([mode,force_cpu,"total"])
            else:
                raise ValueError("Nieznany parametr jakości")
            sig.bind(*args,**kw)
            return args,kw
        node=slicer.mrmlScene.AddNewNodeByClass("vtkMRMLSegmentationNode",case+" | "+lang.tr("Anatomia")+" "+mode)
        try:
            node.CreateDefaultDisplayNodes()
            node.SetReferenceImageGeometryParameterFromVolumeNode(vol)
            args,kw=arguments(node)
            if callable(getattr(ts,"setupPythonRequirements",None)):
                ts.setupPythonRequirements()
            ts.process(*args,**kw)
            if not node.GetSegmentation().GetNumberOfSegments():
                raise RuntimeError("Brak segmentów.")
            return node
        except Exception as exc:
            if node.GetScene(): slicer.mrmlScene.RemoveNode(node)
            raise RuntimeError("TotalSegmentator: "+str(exc)+"\nAPI process: "+str(sig)+"\nUruchom zadanie total ręcznie i wybierz gotową anatomię.") from exc

    def process(self,vol,an,out,case,log=print):
        if not vol or not vol.GetImageData() or vol.GetImageData().GetNumberOfScalarComponents()!=1:
            raise ValueError('Wybierz skalarne TK bez kontrastu w HU.')
        if not an or not an.IsA('vtkMRMLSegmentationNode'):
            raise ValueError('Wybierz pełną segmentację TotalSegmentator dla tej samej TK (nerki i kości).')
        if vol.GetParentTransformNode() or an.GetParentTransformNode():
            raise ValueError('Wskaż TK i anatomię w tym samym układzie bez niezastosowanych transformacji.')
        ref=an.GetNodeReference(an.GetReferenceImageGeometryReferenceRole())
        if ref and ref.GetID()!=vol.GetID():
            raise ValueError('Segmentacja wskazuje inny wolumen referencyjny niż wybrana TK.')
        out=Path(out)
        with tempfile.TemporaryDirectory(prefix='ars_tk_') as tmp:
            ct=Path(tmp)/'CT.nrrd'; seg=out/'TotalSegmentator.seg.nrrd'
            log('Przygotowanie bieżącej TK i anatomii…')
            if not slicer.util.exportNode(vol,str(ct),{'useCompression':False}) or not slicer.util.exportNode(an,str(seg),{'useCompression':True}):
                raise RuntimeError('Nie udało się przygotować TK i segmentacji.')
            from lqcore.review import run_lq
            ars_start=time.perf_counter()
            hu_grids={}
            from lqcore.activity import compute
            report=compute(lambda log:run_lq(ct,seg,out,case,log,hu_grids),log=log)
            report["LQ_s"]=time.perf_counter()-ars_start
        from lqcore import review
        log("Wczytywanie obrysów i obliczanie statystyk HU…")
        targets=compute(review.prepare,out,report,hu_grids)
        loaded=[]
        try:
            for side,d in report['sides'].items():
                group=[f for f in targets if f['side']==side]
                if not group:continue
                n=slicer.util.loadSegmentation(str(out/(side+'_Ogniska.seg.nrrd')))
                if not n: raise RuntimeError('Nie udało się wczytać maski: '+side)
                loaded.append(n);n.SetName(case+lang.tr(f' | {side} | Ogniska'))
                for f in group:
                    if not n.GetSegmentation().GetSegment(f['sid']):raise RuntimeError('Brak segmentu '+f['sid'])
                    f['node']=n
                n.SetNodeReferenceID(n.GetReferenceImageGeometryReferenceRole(),vol.GetID())
                dn=n.GetDisplayNode();dn.SetOpacity2DFill(.35);dn.SetOpacity2DOutline(.95)
        except Exception:
            for n in loaded: slicer.mrmlScene.RemoveNode(n)
            raise
        report['manual_geometry']={side:hu_grids['manual',side] for side in report['sides']}
        report['mtime']=vol.GetImageData().GetMTime()
        return report,loaded,targets

class LithoQuantWidget(ScriptedLoadableModuleWidget):
    def setup(self):
        super().setup()
        self.logic=LithoQuantLogic();self.report=None;self.nodes=[];self.targets=[];self.volumeId=None

        def select(cls):
            w=slicer.qMRMLNodeComboBox(); w.nodeTypes=[cls];w.noneEnabled=True;w.addEnabled=False;w.removeEnabled=False
            w.setMRMLScene(slicer.mrmlScene);return w
        self.vol=select('vtkMRMLScalarVolumeNode'); self.an=select('vtkMRMLSegmentationNode')
        self.texts={}
        self.tips={}
        self.kidneySide=None
        self.backBar=None
        self.imagesOnly=False
        views=qt.QHBoxLayout()
        self.imagesButton=self.push('Tylko TK')
        self.imagesButton.connect("clicked()",self.showImages)
        self.resultsButton=self.push('Pokaż wyniki objętości i gęstości kamienia')
        self.resultsButton.enabled=False
        self.resultsButton.connect("clicked()",self.showResults)
        self.panelScroll=qt.QScrollArea()
        self.panelScroll.setWidgetResizable(True)
        self.panelScroll.setFrameShape(qt.QFrame.NoFrame)
        self.panelScroll.setSizePolicy(qt.QSizePolicy.Ignored,qt.QSizePolicy.Expanding)
        self.panelScroll.setMinimumHeight(300)
        self.panelBody=qt.QWidget()
        stack=qt.QVBoxLayout(self.panelBody)
        stack.setContentsMargins(2,2,2,2)
        stack.setSizeConstraint(qt.QLayout.SetMinAndMaxSize)
        form=qt.QFormLayout()
        form.setRowWrapPolicy(qt.QFormLayout.WrapLongRows)
        stack.addLayout(form)
        stack.addStretch(1)
        self.panelScroll.setWidget(self.panelBody)
        self.layout.addWidget(self.panelScroll,1)
        self.language=qt.QComboBox()
        for title in ('Polski','English'):self.language.addItem(title)
        lang.english=str(qt.QSettings().value('LithoQuant/Language','en'))=='en'
        self.language.setCurrentIndex(int(lang.english))
        form.addRow(self.label("<b>LithoQuant · 2.0.0 alpha 54</b> | Moduł badawczy"))
        credit = qt.QLabel('Developed by Piotr Bryniarski, MD, PhD, with assistance from ChatGPT.')
        credit.setWordWrap(True)
        form.addRow(credit)
        importHint=self.label('Aby przyspieszyć import, skopiuj na dysk lokalny folder z obrazami DICOM lub zapisz całą płytę jako plik .iso. W systemie Windows kliknij dwukrotnie plik .iso. W oknie „Ten komputer” zobaczysz go jako dodatkowy dysk CD/DVD. Wskaż ten folder lub dysk CD/DVD, aby rozpocząć import.')
        importHint.setWordWrap(True)
        form.addRow(importHint)
        form.addRow('Język / Language',self.language)
        from lqcore.dicom_flow import Browser
        self.browser=Browser(self)
        self.importCT=self.push('1. Importuj badanie pacjenta z folderu DICOM')
        self.bindTip(self.importCT,'Pomiń, jeśli badanie jest już w bazie. Folder źródłowy musi pozostać dostępny.')
        self.importCT.connect('clicked()',self.browser.importFolder)
        form.addRow(self.importCT)
        self.native=self.push('2. Sprawdź i wybierz fazy TK')
        self.native.connect('clicked()',lambda:self.browser.open(False))
        form.addRow(self.native)
        self.vol.selectNodeUponCreation=False
        self.vol.setCurrentNode(None)
        self.vol.setParent(self.panelBody)
        self.vol.hide()
        self.advanced=self.control(ctk.ctkCollapsibleButton,'Opcje zaawansowane')
        form.addRow(self.advanced)
        settings=qt.QFormLayout(self.advanced)
        settings.setRowWrapPolicy(qt.QFormLayout.WrapLongRows)
        self.nativeName=qt.QLabel()
        self.nativeName.setTextFormat(qt.Qt.PlainText)
        self.nativeName.wordWrap=True
        settings.addRow(self.label("TK bez kontrastu (HU)"),self.nativeName)
        self.launch=self.check('Otwieraj LithoQuant przy starcie Slicera')
        self.launch.checked=launchEnabled()
        self.launch.connect('toggled(bool)',lambda on:qt.QSettings().setValue('LithoQuant/AutoOpen',int(on)))
        self.auto=self.check("Uruchom TotalSegmentator (total)")
        self.auto.checked=True
        settings.addRow(self.auto)
        self.quality=qt.QComboBox()
        for name in ("Normal","Fast","Faster"): self.quality.addItem(name)
        self.quality.setCurrentIndex(1)
        settings.addRow(self.label("Tryb segmentacji"),self.quality)
        self.cpu=self.check("Force CPU")
        self.bindTip(self.cpu,'Pozostaw pole odznaczone, aby TotalSegmentator automatycznie wybrał urządzenie.\nZaznacz je, jeśli wystąpi błąd GPU lub zabraknie pamięci karty graficznej.\nSegmentacja na procesorze (CPU) może potrwać dłużej.')
        self.cpu.checked=False
        settings.addRow(self.cpu)
        self.auto.connect("toggled(bool)",self.quality.setEnabled)
        self.auto.connect("toggled(bool)",self.cpu.setEnabled)
        settings.addRow(self.label("Gotowa anatomia"),self.an)
        self.an.enabled=False
        self.auto.connect("toggled(bool)",lambda checked: self.an.setEnabled(not checked))
        self.confirm=self.check("Potwierdzam: TK bez kontrastu, wartości HU")
        settings.addRow(self.confirm)
        self.case=qt.QLineEdit(lang.tr('Badanie'));settings.addRow(self.label('Kod badania'),self.case)
        self.folder=ctk.ctkDirectoryButton();self.folder.directory=qt.QStandardPaths.writableLocation(qt.QStandardPaths.DocumentsLocation) or str(Path.home())
        settings.addRow(self.label('Folder wyników'),self.folder)
        self.advanced.collapsed=True
        self.go=self.push('Ponownie oblicz objętość złogów');self.go.connect('clicked()',self.onRun)
        for step in (self.importCT,self.native):step.setStyleSheet("font-weight: bold;")
        form.addRow(self.resultsButton)
        views.addWidget(self.imagesButton)
        views.addWidget(self.go)
        form.addRow(views)
        self.guiding=False
        self.confirm.connect("toggled(bool)",self.guideStep)
        self.running=False
        self.result=self.label('');self.result.wordWrap=True;form.addRow(self.result)
        self.info=self.label('');self.info.wordWrap=True;form.addRow(self.info)
        self.summary=qt.QTextBrowser()
        self.summary.setSizePolicy(qt.QSizePolicy.Ignored,qt.QSizePolicy.Fixed)
        self.summary.setFrameShape(qt.QFrame.NoFrame)
        self.summary.setHorizontalScrollBarPolicy(qt.Qt.ScrollBarAsNeeded)
        self.summary.hide()
        form.addRow(self.summary)
        self.focusHeading=self.label('<b>Kliknij złóg na liście, aby zobaczyć go na obrazach TK, edytować jego obrys, włączyć go do oceny objętości lub wyłączyć z niej.</b><br><b>+</b> Ognisko wliczone do łącznej objętości złogów.<br><b>−</b> Ognisko pominięte w sumie objętości.<br>„auto” oznacza decyzję programu, a „ręcznie” decyzję użytkownika.')
        self.focusHeading.setWordWrap(True)
        self.focusHeading.hide()
        form.addRow(self.focusHeading)
        self.focusList=qt.QListWidget()
        self.focusList.hide()
        form.addRow(self.focusList)
        self.focusList.connect('currentRowChanged(int)',self.selectFocus)
        self.zoom=qt.QComboBox()
        for title in ('60 mm','35 mm','100 mm','Cała TK'):self.zoom.addItem(title)
        form.addRow(self.label('Pole widzenia'),self.zoom)
        self.zoom.connect('currentIndexChanged(int)',self.changeZoom)
        form.addRow(self.label("<b>Wprowadź poprawki ręcznie</b>"))
        self.maskVisible=True
        self.overlay=self.push('Pokaż obrys')
        self.overlay.enabled=False
        self.bindTip(self.overlay,'Spacja: pokaż lub ukryj obrys bez zmiany przekroju, powiększenia i wyniku.')
        self.overlay.connect('clicked()',self.toggleMask)
        form.addRow(self.overlay)
        self.maskShortcut=qt.QShortcut(qt.QKeySequence('Space'),self.overlay)
        self.maskShortcut.setAutoRepeat(False)
        self.maskShortcut.setEnabled(False)
        self.maskShortcut.connect('activated()',self.toggleMask)
        row=qt.QHBoxLayout();form.addRow(row)
        def button(title,fn):
            w=self.push(title);row.addWidget(w);w.connect('clicked()',fn);w.enabled=False;return w
        self.focusList.connect('itemDoubleClicked(QListWidgetItem*)',lambda item:self.onJump())
        self.bindTip(self.focusList,'Kliknij dwukrotnie, aby ponownie wycentrować ognisko na TK.')
        self.add=button('Włącz',lambda:self.decide(True))
        self.drop=button('Wyłącz',lambda:self.decide(False))
        self.buttons=[self.add,self.drop,self.overlay]
        self.bindTip(self.add,'Wlicz ognisko do wyniku. Dopisek „auto” wskazuje pierwotną decyzję programu.')
        self.bindTip(self.drop,'Pomiń ognisko w wyniku. Dopisek „auto” wskazuje pierwotną decyzję programu.')
        form.addRow(self.label("<b>Korekta istniejącego złogu</b>"))
        self.cutoffs=(100,150,200,250)
        self.cutoff=qt.QComboBox()
        for value in self.cutoffs:
            self.cutoff.addItem(f'> {value} HU')
        self.cutoff.setCurrentIndex(self.cutoffs.index(250))
        self.bindTip(self.cutoff,'Wybierz próg, aby zobaczyć rozszerzenie do 2 mm. Zapisz zmianę przyciskiem „Zastosuj rozszerzenie”.')
        form.addRow(self.label('Rozszerz do 2 mm'),self.cutoff)
        self.growthNode=self.growthState=None
        self.growthInfo=self.label('')
        self.growthInfo.wordWrap=True
        form.addRow(self.growthInfo)
        self.growthControls=qt.QWidget()
        growRow=qt.QHBoxLayout(self.growthControls)
        growRow.setContentsMargins(0,0,0,0)
        self.growApply=self.push('Zastosuj rozszerzenie')
        growRow.addWidget(self.growApply)
        self.growApply.connect('clicked()',self.applyGrowth)
        cancelGrowth=self.push('Odrzuć podgląd')
        growRow.addWidget(cancelGrowth)
        cancelGrowth.connect('clicked()',self.discardGrowth)
        form.addRow(self.growthControls)
        self.discardGrowth()
        self.cutoff.connect('activated(int)',self.previewGrowth)
        row=qt.QHBoxLayout();form.addRow(row)
        self.editButton=button('Powiększ obrys',self.startEdit)
        self.minusButton=button('Pomniejsz obrys',lambda:self.startEdit(subtract=True))
        self.buttons.append(self.minusButton)
        self.restoreButton=button('Przywróć obrys',self.restoreShape)
        self.buttons.extend([self.editButton,self.restoreButton])
        self.pending=None;self.editFocus=None
        form.addRow(self.label("<b>Dodawanie nowego złogu</b>"))
        row=qt.QHBoxLayout();form.addRow(row)
        self.newRight=button('Nowy złóg – prawa',lambda:self.startEdit('Prawa'))
        self.newLeft=button('Nowy złóg – lewa',lambda:self.startEdit('Lewa'))
        row=qt.QHBoxLayout();form.addRow(row)
        self.removeButton=button('Usuń ręcznie dodany złóg',self.removeManual)
        self.bindTip(self.editButton,'Dorysuj brakujący fragment wybranego złogu.')
        self.bindTip(self.minusButton,'Obrysuj fragment do odjęcia od wybranego złogu.')
        self.bindTip(self.removeButton,'Usuwa cały ręcznie dodany złóg wraz z jego korektami.')
        self.buttons.append(self.removeButton)
        self.editPanel=qt.QWidget();self.editLayout=qt.QVBoxLayout(self.editPanel)
        self.editStatus=self.label('');self.editStatus.wordWrap=True
        self.editLayout.addWidget(self.editStatus)
        self.newThresholdRow=qt.QWidget()
        thresholdLayout=qt.QHBoxLayout(self.newThresholdRow)
        thresholdLayout.setContentsMargins(0,0,0,0)
        thresholdLayout.addWidget(self.label('Próg HU'))
        self.newCutoff=qt.QComboBox()
        for value in self.cutoffs:self.newCutoff.addItem(f'> {value} HU')
        self.newCutoff.setCurrentIndex(self.cutoffs.index(250))
        thresholdLayout.addWidget(self.newCutoff)
        self.editLayout.addWidget(self.newThresholdRow)
        self.newCutoff.connect('currentIndexChanged(int)',self.newThresholdChanged)
        self.roi=self.preview=self.seed=self.previewState=self.boxDelta=None
        row=qt.QHBoxLayout();self.editLayout.addLayout(row)
        self.boxButton=button('Obwiednia 3D',self.toggleBox)
        self.previewButton=button('Podgląd 3D',self.previewBox)
        self.boxButton.enabled=self.previewButton.enabled=True
        self.previewButton.hide()
        self.drawTimer=qt.QTimer(self.editPanel)
        self.drawTimer.setInterval(45)
        self.drawTimer.connect('timeout()',self.drawTick)
        self.tip=None
        zoomRow=qt.QHBoxLayout();self.editLayout.addLayout(zoomRow)
        zoomRow.addWidget(self.label('Pole widzenia'))
        self.drawFovButtons={}
        for mm in (35,60,100):
            preset=self.push(f'{mm} mm')
            preset.setCheckable(True)
            preset.connect('clicked()',lambda size=mm:self.setImageFov(size))
            zoomRow.addWidget(preset)
            self.drawFovButtons[mm]=preset
        widths=qt.QHBoxLayout();self.editLayout.addLayout(widths)
        self.widthLabel=self.label('Draw · grubość linii')
        widths.addWidget(self.widthLabel)
        self.lineWidth=qt.QSpinBox()
        self.lineWidth.setRange(1,8);self.lineWidth.setValue(2);self.lineWidth.setSuffix(' px')
        widths.addWidget(self.lineWidth)
        self.hints=self.check('Podpowiedź');self.hints.checked=True
        widths.addWidget(self.hints)
        self.drawNotice=self.label('');self.drawNotice.wordWrap=True
        self.editLayout.addWidget(self.drawNotice)
        row=qt.QHBoxLayout();self.editLayout.addLayout(row)
        self.applyEdit=button('Zastosuj obrys',self.commitEdit)
        self.cancelEdit=button('Anuluj',self.stopEdit)
        self.applyEdit.enabled=True;self.cancelEdit.enabled=True
        form.addRow(self.editPanel);self.editPanel.hide()
        from lqcore.scene3d import Scene
        self.scene3d=Scene(self,form)
        self.editor=None;self.draft=None;self.param=None
        self.openDir=self.push("Otwórz folder wyników")
        self.openDir.enabled=False
        self.openDir.connect("clicked()",lambda: qt.QDesktopServices.openUrl(qt.QUrl.fromLocalFile(str(self.dir))))
        self.patientButton=self.push('Dodaj dane DICOM do CSV')
        self.patientButton.enabled=False
        self.patientButton.connect('clicked()',self.togglePatient)
        form.addRow(self.patientButton)
        form.addRow(self.openDir)
        form.addRow(self.launch)
        self.vol.connect("currentNodeChanged(vtkMRMLNode*)",self.resetResult)
        
        note=self.label('Plus = wliczone, minus = pominięte. Kolor oznacza źródło: zielony i niebieski (!) — auto, żółty — obrys ręczny, pomarańczowy — poza wynikiem. Decyzje zapisują się w LithoQuant.csv.')
        note.wordWrap=True;form.addRow(note)


        self.language.connect('currentIndexChanged(int)',self.switchLanguage)
        self.translatePanel()

    def showImages(self):
        if self.imagesOnly or self.running:return
        main=slicer.util.mainWindow()
        dock=self.imagesButton.parentWidget()
        while dock is not None and not dock.inherits('QDockWidget'):
            dock=dock.parentWidget()
        if dock is None:
            dock=main.findChild(qt.QDockWidget,'PanelDockWidget')
        if dock is None:
            slicer.util.warningDisplay(lang.tr('Nie znaleziono panelu modułów.'))
            return
        self.moduleDock=dock
        if self.backBar is None:
            bar=qt.QToolBar("LithoQuant",main)
            bar.setObjectName("LithoQuantReturnBar")
            bar.setMovable(False)
            bar.setFloatable(False)
            self.backButton=self.push('Wróć do panelu LithoQuant')
            self.backButton.connect('clicked()',self.restorePanel)
            bar.addWidget(self.backButton)
            bar.addSeparator()
            self.kidneyButtons={}
            for side,title in [('Prawa','Nerka prawa'),('Lewa','Nerka lewa')]:
                button=self.push(title)
                button.connect('clicked()',lambda s=side:self.browseKidney(s))
                bar.addWidget(button)
                self.kidneyButtons[side]=button
            bar.addSeparator()
            bar.addWidget(self.label('Pole widzenia'))
            self.fovButtons={}
            for mm in (35,60,100):
                button=self.push(f'{mm} mm')
                button.setCheckable(True)
                button.connect('clicked()',lambda size=mm:self.setImageFov(size))
                bar.addWidget(button)
                self.fovButtons[mm]=button
            main.addToolBar(qt.Qt.TopToolBarArea,bar)
            self.backBar=bar
            self.returnKey=qt.QShortcut(qt.QKeySequence('Ctrl+Shift+L'),bar)
            self.returnKey.connect('activated()',self.restorePanel)
        for side,button in self.kidneyButtons.items():
            button.enabled=bool(self.draft is None and self.report and
                                side in self.report.get('manual_geometry',{}))
        self.markImageFov(None)
        self.backBar.show()
        self.imagesOnly=True
        self.moduleDock.hide()

    def changeZoom(self,index):
        if self.draft is None:
            self.onJump()
        elif index in (0,1,2):
            self.setImageFov((60,35,100)[index])
        elif index==3:
            layout=slicer.app.layoutManager()
            for name in ('Red','Yellow','Green'):
                widget=layout.sliceWidget(name)
                if widget:widget.sliceLogic().FitSliceToAll()
            self.markImageFov('full')

    def syncZoom(self,index):
        blocked=self.zoom.blockSignals(True)
        try:self.zoom.setCurrentIndex(index)
        finally:self.zoom.blockSignals(blocked)

    def markImageFov(self,size):
        self.imageFov=None if size=='full' else size
        for group in (getattr(self,'fovButtons',{}),self.drawFovButtons):
            for mm,button in group.items():
                button.setChecked(mm==size)
        if self.draft is not None:
            self.syncZoom({60:0,35:1,100:2,'full':3}.get(size,-1))

    def setImageFov(self,size):
        try:
            layout=slicer.app.layoutManager()
            changes=[]
            for name in ('Red','Yellow','Green'):
                widget=layout.sliceWidget(name)
                if not widget:raise ValueError('Brak widoku TK / Missing CT view')
                node=widget.mrmlSliceNode()
                x,y,z=node.GetFieldOfView()
                if min(x,y)<=0:raise ValueError('Brak widoku TK / Missing CT view')
                ratio=size/min(x,y)
                changes.append((node,x*ratio,y*ratio,z))
            for node,x,y,z in changes:
                node.SetFieldOfView(x,y,z)
                node.UpdateMatrices()
            self.markImageFov(size)
        except Exception as exc:
            self.markImageFov(None)
            slicer.util.errorDisplay(str(exc))

    def browseKidney(self,side):
        if self.running or self.draft is not None:return
        try:
            size=None if side==self.kidneySide else self.imageFov
            self.centerKidney(side,size)
            self.markImageFov(size)
        except Exception as exc:slicer.util.errorDisplay(lang.tr(str(exc)))

    def centerKidney(self,side,field=None):
        import numpy as np
        vol=self.vol.currentNode()
        if (not self.report or not vol or not vol.GetScene() or vol.GetID()!=self.volumeId
                or vol.GetParentTransformNode() or not vol.GetImageData()
                or vol.GetImageData().GetMTime()!=self.report['mtime']):
            raise ValueError('TK zmieniona. Ponów pomiar.')
        geom=self.report.get('manual_geometry',{}).get(side)
        if geom is None:raise ValueError('Brak obszaru nerki. Ponów pomiar.')
        # Same side-specific padded lattice as manual_focus. ZYX shape, XYZ rows in LPS.
        shape,v,o=geom[:3]
        dims=np.asarray(shape[::-1],float)
        ras=(np.asarray(o)+((dims-1)/2)@v)*[-1.,-1.,1.]
        size=float(np.max(dims@np.abs(v)))+4. if field is None else field
        if not np.all(np.isfinite(ras)) or not np.isfinite(size) or np.any(dims<=0):
            raise ValueError('Brak obszaru nerki. Ponów pomiar.')
        layout=slicer.app.layoutManager()
        four=slicer.vtkMRMLLayoutNode.SlicerLayoutFourUpView
        if layout.layout!=four:layout.setLayout(four)
        slicer.util.setSliceViewerLayers(background=vol,foreground=None,label=None)
        for name,orient in [('Red','Axial'),('Yellow','Sagittal'),('Green','Coronal')]:
            widget=layout.sliceWidget(name)
            if not widget:raise ValueError('Brak widoku TK / Missing CT view')
            node=widget.mrmlSliceNode()
            node.SetOrientation(orient)
            x,y,z=node.GetFieldOfView()
            if min(x,y)<=0:raise ValueError('Brak widoku TK / Missing CT view')
            scale=size/min(x,y)
            node.SetFieldOfView(x*scale,y*scale,z)
            node.UpdateMatrices()
        self.kidneySide=side
        self.focusList.setCurrentRow(-1)
        self.showMasks()
        self.scene3d.sync(True)
        slicer.modules.markups.logic().JumpSlicesToLocation(*ras.tolist(),True)

    def restorePanel(self):
        if not getattr(self,'imagesOnly',False):return
        self.imagesOnly=False
        self.moduleDock.show()
        self.backBar.hide()

    def showResults(self):
        if self.running or not self.report:return
        dialog=qt.QDialog(slicer.util.mainWindow())
        dialog.setWindowTitle('LithoQuant — '+lang.tr('Pełne wyniki'))
        box=qt.QVBoxLayout(dialog)
        back=qt.QPushButton(lang.tr('Wróć do widoku dzielonego'))
        back.connect('clicked()',dialog.accept)
        box.addWidget(back)
        view=qt.QTextBrowser()
        box.addWidget(view,1)
        import html
        title=html.escape(str(self.report.get('case','')))
        view.setHtml('<h2>LithoQuant · '+title+'</h2>'+self.withHuTips(self.resultsHTML(True)))
        dialog.setWindowState(qt.Qt.WindowMaximized)
        try:dialog.exec_() if hasattr(dialog,"exec_") else dialog.exec()
        finally:dialog.deleteLater()

    def display(self,widget,text):
        self.texts[id(widget)]=(widget,text)
        self.render(widget,text)

    @staticmethod
    def withHuTips(text):
        import html
        result=lang.tr(text)
        if not result:return result
        tips=(
            ('Średnia ze wszystkich wokseli w obrysie na siatce 0,5 mm.', 'Mean of all voxels inside the contour on the 0.5 mm grid.'),
            ('Odchylenie standardowe HU w obrysie. Większa wartość oznacza większe zróżnicowanie HU.', 'Standard deviation of HU inside the contour. Higher values indicate greater variation.'),
            ('Najniższa wartość HU w obrysie na siatce 0,5 mm.', 'Lowest HU inside the contour on the 0.5 mm grid.'),
            ('Najwyższa wartość HU w obrysie na siatce 0,5 mm.', 'Highest HU inside the contour on the 0.5 mm grid.'),
            ('Średnia HU z centralnych 50% objętości każdego złogu. Program wybiera woksele najdalej od brzegu, a nie te o najwyższych HU.', 'Mean HU of the central 50% of each stone by volume. Voxels are selected by distance from the edge, not by high HU.'),
            ('95. percentyl HU w oryginalnym TK. Około 95% wartości w obrysie nie przekracza tej liczby. Gwiazdka oznacza tylko 1–4 woksele, a kreska oznacza brak pomiaru.', '95th percentile of native CT values. About 95% of values inside the contour are at or below this level. An asterisk means only 1–4 voxels; a dash means no measurement.'),
        )
        for i,pair in enumerate(tips):
            tip=html.escape(pair[int(lang.english)],quote=True)
            result=result.replace('@@HU'+str(i)+'@@',tip)
        return result

    def render(self,widget,text):
        if widget is getattr(self,"summary",None):
            widget.setHtml(self.withHuTips(text))
            widget.setVisible(bool(text))
            self.resultsButton.enabled=bool(text)
            if text:widget.setFixedHeight(int(widget.fontMetrics().height()*16+24))
            return
        if widget is getattr(self,"result",None) and " · " in text:
            case,detail=text.split(" · ",1)
            widget.setText(case+" · "+lang.tr(detail))
        else:widget.setText(lang.tr(text))

    def control(self,kind,text):
        w=kind()
        self.display(w,text)
        return w

    def label(self,text):return self.control(qt.QLabel,text)
    def push(self,text):return self.control(qt.QPushButton,text)
    def check(self,text):return self.control(qt.QCheckBox,text)

    def bindTip(self,widget,text):
        self.tips[id(widget)]=(widget,text)
        widget.setToolTip(lang.tr(text))

    def translatePanel(self):
        self.scene3d.localize()
        for widget,text in self.texts.values():self.render(widget,text)
        for widget,text in self.tips.values():widget.setToolTip(lang.tr(text))
        self.zoom.setItemText(3,lang.tr('Cała TK'))
        for i,f in enumerate(self.targets):
            self.focusList.item(i).setText(lang.tr(self.caption(f)))
            self.focusTip(i,f)

    def switchLanguage(self,index):
        lang.english=index==1
        qt.QSettings().setValue('LithoQuant/Language','en' if lang.english else 'pl')
        self.translatePanel()
        if self.tip is not None:
            self.tip.hide()
            self.tip.deleteLater()
            self.tip=None

    def fitFocusList(self):
        view=self.focusList
        self.focusHeading.setVisible(bool(self.targets))
        if not self.targets:
            view.hide()
            return
        rows=min(5,len(self.targets))
        height=max(view.sizeHintForRow(0),view.fontMetrics().height()+2)
        frame=view.frameWidth
        view.setFixedHeight(rows*height+2*(frame() if callable(frame) else frame)+2)
        view.show()

    def togglePatient(self):
        from lqcore import patient,review
        import html
        if self.running or self.report is None or self.draft is not None:return
        report=self.report
        removing=bool(report.get('patient'))
        data=None
        if not removing:
            vol=self.vol.currentNode()
            if (not vol or vol.GetID()!=self.volumeId or vol.GetParentTransformNode()
                or not vol.GetImageData() or vol.GetImageData().GetMTime()!=report['mtime']
                or vol.GetAttribute('DICOM.instanceUIDs')!=self.measuredUIDs):
                slicer.util.errorDisplay(lang.tr('TK zmieniona. Ponów pomiar.'));return
            try:data=patient.read(vol,slicer.dicomDatabase)
            except Exception as e:
                msg=patient.MIXED if str(e)==patient.MIXED else patient.MISSING
                slicer.util.errorDisplay(lang.tr(msg));return
            labels=patient.EN if lang.english else patient.HEADERS
            message='<br>'.join(html.escape(k)+': <b>'+html.escape(v or '—')+'</b>' for k,v in zip(labels,data))
            message+='<br><br>'+lang.tr('Sprawdź dane. Zapisać je w LithoQuant.csv?')
        else:message=lang.tr('Usunąć dane DICOM z bieżącego pliku LithoQuant.csv?')
        if not slicer.util.confirmYesNoDisplay(message) or self.report is not report:return
        trial=dict(report,patient=data)
        try:review.save(self.dir,trial,self.targets)
        except Exception:
            slicer.util.errorDisplay(lang.tr('Nie zapisano zmiany. Zamknij plik CSV i spróbuj ponownie.'));return
        report['patient']=data
        self.display(self.patientButton,'Usuń dane DICOM z CSV' if data else 'Dodaj dane DICOM do CSV')
        self.display(self.info,'LithoQuant.csv · dane DICOM zapisane' if data else 'LithoQuant.csv · dane DICOM usunięte')

    def clearReview(self):
        if hasattr(self,'growthNode'):self.discardGrowth()
        self.kidneySide=None
        self.scene3d.clear()
        self.patientButton.enabled=False
        self.display(self.patientButton,'Dodaj dane DICOM do CSV')
        self.cutoff.setCurrentIndex(self.cutoffs.index(250))
        if self.draft is not None:self.stopEdit()
        self.newRight.enabled=self.newLeft.enabled=False
        self.targets=[];self.focusList.clear();self.fitFocusList();self.display(self.summary,'')
        for w in self.buttons:w.enabled=False
        self.maskVisible=True
        self.display(self.overlay,"Pokaż obrys")
        self.report=None

    def resetResult(self,*args):
        v=self.vol.currentNode()
        self.nativeName.text=v.GetName() if v else "—"
        self.scene3d.ukm.node.setCurrentNode(None)
        self.endGuide()
        self.confirm.checked=False
        self.display(self.result,'');self.display(self.info,'');self.clearReview()
        self.openDir.enabled=False
        for n in self.nodes:
            if n.GetScene() and n.GetDisplayNode():n.GetDisplayNode().SetVisibility(False)
        self.nodes=[]
    def enter(self):
        if not hasattr(self,"vol"):return
        self.maskShortcut.setEnabled(True)
        self.scene3d.active=True
        self.scene3d.sync(True)
        if getattr(self,'editor',None) is not None:
            self.editor.setupViewObservations()
            if self.roi is None:self.editor.setActiveEffectByName('Draw')
            self.drawTimer.start()
        elif self.directBox():self.drawTimer.start()
    def pulse(self,*args,**kwargs):
        # TotalSegmentator may emit a burst of messages. Only pump Qt on its UI thread.
        import threading
        if threading.current_thread() is not threading.main_thread() or not self.running:return
        now=time.perf_counter()
        if now-self.lastPulse<0.08:return
        self.lastPulse=now
        slicer.app.processEvents(qt.QEventLoop.ExcludeUserInputEvents)

    def finishProgress(self):
        for widget,enabled in self.previousControls:
            widget.enabled=enabled
        self.previousControls=[]
        self.running=False
        self.go.enabled=True

    def log(self,value):
        self.display(self.info,str(value));slicer.app.processEvents(qt.QEventLoop.ExcludeUserInputEvents)
    @staticmethod
    def number(x):
        return f'{x:,.3f}'.replace(',',' ').replace('.',',')
    def endGuide(self):
        if not self.guiding:return
        self.guiding=False
        self.confirm.setStyleSheet("")
        self.go.setStyleSheet("")
        self.display(self.confirm,"Potwierdzam: TK bez kontrastu, wartości HU")
        self.display(self.go,"Ponownie oblicz objętość złogów")

    def guideStep(self,checked):
        if not self.guiding:return
        if not checked:self.advanced.collapsed=False
        self.confirm.setStyleSheet("" if checked else
            "QCheckBox {background-color:#fff1b8;color:#352600;border:2px solid #bd7500;border-radius:5px;padding:5px;font-weight:bold;}")
        self.go.setStyleSheet("QPushButton {background-color:#00695c;color:white;border:2px solid #00483f;border-radius:5px;padding:6px;font-weight:bold;} QPushButton:pressed {background-color:#00483f;}" if checked else "font-weight: bold;")
        self.display(self.confirm,"Potwierdzam: TK bez kontrastu, wartości HU" if checked else "Zaznacz: potwierdzam TK bez kontrastu w HU")
        self.display(self.go,"Ponownie oblicz objętość złogów")
        target=self.go if checked else self.confirm
        target.setFocus(qt.Qt.OtherFocusReason)
        qt.QTimer.singleShot(0,self.scrollGuide)

    def scrollGuide(self):
        if not self.guiding:return
        target=self.go if self.confirm.checked else self.confirm
        parent=target.parentWidget()
        while parent is not None:
            if hasattr(parent,"ensureWidgetVisible"):
                parent.ensureWidgetVisible(target,10,30)
                break
            parent=parent.parentWidget()

    def onRun(self):
        if self.running:return
        self.running=True
        completed=False
        manualProgress=None
        self.previousControls=[]
        self.go.enabled=False
        try:
            case=self.case.text.strip()
            if not re.fullmatch(r'[A-Za-z0-9_-]{1,60}',case):
                self.advanced.collapsed=False
                raise ValueError('Podaj kod: cyfry, litery ASCII, _ lub - (maks. 60 znaków).')
            vol=self.vol.currentNode();an=self.an.currentNode()
            if not vol or not vol.GetImageData() or vol.GetParentTransformNode() or vol.IsA("vtkMRMLLabelMapVolumeNode"):
                raise ValueError("Wybierz TK bez aktywnej transformacji.")
            from lqcore.dicom_flow import identity
            identity(vol,slicer.dicomDatabase)
            if vol.GetAttribute("LithoQuant.Delayed")=="1":
                raise ValueError("TK opóźniona nie służy do pomiaru złogów / Delayed CT cannot be used for stone measurement")
            if vol.GetImageData().GetNumberOfScalarComponents()!=1:raise ValueError("TK musi być skalarna.")
            try:
                import scipy.ndimage, scipy.spatial
            except ImportError as exc:
                raise RuntimeError("Brak SciPy. Sprawdź instrukcję instalacji.") from exc
            if not self.confirm.checked:
                slicer.util.warningDisplay(lang.tr("Kliknij OK. Jeśli wybrana seria TK jest bez kontrastu i w jednostkach HU, zaznacz żółte pole. Następnie kliknij zielony przycisk obliczania objętości."))
                self.guiding=True
                self.guideStep(False)
                return
            self.endGuide()
            self.openDir.enabled=False;self.clearReview();self.display(self.result,'')
            self.go.enabled=False
            for old in self.nodes:
                if old.GetScene() and old.GetDisplayNode():old.GetDisplayNode().SetVisibility(False)
            auto=bool(self.auto.checked)
            if not auto and not an:self.advanced.collapsed=False
            mode=str(self.quality.currentText).lower() if auto else "gotowa"
            cpu=bool(self.cpu.checked) if auto else None
            folder=Path(self.folder.directory)/(case+'_LQ_'+mode+'_'+datetime.datetime.now().strftime('%Y%m%d_%H%M%S_%f'))
            self.measuredUIDs=vol.GetAttribute('DICOM.instanceUIDs')
            start=time.perf_counter()
            self.lastPulse=start
            progress=self.browser.activity
            if progress is None:
                from lqcore.activity import Activity
                manualProgress=progress=Activity(False,auto,recalculate=True)
            self.previousControls=[(w,w.enabled) for w in (self.language,self.vol,self.importCT,self.native,self.auto,self.quality,self.cpu,self.an,self.confirm,self.case,self.folder)]
            for w,_ in self.previousControls:w.enabled=False
            ts_seconds=None
            if auto:
                progress.stage('organs')
                self.log("TotalSegmentator: "+mode+" · "+("Force CPU" if cpu else "auto")+"…")
                an=self.logic.segment(vol,case,mode,cpu,pulse=self.pulse)
                ts_seconds=time.perf_counter()-start
            progress.stage('stones')
            self.log('Przygotowanie pomiaru…')
            with tempfile.TemporaryDirectory(prefix='ars_work_') as work:
                self.report,loaded,targets=self.logic.process(vol,an,Path(work),case,log=self.log)
                for n in loaded:
                    if n.GetStorageNode():n.GetStorageNode().SetFileName("")
                progress.stage('results')
                self.log('Zapis i wyświetlanie wyników…')
                total=time.perf_counter()-start
                timing={"wersja":"2.0.0 alpha 54","tryb":mode,"force_cpu":cpu,"TS_s":ts_seconds,
                        "LQ_s":self.report["LQ_s"],"razem_s":total}
                try:
                    from lqcore import review,export
                    self.report['timing']=timing
                    self.report['acquisition']=export.acquisition(vol,slicer.dicomDatabase)
                    export.save_initial(folder,Path(work)/'TotalSegmentator.seg.nrrd',self.report,targets,review.save)
                except Exception:
                    for node in loaded: slicer.mrmlScene.RemoveNode(node)
                    raise
            for old in self.nodes:
                if old.GetScene() and old.GetDisplayNode():old.GetDisplayNode().SetVisibility(False)
            self.nodes=loaded;self.volumeId=vol.GetID();self.dir=folder
            if an.GetDisplayNode():an.GetDisplayNode().SetVisibility(False)
            self.openDir.enabled=True
            slicer.util.setSliceViewerLayers(background=vol)
            self.targets=targets
            self.newRight.enabled=self.newLeft.enabled=True
            detail=mode.capitalize()+(" · Force CPU" if cpu else " · auto") if auto else "Gotowa anatomia"
            if auto:detail+=f" · TS {ts_seconds:.1f} s"
            self.display(self.result,f"{case} · {detail} · LQ {timing['LQ_s']:.1f} s · razem {total:.1f} s")
            for i,f in enumerate(targets):
                self.focusList.addItem(lang.tr(self.caption(f)))
                self.focusTip(i,f)
            self.fitFocusList()
            self.refresh()
            self.display(self.info,'CSV + 2 × SEG.NRRD · autozapis')
            if targets:self.focusList.setCurrentRow(0)
            else:slicer.app.layoutManager().setLayout(slicer.vtkMRMLLayoutNode.SlicerLayoutFourUpView)
            self.scene3d.begin(an)
            self.patientButton.enabled=True
            completed=True
        except Exception as exc:
            if manualProgress:manualProgress.close()
            if self.browser.activity:self.browser.activity.close()
            self.display(self.info,'Nie wyświetlono nowego wyniku.');slicer.util.errorDisplay(lang.tr(str(exc)))
        finally:
            if manualProgress:manualProgress.close()
            self.finishProgress()
        if completed:
            self.focusResult(self.report,initial=True)
            try:
                if not self.browser.applyPlan(vol,self.report):self.scene3d.ukm.offer(vol,self.report)
            except Exception as exc:
                slicer.util.errorDisplay('UKM: '+str(exc))

    def caption(self,f):
        from lqcore.review import included
        sign='+' if included(f) else '−'
        status='auto' if f['decision'] is None else 'ręcznie'
        if f['file'] and not f.get('manual'):status+=' · korekta'
        if f.get('cut'):return f"{sign} {f['side']} #{f['id']} · UCIĘTE · fragment {self.number(f['mm3'])} mm³ · {status}"
        source=f['source'].replace('LQ 8.0','auto')
        label=status if source==status else f"{source} · {status}"
        from lqcore.review import ukm_status
        if ukm_status(f):label+=' · '+ukm_status(f)
        return f"{sign} {f['side']} #{f['id']} · {self.number(f['mm3'])} mm³ · {label}"

    def focusTip(self,i,f):
        if f.get('ukm_far'):
            self.focusList.item(i).setToolTip('Check CT and contrast filling. Use Enable to include.' if lang.english else 'Sprawdź TK i wypełnienie UKM kontrastem. Kliknij Włącz, aby wliczyć ognisko.')
            return
        if '(!)' not in f['source']:
            self.focusList.item(i).setToolTip('')
            return
        code=f.get('reason',0)
        en=lang.english
        lines=['Review the original automatic contour:' if en else 'Sprawdź pierwotny obrys automatyczny:']
        if code & 1:
            lines.append('Adjacent voxels ≥250 HU outside the search region.' if en else 'Sąsiednie woksele ≥250 HU poza obszarem poszukiwania.')
        if code & 2:
            lines.append('Overlap with the bone mask or its 1 mm margin.' if en else 'Nakładanie na maskę kości lub jej margines 1 mm.')
        self.focusList.item(i).setToolTip('\n'.join(lines))

    def updateUKM(self,views):
        from lqcore.review import apply_ukm
        if not self.report or not self.targets:return
        if not apply_ukm(self.dir,self.report,self.targets,views):return
        for i,f in enumerate(self.targets):
            self.focusList.item(i).setText(lang.tr(self.caption(f)))
            self.focusTip(i,f)
        i=self.focusList.currentRow
        if 0<=i<len(self.targets):
            f=self.targets[i]
            self.display(self.add,'Włącz (auto)' if f['ars'] and not f.get('ukm_far') else 'Włącz')
        self.display(self.summary,self.resultsHTML())

    def refresh(self):
        self.scene3d.sync()
        self.display(self.summary,self.resultsHTML())

    def resultsHTML(self,allFoci=False):
        from lqcore.review import total,pooled,included
        from lqcore.diameter import dmax,largest,measure
        header=('<table cellpadding="3" cellspacing="1" width="100%">'
                '<tr><th rowspan="2" align="left">Nerka</th><th colspan="2">Objętość (mm³)</th><th rowspan="2" title="3D Feret · mm">Dmax 3D<br>(mm)</th>')
        if allFoci:
            header+=('<th colspan="6">Gęstość (HU)</th></tr>'
                     '<tr><th>Automatyczna</th><th>Aktualna<br><small>(automatyczna<br>po ręcznej korekcie)</small></th><th><span title="@@HU0@@">Średnia</span></th>'
                     '<th><span title="@@HU1@@">SD</span></th><th><span title="@@HU2@@">Minimum</span></th><th><span title="@@HU3@@">Maksimum</span></th><th><span title="@@HU4@@">Core50</span></th><th><span title="@@HU5@@">P95</span></th></tr>')
        else:
            header+=('<th rowspan="2"><span title="@@HU4@@">Core50<br>(HU)</span></th></tr>'
                     '<tr><th>Automatyczna</th><th>Aktualna</th></tr>')
        rows=[header]
        def row(name,auto,current,stats,strong=False,diam=None):
            def volume(v):
                return self.number(v).replace(' ','&nbsp;') if v is not None else '—'
            values=[volume(auto),volume(current),f'{diam:.1f}'.replace('.',',') if diam is not None else '—']
            core=f'{stats[5]:.1f}'.replace('.',',') if stats else '—'
            if allFoci:
                values+=([f'{stats[k]:.1f}'.replace('.',',') for k in (1,2,4,3)] if stats else ['—']*4)
                values += [core, (f'{stats[8]:.1f}'.replace('.',',')+('*' if len(stats[7])<5 else '')) if stats and stats[8] is not None else '—']
            else:
                values.append(core)
            rows.append('<tr><td>'+('<b>'+name+'</b>' if strong else name)+'</td>')
            for j,value in enumerate(values):
                if j>=3:value=f'<span title="@@HU{j-3 if allFoci else 4}@@">{value}</span>'
                if strong or j==1:value='<b>'+value+'</b>'
                rows.append('<td align="right">'+value+'</td>')
            rows.append('</tr>')
        auto={side:d['LQ_8_0_mm3'] for side,d in self.report['sides'].items()}
        current={side:total(self.targets,side) for side in auto}
        for side in ('Prawa','Lewa'):
            row(side,auto[side],current[side],pooled(self.targets,side),diam=largest(self.targets,side))
        row('Obie łącznie',sum(auto.values()),sum(current.values()),pooled(self.targets),True,largest(self.targets))
        i=self.focusList.currentRow
        if allFoci:
            for f in self.targets:
                state=('ucięty fragment, wliczony' if included(f) else 'ucięty fragment, poza sumą') if f['cut'] else ('wliczone' if included(f) else 'poza sumą')
                if f.get('ukm_far'):state+=' · poza maską UKM'
                row(f"{f['side']} #{f['id']} · {state}",f['original'] if f['ars'] else None,f['mm3'],f['hu'],diam=dmax(f))
        elif 0<=i<len(self.targets):
            f=self.targets[i]
            state=('ucięty fragment, wliczony' if included(f) else 'ucięty fragment, poza sumą') if f['cut'] else ('wliczone' if included(f) else 'poza sumą')
            rows.append(f'<tr><td colspan="5"><b>Wybrane ognisko</b> · {state}</td></tr>')
            row(f"{f['side']} #{f['id']}",f['original'] if f['ars'] else None,f['mm3'],f['hu'],diam=dmax(f))
            if f['original_hu'] and f['file']:
                row('Przed korektą',f['original'],None,f['original_hu'],diam=measure(f['initial'],f['v']))
        from lqcore.review import pending
        waiting=sum(pending(f) for f in self.targets)
        count=sum(f['decision'] is not None for f in self.targets)
        text=f"Ręcznie dodane lub ze zmienioną decyzją: {count}/{len(self.targets)}" if self.targets else "Brak wykrytych ognisk."
        if waiting:text=f'<b>Poza maską UKM – do sprawdzenia: {waiting} · poza sumą</b><br>'+text
        for side,d in self.report['sides'].items():
            if d.get('boundary_count'):
                text+=f"<br><b>{side}: suma automatyczna częściowa.</b> Ogniska graniczne poza sumą automatyczną: {d['boundary_count']}, w tym ucięte: {d['truncated_count']}."
        if any(f.get('cut') for f in self.targets):
            text+='<br>UCIĘTE: podano tylko fragment. Sprawdź pełną TK i zmierz osobno.'
        if any(f.get('cut') and included(f) for f in self.targets):
            text+='<br><b>Aktualna suma obejmuje ucięte fragmenty.</b>'
        if not allFoci:return ''.join(rows)+'</table>'+text
        return (''.join(rows)+'</table><small>'+lang.tr('Core50: centralne 50% · P95: TK źródłowa · * 1–4 woksele · — brak danych')+'</small><br>'+text)

    def selectFocus(self,i):
        if hasattr(self,'growthNode'):self.discardGrowth()
        if i>=0:self.kidneySide=None
        if self.report is not None:self.refresh()
        valid=0<=i<len(self.targets)
        f=self.targets[i] if valid else None
        automatic=f is not None and not f.get('manual')
        self.display(self.add,'Włącz (auto)' if automatic and f['ars'] and not f.get('ukm_far') else 'Włącz')
        self.display(self.drop,'Wyłącz (auto)' if automatic and not f['ars'] else 'Wyłącz')
        for w in self.buttons:w.enabled=valid
        self.removeButton.enabled=bool(valid and self.targets[i].get('manual') and self.draft is None)
        if valid:
            if self.targets[i].get('cut'):
                self.editButton.enabled=False;self.minusButton.enabled=False
            self.maskVisible=True
            self.onJump()
        else:self.display(self.overlay,'Pokaż obrys')

    def toggleMask(self):
        if self.draft is not None or not self.overlay.enabled:return
        if not 0<=self.focusList.currentRow<len(self.targets):return
        self.maskVisible=not self.maskVisible
        self.showMasks()

    def showMasks(self):
        selected=self.focusList.currentRow
        show=self.maskVisible and 0<=selected<len(self.targets)
        if self.growthNode is not None and self.growthNode.GetScene():
            self.growthNode.GetDisplayNode().SetVisibility(show)
            self.growApply.enabled=show
        self.display(self.overlay,'Ukryj obrys' if show else 'Pokaż obrys')
        for i,f in enumerate(self.targets):
            n=f['node']
            if f.get('modified') is not None:
                if n.GetScene() and n.GetDisplayNode():n.GetDisplayNode().SetSegmentVisibility(f['sid'],False)
                n=f['modified']
            if not n.GetScene() or not n.GetDisplayNode():continue
            dn=n.GetDisplayNode()
            dn.SetVisibility(show)
            visible=show and i==selected
            dn.SetSegmentVisibility(f['sid'],visible)

    def focusResult(self,report,initial=False):
        # DICOM Load may fit all slice views even when the list selection is unchanged.
        if (report is None or report is not self.report or self.running or self.draft is not None
                or not self.scene3d.active or not 0<=self.focusList.currentRow<len(self.targets)):
            return
        try:
            vol=self.vol.currentNode()
            if (not vol or not vol.GetScene() or vol.GetID()!=self.volumeId
                    or not vol.GetImageData() or vol.GetImageData().GetMTime()!=report['mtime']):
                return
            if initial and self.zoom.currentIndex==3:
                blocked=self.zoom.blockSignals(True)
                try:self.zoom.setCurrentIndex(0)
                finally:self.zoom.blockSignals(blocked)
            self.onJump()
        except Exception as exc:
            slicer.util.warningDisplay('LithoQuant – TK / CT: '+str(exc))

    def onJump(self):
        i=self.focusList.currentRow
        if not (0<=i<len(self.targets)):return
        f=self.targets[i]
        vol=slicer.mrmlScene.GetNodeByID(self.volumeId)
        if not vol or vol.GetParentTransformNode() or not f['node'].GetScene() or f['node'].GetParentTransformNode():
            slicer.util.errorDisplay(lang.tr('Brak TK lub maski albo zmieniono transformację. Powtórz pomiar.'));return
        self.maskVisible=True
        from lqcore.review import view_size
        layout=slicer.app.layoutManager()
        four=slicer.vtkMRMLLayoutNode.SlicerLayoutFourUpView
        if layout.layout!=four:layout.setLayout(four)
        slicer.util.setSliceViewerLayers(background=vol,foreground=None,label=None)
        for name,orient in [('Red','Axial'),('Yellow','Sagittal'),('Green','Coronal')]:
            widget=layout.sliceWidget(name)
            if not widget:continue
            node=widget.mrmlSliceNode()
            node.SetOrientation(orient)
            if self.zoom.currentIndex==3:
                widget.sliceLogic().FitSliceToAll()
                continue
            size=view_size(f,(60,35,100)[self.zoom.currentIndex])
            x,y,z=node.GetFieldOfView()
            if min(x,y)>0:
                scale=size/min(x,y)
                node.SetFieldOfView(x*scale,y*scale,z)
                node.UpdateMatrices()
        self.showMasks()
        if self.zoom.currentIndex!=3:slicer.modules.markups.logic().JumpSlicesToLocation(*f['point'],True)

    def decide(self,value):
        from lqcore.review import save
        i=self.focusList.currentRow
        if not (0<=i<len(self.targets)):return
        f=self.targets[i]
        if self.draft is not None:return
        if value and f.get('cut'):
            if f['decision'] is True:return
            size=lang.tr(self.number(f['mm3']))
            label=lang.tr(f"{f['side']} #{f['id']}")
            message=(f"{label} · TRUNCATED · {size} mm³\nCheck the full CT for bone or other structures. Include only the segmented fragment in the current total?"
                     if lang.english else
                     f"{label} · UCIĘTE · {size} mm³\nSprawdź na pełnej TK, czy maska nie obejmuje kości lub innych struktur. Wliczyć do aktualnej sumy tylko zaznaczony fragment?")
            if not slicer.util.confirmYesNoDisplay(message):return
            if self.focusList.currentRow!=i or i>=len(self.targets) or self.targets[i] is not f:return
        if f.get('cut'):value=True if value else None
        elif not f.get('manual') and not f.get('ukm_far') and value==f['ars']:
            value=None
        old=f['decision'];f['decision']=value
        try:save(self.dir,self.report,self.targets)
        except Exception as exc:
            f['decision']=old
            slicer.util.errorDisplay(lang.tr('Nie zapisano zmiany. Zamknij plik CSV i spróbuj ponownie. '+str(exc)));return
        self.focusList.item(i).setText(lang.tr(self.caption(f)))
        self.refresh();self.showMasks()

    def readDraft(self,f,node=None):
        if node is None:node=self.draft
        import vtk
        from vtk.util.numpy_support import vtk_to_numpy
        from lqcore.review import edited_points
        if not node.GetScene() or node.GetParentTransformNode() or node.GetSegmentation().GetNumberOfSegments()!=1:
            raise ValueError('Wymagana pojedyncza maska robocza bez transformacji.')
        image=slicer.vtkOrientedImageData()
        node.GetBinaryLabelmapRepresentation(f['sid'],image)
        data=image.GetPointData().GetScalars()
        if data is None:raise ValueError('Brak obrysu. Anuluj edycję i użyj Wyłącz.')
        mat=vtk.vtkMatrix4x4();image.GetImageToWorldMatrix(mat)
        return edited_points(f,vtk_to_numpy(data).reshape(image.GetDimensions()[::-1]),
                             image.GetExtent(),slicer.util.arrayFromVTKMatrix(mat))

    def lockEdit(self,locked):
        if locked:
            self.reviewZoomIndex=self.zoom.currentIndex
            self.markImageFov(None)
        elif hasattr(self,'reviewZoomIndex'):
            self.syncZoom(self.reviewZoomIndex)
            del self.reviewZoomIndex
        self.patientButton.enabled=not locked and self.report is not None and not self.running
        for w in self.buttons+[self.importCT,self.native,self.vol,self.go,self.focusList,self.case]:
            w.enabled=not locked
        self.cutoff.enabled=not locked
        self.newRight.enabled=self.newLeft.enabled=not locked
        if not locked:
            i=self.focusList.currentRow
            if i<0:
                for w in self.buttons:w.enabled=False
            elif self.targets[i].get('cut'):
                self.editButton.enabled=False;self.minusButton.enabled=False
            self.removeButton.enabled=bool(0<=i<len(self.targets) and self.targets[i].get('manual'))
        self.editPanel.setVisible(locked)

    def scheduleEditScroll(self):
        # Wait for the expanded form and wrapped hint to acquire their geometry.
        draft=self.draft
        qt.QTimer.singleShot(0,lambda:self.scrollEditStart(draft))

    def scrollEditStart(self,draft):
        if draft is None or self.draft is not draft or not self.editPanel.isVisible():
            return
        self.panelBody.layout().activate()
        area=self.panelScroll
        # Slicer can wrap the module panel in a second scroll area.
        while area is not None:
            if isinstance(area,qt.QScrollArea) and area.widget() is not None:
                origin=self.editPanel.mapTo(area.widget(),qt.QPoint(0,0))
                area.verticalScrollBar().setValue(max(0,origin.y()-4))
                area.horizontalScrollBar().setValue(0)
            area=area.parentWidget()

    def drawPipes(self):
        effect=self.editor.effectByName('Draw')
        obj=effect.self() if hasattr(effect,'self') else None
        for name in ('drawPipelines','pipelines'):
            value=getattr(obj,name,None)
            if isinstance(value,dict):return value
        raise AttributeError('Draw pipeline')

    def drawTick(self):
        if self.directBox():
            self.trackBox()
            try:self.moveTip()
            except Exception:
                if self.tip is not None:self.tip.hide()
            return
        if not self.editor:return
        try:
            pipes=self.drawPipes() if self.roi is None else {}
            for widget,pipe in list(pipes.items()):
                actor=getattr(pipe,'actor',None)
                if actor is None:raise AttributeError('Draw actor')
                prop=actor.GetProperty()
                if prop.GetLineWidth()!=self.lineWidth.value:
                    prop.SetLineWidth(self.lineWidth.value)
                    widget.sliceView().scheduleRender()
        except Exception:
            self.display(self.drawNotice,'Slicer nie udostępnia regulacji szerokości. Użyto linii domyślnej.')
        try:self.moveTip()
        except Exception:
            self.hints.checked=False
            if self.tip is not None:self.tip.hide()
            self.display(self.drawNotice,'Prawy klik kończy obrys na bieżącej warstwie.')

    def seedInstructions(self):
        f=self.editFocus
        if self.pending is not None:
            action='Obwiednia 3D'
            notice='Obrysuj jeden złóg na jednej warstwie.'
        else:
            action='Pomniejsz obrys' if self.subtract else 'Powiększ obrys'
            notice='Obrysuj fragment do odjęcia na jednej warstwie.' if self.subtract else 'Obrysuj brakujący fragment na jednej warstwie.'
        self.display(self.editStatus,f"{f['side']} #{f['id']} · "+action)
        self.display(self.drawNotice,notice)

    def directBox(self):
        return getattr(self,'editFocus',None) is not None and not self.subtract

    def trackBox(self):
        if self.roi is None:return
        try:
            pose,size=self.roiGeometry()
            key=(pose.tobytes(),tuple(size),self.newThreshold())
            if key!=self.boxKey:
                self.boxKey=key
                self.applyEdit.enabled=False
                self.boxDue=time.monotonic()+.22
                self.display(self.drawNotice,'Aktualizacja podglądu…')
                if self.pending is not None and self.preview is not None:self.preview.GetDisplayNode().SetVisibility(False)
                if self.boxDelta is not None:self.boxDelta.GetDisplayNode().SetVisibility(False)
                self.showMasks()
            elif self.boxDue and time.monotonic()>=self.boxDue:
                self.previewBox()
        except Exception as exc:
            self.applyEdit.enabled=False
            self.display(self.drawNotice,str(exc))

    def stoneGuide(self):
        if self.pending is not None:
            if lang.english:
                return ('1. Move the box to one stone.\n2. Fit it in all three views.\n'
                        '3. Choose the HU threshold and check the pink mask.\n4. Click Apply contour.')
            return ('1. Przesuń ramkę na jeden złóg.\n2. Dopasuj ją w trzech przekrojach.\n'
                    '3. Wybierz próg HU i sprawdź różową maskę.\n4. Kliknij „Zastosuj obrys”.')
        if self.directBox():
            if lang.english:
                return ('1. Move and resize the box in all three views.\n'
                        '2. Select the HU threshold.\n3. Check the pink region and added volume.\n'
                        '4. Click Apply contour.')
            return ('1. Dopasuj ramkę w trzech przekrojach.\n'
                    '2. Wybierz próg HU.\n3. Sprawdź różowy obszar i przyrost.\n'
                    '4. Kliknij „Zastosuj obrys”.')
        if self.pending is None:
            if lang.english:
                part='remove' if self.subtract else 'add'
                if self.roi is None:
                    return (f'1. Select the HU threshold.\n2. Outline the part to {part} on one slice.\n'
                            '3. Right-click to close.\n4. Click 3D bounding box.')
                return (f'5. Fit the box around the part to {part}\n    in all three views.\n'
                        '6. Click 3D preview after each adjustment.\n7. Check the remaining mask and volume.\n8. Click Apply contour.')
            part='do odjęcia' if self.subtract else 'do dodania'
            if self.roi is None:
                return ('1. Wybierz próg HU.\n2. Lewym przyciskiem obrysuj na jednej\n'
                        f'    warstwie fragment {part}.\n3. Prawym przyciskiem domknij obrys.\n4. Kliknij „Obwiednia 3D”.')
            return (f'5. Obejmij ramką tylko fragment {part}\n    w trzech przekrojach.\n'
                    '6. Po zmianie ramki kliknij „Podgląd 3D”.\n7. Sprawdź wynikową maskę i objętość.\n8. Kliknij „Zastosuj obrys”.')

    def moveTip(self):

        def val(obj,field):
            v=getattr(obj,field)
            return v() if callable(v) else v
        if not self.hints.checked or not self.editPanel.isVisible():
            if self.tip is not None:self.tip.hide()
            return
        pos=qt.QCursor.pos()
        lm=slicer.app.layoutManager()
        for name in lm.sliceViewNames():
            sw=lm.sliceWidget(name)
            if not sw:continue
            view=sw.sliceView()
            pt=view.mapFromGlobal(pos)
            if not view.isVisible() or not val(view,'rect').contains(pt):continue
            if self.tip is None or self.tip.parentWidget()!=view:
                if self.tip is not None:self.tip.deleteLater()
                self.tip=qt.QLabel(view)
                self.tip.setAttribute(qt.Qt.WA_TransparentForMouseEvents,True)
                self.tip.setStyleSheet('background:rgba(15,21,28,205);color:white;padding:4px;border-radius:4px;')
                self.lastTipText=None
            text=self.stoneGuide()
            if text!=self.lastTipText:
                self.tip.setText(text)
                self.tip.adjustSize()
                self.lastTipText=text
            x=max(0,min(val(pt,'x')-self.tip.width//2,view.width-self.tip.width))
            y=val(pt,'y')-self.tip.height-20
            if y<0:y=min(val(pt,'y')+20,max(0,view.height-self.tip.height))
            self.tip.move(int(x),int(y))
            self.tip.show()
            return
        if self.tip is not None:self.tip.hide()

    def startEdit(self,side=None,subtract=False):
        if hasattr(self,'growthNode'):self.discardGrowth()
        import numpy as np
        from lqcore.review import matrix,included
        i=self.focusList.currentRow
        if self.draft is not None or (not side and not 0<=i<len(self.targets)):return
        self.subtract=subtract
        vol=self.vol.currentNode()
        scene=slicer.mrmlScene
        ref=None
        try:
            if not vol or vol.GetID()!=self.volumeId or vol.GetParentTransformNode():
                raise ValueError('Sprawdź TK.')
            if side:
                from lqcore.review import manual_focus
                if vol.GetImageData().GetMTime()!=self.report['mtime']:raise ValueError('TK zmieniona. Ponów pomiar.')
                self.centerKidney(side)
                f=manual_focus(self.targets,side,self.report['manual_geometry'][side],slicer.util.arrayFromVolume(vol))
                self.pending=f
            else:
                f=self.targets[i]
                if not f['node'].GetScene() or f.get('cut'):raise ValueError('Sprawdź maskę.')
                if self.zoom.currentIndex==3:self.zoom.setCurrentIndex(0)
                self.onJump()
            self.draft=scene.AddNewNodeByClass('vtkMRMLSegmentationNode','LQ kopia '+f['sid'])
            self.editFocus=f
            self.newThresholdRow.show()
            self.newCutoff.setCurrentIndex(self.cutoffs.index(250))
            self.lockEdit(True)
            self.draft.CreateDefaultDisplayNodes()
            direct=self.directBox()
            self.widthLabel.setVisible(not direct)
            self.lineWidth.setVisible(not direct)
            self.boxButton.setVisible(not direct)
            if direct:
                if side:
                    middle=(np.asarray(f['o'])+((np.asarray(f['shape'][::-1])-1)/2)@f['v'])*[-1.,-1.,1.]
                    self.createBox(middle,np.full(3,12.))
                    kidney={'Prawa':'Right kidney','Lewa':'Left kidney'}[side] if lang.english else side
                    hint=('Fit the box around one stone in all three views. Preview updates automatically.'
                          if lang.english else 'Obejmij ramką jeden złóg w trzech przekrojach. Podgląd odświeża się automatycznie.')
                    self.display(self.editStatus,kidney+' · '+hint)
                else:
                    self.checkCorrection(f)
                    self.maskVisible=True
                    self.showMasks()
                    ras=f['points'][:,::-1]@f['v']+f['o']
                    middle=(ras.max(0)+ras.min(0))/2*[-1,-1,1]
                    self.createBox(middle,np.maximum(np.ptp(ras,axis=0)+4,8.))
                    slicer.modules.markups.logic().JumpSlicesToLocation(*middle.tolist(),True)
                    self.display(self.editStatus,f"{f['side']} #{f['id']} · "+'Dopasuj ramkę do fragmentu. Podgląd odświeża się automatycznie.')
                self.previewButton.hide()
                self.boxKey=self.boxDue=None
                self.previewBox()
                self.drawTimer.start()
                self.scheduleEditScroll()
                return
            ref=scene.AddNewNodeByClass('vtkMRMLLabelMapVolumeNode','LQ geometria')
            ref.SetHideFromEditors(True)
            mask=np.zeros(f['shape'],dtype=np.uint8)
            mask[tuple(f['points'].T)]=1
            slicer.util.updateVolumeFromArray(ref,mask)
            ref.SetIJKToRASMatrix(slicer.util.vtkMatrixFromArray(matrix(f)))
            self.draft.SetReferenceImageGeometryParameterFromVolumeNode(ref)
            self.draft.GetSegmentation().AddEmptySegment(f['sid'],f['sid'])
            self.draft.GetSegmentation().GetSegment(f['sid']).SetColor(1.,.82,.05)
            self.draft.SetNodeReferenceID(self.draft.GetReferenceImageGeometryReferenceRole(),vol.GetID())
            self.draft.GetDisplayNode().SetOpacity2DFill(.23)
            for n in self.nodes:
                if n.GetScene():n.GetDisplayNode().SetVisibility(False)
            if not side:self.showMasks()
            if subtract:
                self.draft.GetSegmentation().GetSegment(f['sid']).SetColor(1.,.15,.12)
            self.param=scene.AddNewNodeByClass('vtkMRMLSegmentEditorNode','LQ edycja')
            self.editor=slicer.qMRMLSegmentEditorWidget()
            e=self.editor
            self.editLayout.addWidget(e)
            e.setMRMLSegmentEditorNode(self.param)
            e.setMRMLScene(scene)
            e.setSegmentationNode(self.draft)
            e.setSourceVolumeNode(vol)
            e.setCurrentSegmentID(f['sid'])
            e.setMaximumHeight(0)
            e.setMinimumHeight(0)
            e.setEffectNameOrder(['Draw'])
            e.setupViewObservations()
            e.setActiveEffectByName('Draw')
            if self.param.GetActiveEffectName()!='Draw':raise RuntimeError('Brak narzędzia Draw.')
            self.applyEdit.enabled=False
            self.boxButton.show()
            self.seedInstructions()
            self.drawTimer.start()
        except Exception as exc:
            self.stopEdit()
            slicer.util.errorDisplay(lang.tr('Edycja: '+str(exc)))
        finally:
            if ref is not None:scene.RemoveNode(ref)

    def roiGeometry(self):
        if not self.roi.GetScene() or self.roi.GetParentTransformNode():
            raise ValueError('Brak ramki lub zmieniona transformacja. Anuluj i ponów edycję.')
        size=list(self.roi.GetSize())
        return slicer.util.arrayFromVTKMatrix(self.roi.GetObjectToNodeMatrix()),size

    def createBox(self,middle,size):
        self.roi=slicer.mrmlScene.AddNewNodeByClass('vtkMRMLMarkupsROINode',lang.tr('Obwiednia złogu'))
        self.roi.CreateDefaultDisplayNodes()
        self.roi.SetCenter(*middle.tolist())
        self.roi.SetSize(*size.tolist())
        dn=self.roi.GetDisplayNode()
        dn.SetHandlesInteractive(True)
        if hasattr(dn,'SetScaleHandleVisibility'):dn.SetScaleHandleVisibility(True)
        if hasattr(dn,'SetRotationHandleVisibility'):dn.SetRotationHandleVisibility(False)
        dn.SetFillOpacity(0.)
        if hasattr(dn,'SetPropertiesLabelVisibility'):dn.SetPropertiesLabelVisibility(False)

    def toggleBox(self):
        import numpy as np
        from lqcore.review import matrix
        if self.roi is not None:
            self.clearBox()
            self.draft.GetDisplayNode().SetVisibility(True)
            self.editor.setActiveEffectByName('Draw')
            self.drawTimer.start()
            return
        try:
            if self.editFocus is None:return
            if any(getattr(getattr(p,'xyPoints',None),'GetNumberOfPoints',lambda:0)()
                   for p in self.drawPipes().values()):
                raise ValueError('Zamknij obrys prawym kliknięciem.')
            try:self.seed=self.readDraft(self.editFocus)
            except ValueError as exc:
                if 'Pusta maska' in str(exc) or 'Brak obrysu' in str(exc):raise ValueError('Zamknij obrys prawym kliknięciem.') from exc
                raise
            mat=matrix(self.editFocus)
            ras=self.seed[:,::-1]@mat[:3,:3].T+mat[:3,3]
            middle=(ras.max(0)+ras.min(0))/2
            size=np.maximum(np.ptp(ras,axis=0)+4,8.)
            self.createBox(middle,size)
            self.editor.setActiveEffectByName('')
            self.display(self.boxButton,'Wróć do obrysu początkowego')
            self.previewButton.show()
            self.applyEdit.enabled=False
            action='' if self.pending is not None else ('Pomniejsz obrys · ' if self.subtract else 'Powiększ obrys · ')
            self.display(self.editStatus,action+self.editFocus['side']+' · Dopasuj ramkę uchwytami w trzech przekrojach. Po każdej zmianie kliknij Podgląd 3D.')
            self.display(self.drawNotice,'Podgląd pokaże jeden spójny obszar powyżej wybranego progu HU.')
            slicer.modules.markups.logic().JumpSlicesToLocation(*middle.tolist(),True)
        except Exception as exc:
            if self.roi is not None:self.toggleBox()
            slicer.util.errorDisplay(lang.tr('Obwiednia 3D: '+str(exc)))

    def clearBox(self,keepPreview=False):
        for node in (self.roi,self.boxDelta,None if keepPreview else self.preview):
            if node is not None and node.GetScene():slicer.mrmlScene.RemoveNode(node)
        self.roi=self.preview=self.seed=self.previewState=self.boxDelta=None
        self.display(self.boxButton,'Obwiednia 3D')
        self.previewButton.hide()
        self.applyEdit.enabled=False
        if self.editFocus is not None:
            if not self.directBox():self.seedInstructions()
            if self.pending is None:self.showMasks()

    def newThresholdChanged(self,index):
        if self.roi is not None:self.previewBox()

    def newThreshold(self):
        index=self.newCutoff.currentIndex
        if not 0<=index<len(self.cutoffs):raise ValueError('Nieznany próg HU.')
        return self.cutoffs[index]

    def previewBox(self):
        import numpy as np
        from lqcore.review import roi_points
        self.applyEdit.enabled=False
        if self.preview is not None and self.preview.GetScene():slicer.mrmlScene.RemoveNode(self.preview)
        if self.boxDelta is not None and self.boxDelta.GetScene():slicer.mrmlScene.RemoveNode(self.boxDelta)
        self.preview=self.previewState=self.boxDelta=None
        self.draft.GetDisplayNode().SetVisibility(True)
        try:
            pose,size=self.roiGeometry()
            threshold=self.newThreshold()
            if self.pending is None:
                self.checkCorrection(self.editFocus)
                self.showMasks()
                if self.directBox():
                    self.boxKey=(pose.tobytes(),tuple(size),threshold)
                    self.boxDue=None
                    from lqcore.review import box_union
                    pts,edge,counts=box_union(self.editFocus,self.targets,pose,size,threshold)
                else:
                    from lqcore.review import correct_roi
                    pts,edge=correct_roi(self.editFocus,self.seed,pose,size,threshold,True)
            else:
                from lqcore.review import box_union
                self.boxKey=(pose.tobytes(),tuple(size),threshold)
                self.boxDue=None
                self.checkCorrection(self.pending)
                pts,edge,counts=box_union(self.pending,self.targets,pose,size,threshold)
                if not len(pts):
                    msg=('No new voxels. Move the box or change the threshold.' if lang.english else
                         'Brak nowych wokseli. Przesuń ramkę lub zmień próg HU.')
                    if counts[2]:msg=('Already assigned to other foci. ' if lang.english else 'Obszar należy już do innych ognisk. ')+msg
                    self.display(self.drawNotice,msg)
                    return
            self.preview=self.subtractionNode(self.editFocus,pts)
            self.preview.SetName(lang.tr(f'Podgląd złogu > {threshold} HU'))
            self.draft.GetDisplayNode().SetVisibility(False)
            if self.pending is not None:
                self.preview.GetSegmentation().GetSegment(self.pending['sid']).SetColor(1.,.2,.65)
                self.preview.GetDisplayNode().SetOpacity2DFill(.5)
                unit=abs(np.linalg.det(self.pending['v']))
                value=('New stone' if lang.english else 'Nowy złóg')+f' <b>{self.number(len(pts)*unit)} mm³</b> (> {threshold} HU)'
                if counts[2]:
                    value+=('<br>Other foci excluded' if lang.english else '<br>Pominięto inne ogniska')+f' · {self.number(counts[2]*unit)} mm³'
                value+=('<br>All pink areas count as one stone.' if lang.english else '<br>Wszystkie różowe obszary liczą się jako jeden złóg.')
                if edge:value+=('<br>Check the box edges for clipping.' if lang.english else '<br>Sprawdź, czy ramka nie ucina złogu.')
                self.display(self.drawNotice,value)
                self.previewState=(pose.copy(),size,pts,threshold)
                self.applyEdit.enabled=True
                return
            if self.directBox():
                self.preview.GetDisplayNode().SetVisibility(False)
                self.maskVisible=True
                self.showMasks()
                if counts[3]:
                    f=self.editFocus
                    indices=np.ravel_multi_index(pts.T,f['shape'])
                    prior=np.ravel_multi_index(f['points'].T,f['shape'])
                    extra=pts[~np.isin(indices,prior)]
                    self.boxDelta=self.subtractionNode(f,extra)
                    self.boxDelta.SetName(f'ROI + (>{threshold} HU)')
                    self.boxDelta.GetSegmentation().GetSegment(f['sid']).SetColor(1.,.2,.65)
                    self.boxDelta.GetDisplayNode().SetOpacity2DFill(.5)
            elif self.pending is None:
                for n in self.nodes:
                    if n.GetScene() and n.GetDisplayNode():n.GetDisplayNode().SetVisibility(False)
            self.previewState=(pose.copy(),size,pts,threshold)
            mm3=len(pts)*abs(np.linalg.det(self.editFocus['v']))
            if self.directBox():
                unit=abs(np.linalg.det(self.editFocus['v']))
                total,common,reserved,added=[self.number(n*unit) for n in counts]
                labels=('Box','Overlap','Other foci','Added','Check all structures inside the box.') if lang.english else ('W ramce','Część wspólna','Inne ogniska','Przyrost','Sprawdź wszystkie struktury w ramce.')
                value=f'{labels[0]} {total} mm³ · {labels[1]} {common} mm³'
                if counts[2]:value+=f' · {labels[2]} −{reserved} mm³'
                value+=f"<br>{labels[3]} <b>+{added} mm³</b> · {self.number(self.editFocus['mm3'])} → {self.number(mm3)} mm³<br>{labels[4]}"
                if counts[3]:
                    value+=('<br>Pink shows the added volume.' if lang.english else '<br>Różowy kolor oznacza przyrost.')
                else:
                    value+=('<br>No new voxels. Adjust the box or threshold.' if lang.english else '<br>Brak nowych wokseli. Zmień ramkę lub próg HU.')
                self.display(self.drawNotice,value)
                self.applyEdit.enabled=counts[3]>0
                return
            before='' if self.pending is not None else f"{self.editFocus['mm3']:.3f} → "
            self.display(self.drawNotice,f'Podgląd: {before}{mm3:.3f} mm³ (> {threshold} HU). '+('Maska przy granicy ramki. Sprawdź, czy nie ucina złogu.' if edge else 'Sprawdź żółtą maskę w trzech przekrojach.'))
            self.applyEdit.enabled=True
        except Exception as exc:self.display(self.drawNotice,str(exc))

    def checkedPreview(self):
        import numpy as np
        pose,size=self.roiGeometry()
        if self.previewState is None or self.previewState[3]!=self.newThreshold():
            raise ValueError('Ponów Podgląd 3D.')
        old,dimensions,pts,_=self.previewState
        if not np.allclose(pose,old,rtol=0,atol=1e-6) or dimensions!=size:
            raise ValueError('Ramka zmieniona. Ponów Podgląd 3D przed zatwierdzeniem.')
        if not np.array_equal(self.readDraft(self.editFocus,self.preview),pts):
            raise ValueError('Maska zmieniona. Ponów Podgląd 3D.')
        return pts

    def stopEdit(self,keep=False):
        self.clearBox()
        self.drawTimer.stop()
        if self.tip is not None:
            self.tip.hide();self.tip.deleteLater();self.tip=None
        if self.editor is not None:
            e=self.editor
            e.setActiveEffectByName('')
            if hasattr(e,'removeViewObservations'):e.removeViewObservations()
            e.setMRMLScene(None)
            self.editLayout.removeWidget(e);e.hide();e.deleteLater()
            self.editor=None
        for n in (self.param,None if keep else self.draft):
            if n is not None and n.GetScene():slicer.mrmlScene.RemoveNode(n)
        self.param=None;self.draft=None
        self.pending=None;self.editFocus=None
        self.lockEdit(False)
        self.showMasks()

    def discardGrowth(self):
        node=self.growthNode
        self.growthNode=self.growthState=None
        if node is not None and node.GetScene():slicer.mrmlScene.RemoveNode(node)
        self.growthInfo.hide()
        self.growthControls.hide()

    def checkCorrection(self,f):
        vol=self.vol.currentNode()
        if (not vol or vol.GetID()!=self.volumeId or vol.GetParentTransformNode()
            or vol.GetImageData().GetMTime()!=self.report['mtime']):
            raise ValueError('TK zmieniona. Ponów pomiar.')
        if f is self.pending:return
        for node in (f['node'],f.get('modified')):
            if node is not None and (not node.GetScene() or node.GetParentTransformNode()):
                raise ValueError('Brak maski lub zmieniona transformacja.')

    def previewGrowth(self,index):
        import numpy as np
        from lqcore.review import growth_preview
        self.discardGrowth()
        i=self.focusList.currentRow
        if not 0<=index<len(self.cutoffs) or self.draft is not None or not 0<=i<len(self.targets):return
        f=self.targets[i]
        if f.get('cut'):return
        t=self.cutoffs[index]
        try:
            self.checkCorrection(f)
            extra=growth_preview(f,self.targets,t)
            if not len(extra):
                self.display(self.growthInfo,f'Próg &gt; {t} HU: brak rozszerzenia do 2 mm (+0,000 mm³; +0,0%).')
                self.growthInfo.show()
                return
            self.growthNode=self.subtractionNode(f,extra)
            self.growthNode.SetName(lang.tr('Podgląd rozszerzenia'))
            self.growthNode.GetSegmentation().GetSegment(f['sid']).SetColor(1.,.2,.65)
            self.growthNode.GetDisplayNode().SetOpacity2DFill(.5)
            self.growthState=(f,t,extra)
            self.maskVisible=True
            self.showMasks()
            delta=len(extra)*abs(np.linalg.det(f['v']))
            base=f['mm3']
            pct=('+'+format(100*delta/base,'.1f').replace('.',',')+'%') if base>0 else 'bez wartości odniesienia'
            if base>0 and delta>=base:
                note='<b>Co najmniej dwukrotna objętość.</b> Sprawdź granice w trzech przekrojach.'
            elif t==100:
                note='Próg eksperymentalny. Sprawdź granice w trzech przekrojach.'
            else:
                note='Sprawdź granice w trzech przekrojach.'
            self.display(self.growthInfo,f'Różowy: przyrost &gt; {t} HU (do 2 mm).<br>'
                f'{self.number(base)} → {self.number(base+delta)} mm³ '
                f'<b>(+{self.number(delta)} mm³; {pct})</b><br>{note}')
            self.growthInfo.show()
            self.growthControls.show()
        except Exception as exc:
            self.discardGrowth()
            slicer.util.errorDisplay(lang.tr('Podgląd rozszerzenia: '+str(exc)))

    def applyGrowth(self):
        import numpy as np
        import uuid
        from lqcore.review import change
        if self.growthState is None or self.draft is not None:return
        f,t,extra=self.growthState
        i=self.focusList.currentRow
        if not 0<=i<len(self.targets) or self.targets[i] is not f:return
        output=None
        try:
            self.checkCorrection(f)
            if (not self.maskVisible or t!=self.cutoffs[self.cutoff.currentIndex]
                or not np.array_equal(self.readDraft(f,self.growthNode),extra)):
                raise ValueError('Pokaż obrys lub ponownie wybierz próg.')
            pts=np.unique(np.vstack((f['points'],extra)),axis=0)
            output=self.subtractionNode(f,pts)
            filename=f"{f['sid']}_grow2mm_gt{t}HU_{uuid.uuid4().hex[:12]}.seg.nrrd"
            output.SetName(self.report['case']+lang.tr(' | korekta ')+f['sid'])
            change(self.dir,self.report,self.targets,f,pts,filename)
        except Exception as exc:
            if output is not None:slicer.mrmlScene.RemoveNode(output)
            slicer.util.errorDisplay(lang.tr('Nie zapisano rozszerzenia: '+str(exc)))
            return
        self.discardGrowth()
        self.replaceShape(f,output)
        self.focusList.item(i).setText(lang.tr(self.caption(f)))
        self.refresh()
        self.showMasks()

    def subtractionNode(self,f,pts):
        import numpy as np
        from lqcore.review import matrix
        scene=slicer.mrmlScene
        ref=scene.AddNewNodeByClass('vtkMRMLLabelMapVolumeNode','LQ siatka')
        result=scene.AddNewNodeByClass('vtkMRMLSegmentationNode','LQ wynik')
        try:
            mask=np.zeros(f['shape'],dtype=np.uint8)
            mask[tuple(pts.T)]=1
            slicer.util.updateVolumeFromArray(ref,mask)
            ref.SetIJKToRASMatrix(slicer.util.vtkMatrixFromArray(matrix(f)))
            result.CreateDefaultDisplayNodes()
            result.SetReferenceImageGeometryParameterFromVolumeNode(ref)
            result.GetSegmentation().AddEmptySegment(f['sid'],f['sid'])
            result.GetSegmentation().GetSegment(f['sid']).SetColor(1.,.82,.05)
            slicer.util.updateSegmentBinaryLabelmapFromArray(mask,result,f['sid'],ref)
            result.SetNodeReferenceID(result.GetReferenceImageGeometryReferenceRole(),self.volumeId)
            result.GetDisplayNode().SetOpacity2DFill(.23)
            if not np.array_equal(self.readDraft(f,result),pts):raise ValueError('Niezgodna maska wynikowa.')
            return result
        except Exception:
            scene.RemoveNode(result);raise
        finally:scene.RemoveNode(ref)

    def commitEdit(self):
        from lqcore.review import change
        import uuid
        i=self.focusList.currentRow
        adding=self.pending is not None
        f=self.pending if adding else self.targets[i]
        output=self.draft
        try:
            if self.vol.currentNode().GetParentTransformNode():raise ValueError('Aktywna transformacja TK.')
            try:pipes=self.drawPipes()
            except Exception:pipes={}
            if any(getattr(getattr(pipe,'xyPoints',None),'GetNumberOfPoints',lambda:0)()>0 for pipe in pipes.values()):
                raise ValueError('Najpierw zamknij obrys prawym przyciskiem myszy na rysowanej warstwie.')
            if self.roi is None or self.preview is None:
                raise ValueError('Wybierz Obwiednia 3D i wykonaj Podgląd 3D.')
            if f is not self.editFocus or (not adding and i<0):raise ValueError('Sprawdź maskę.')
            pts=self.checkedPreview()
            output=self.preview
            threshold=self.newThreshold()
            if adding:
                self.checkCorrection(f)
                tag=f'roi_gt{threshold}HU_'
            else:
                self.checkCorrection(f)
                import numpy as np
                volume=round(len(pts)*abs(np.linalg.det(f['v'])),6)
                delta=volume-f['mm3']
                if not self.subtract and delta<=0:return
                action='Odjąć' if self.subtract else 'Dodać'
                message=(f"{f['side']} #{f['id']} · próg > {threshold} HU\n"
                         f"{action} {self.number(abs(delta))} mm³?\n"
                         f"Objętość złogu: {self.number(f['mm3'])} → {self.number(volume)} mm³")
                if not slicer.util.confirmYesNoDisplay(lang.tr(message)):return
                if self.preview is not output:raise ValueError('Ponów Podgląd 3D.')
                tag=('minus' if self.subtract else 'plus')+f'_gt{threshold}HU_'
                self.checkCorrection(f)
                pts=self.checkedPreview()
            filename=f['sid']+'_'+tag+uuid.uuid4().hex[:12]+'.seg.nrrd'
            output.SetName(self.report['case']+lang.tr(' | korekta ')+f['sid'])

            if adding:
                from lqcore.review import insert_focus
                trial=f.copy()
                trial['source']=f'ręcznie · ROI 3D > {threshold} HU'
                f=insert_focus(self.dir,self.report,self.targets,trial,pts,filename)
            else:change(self.dir,self.report,self.targets,f,pts,filename)
        except Exception as exc:
            if output is not self.draft and output is not self.preview:slicer.mrmlScene.RemoveNode(output)
            slicer.util.errorDisplay(lang.tr('Nie zastosowano korekty: '+str(exc)));return
        self.clearBox(keepPreview=True)
        if adding:
            i=len(self.targets)-1
            f['node']=output
            self.nodes.append(output)
            self.focusList.addItem(lang.tr(self.caption(f)))
            self.fitFocusList()
        else:self.replaceShape(f,output)
        self.stopEdit(output is self.draft)
        if adding:self.focusList.setCurrentRow(i)
        self.updateShape(i)

    def replaceShape(self,f,new):
        old=f.pop('modified',None)
        if old is not None:
            self.nodes.remove(old)
            if old.GetScene():slicer.mrmlScene.RemoveNode(old)
        if new is not None:
            f['modified']=new;self.nodes.append(new)

    def removeManual(self):
        if hasattr(self,'growthNode'):self.discardGrowth()
        from lqcore.review import remove_manual
        i=self.focusList.currentRow
        if self.draft is not None or not 0<=i<len(self.targets):return
        f=self.targets[i]
        if not f.get('manual'):return
        prompt=(f"Usunąć ręcznie dodany złóg: {f['side']} #{f['id']} "
                f"({self.number(f['mm3'])} mm³)?\nZniknie z listy, TK i bieżącego raportu. "
                "Segmentacja zostanie zaktualizowana.")
        if not slicer.util.confirmYesNoDisplay(lang.tr(prompt)):return
        if not 0<=i<len(self.targets) or self.targets[i] is not f:return
        try:remove_manual(self.dir,self.report,self.targets,i)
        except Exception as exc:
            slicer.util.errorDisplay(lang.tr('Nie usunięto obrysu. Sprawdź, czy plik CSV nie jest otwarty. '+str(exc)))
            return
        for node in (f.get('modified'),f.get('node')):
            if node is None:continue
            if node in self.nodes:self.nodes.remove(node)
            if node.GetScene():slicer.mrmlScene.RemoveNode(node)
        previous=self.focusList.blockSignals(True)
        try:
            self.focusList.takeItem(i)
            self.focusList.setCurrentRow(min(i,len(self.targets)-1))
        finally:self.focusList.blockSignals(previous)
        self.fitFocusList()
        self.refresh()
        self.selectFocus(self.focusList.currentRow)
        self.display(self.info,f"Usunięto obrys: {f['side']} #{f['id']}. Zaktualizowano LithoQuant.csv.")

    def restoreShape(self):
        if hasattr(self,'growthNode'):self.discardGrowth()
        from lqcore.review import change
        i=self.focusList.currentRow
        f=self.targets[i]
        if not f['file']:return
        try:change(self.dir,self.report,self.targets,f,f['initial'],f.get('first_file',''))
        except Exception as exc:
            slicer.util.errorDisplay(lang.tr('Nie przywrócono obrysu: '+str(exc)));return
        self.replaceShape(f,None)
        self.updateShape(i)

    def updateShape(self,i):
        self.focusList.item(i).setText(lang.tr(self.caption(self.targets[i])))
        self.refresh();self.onJump()

    def exit(self):
        if hasattr(self,'growthNode'):self.discardGrowth()
        if hasattr(self,"scene3d"):
            self.scene3d.active=False
            self.scene3d.detach()
        self.restorePanel()
        if hasattr(self,"maskShortcut"):self.maskShortcut.setEnabled(False)
        if hasattr(self,'drawTimer'):self.drawTimer.stop()
        if getattr(self,'tip',None) is not None:self.tip.hide()
        if getattr(self,'editor',None) is not None:
            self.editor.setActiveEffectByName('')
            if hasattr(self.editor,'removeViewObservations'):self.editor.removeViewObservations()

    def cleanup(self):
        if hasattr(self,'growthNode'):self.discardGrowth()
        if hasattr(self,"browser"):self.browser.cleanup()
        if hasattr(self,"scene3d"):self.scene3d.cleanup()
        self.restorePanel()
        if getattr(self,'backBar',None) is not None:
            slicer.util.mainWindow().removeToolBar(self.backBar)
            self.backBar.deleteLater()
            self.backBar=None
        if hasattr(self,"maskShortcut"):self.maskShortcut.setEnabled(False)
        if getattr(self,'draft',None) is not None:self.stopEdit()
