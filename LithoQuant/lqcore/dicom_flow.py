"""One-shot handoff to Slicer's DICOM module. Isolated study imports."""
import logging

def identity(node,db):
    if (not node or not node.GetImageData() or node.GetParentTransformNode()
            or node.IsA("vtkMRMLLabelMapVolumeNode")
            or node.GetImageData().GetNumberOfScalarComponents()!=1):
        raise ValueError('Wybierz skalarne TK bez transformacji / Select untransformed scalar CT')
    ids=set((node.GetAttribute('DICOM.instanceUIDs') or '').split())
    if not ids:raise ValueError('Wczytaj oryginalną serię DICOM CT / Load original DICOM CT')
    rows=set()
    for uid in ids:
        path=db.fileForInstance(uid)
        if not path:raise ValueError('Brak pliku DICOM / Missing DICOM file')
        patient,study,series,modality,sop=[str(db.fileValue(path,t) or '').strip() for t in
            ('0010,0020','0020,000D','0020,000E','0008,0060','0008,0018')]
        if not study or not series or modality!='CT' or sop!=uid:
            raise ValueError('Nieprawidłowa seria TK / Invalid CT series')
        rows.add((patient,study,series))
    if len(rows)!=1:raise ValueError('Niespójna seria / Inconsistent series')
    return rows.pop()

def validate_pair(a,b):
    if a[:2]!=b[:2]:
        raise ValueError('Inny pacjent lub badanie / Patient or study mismatch')
    if a[2]==b[2]:
        raise ValueError('Wybrano ponownie tę samą serię / Same series selected twice')

class Browser:
    def __init__(self,w):
        import qt,slicer
        from .study_import import StudySession
        self.session=StudySession()
        self.plan=None
        slicer.app.connect('aboutToQuit()',self.session.close)
        self.activity=None
        self.w=w
        self.pending=None
        self.timer=qt.QTimer()
        self.timer.setInterval(300)
        self.timer.connect('timeout()',self.poll)
        self.tag=slicer.mrmlScene.AddObserver(slicer.mrmlScene.StartCloseEvent,self.sceneClosing)

    def sceneClosing(self,*args):
        self.plan=None
        self.stop()
        self.session.close()

    def stop(self,*args):
        self.timer.stop()
        self.pending=None

    def cleanup(self):
        import slicer
        self.stop()
        slicer.mrmlScene.RemoveObserver(self.tag)
        slicer.app.disconnect('aboutToQuit()',self.session.close)
        self.session.close()

    def nodes(self):
        import slicer
        return {n.GetID():n for n in slicer.util.getNodesByClass('vtkMRMLScalarVolumeNode')
                if not n.IsA('vtkMRMLLabelMapVolumeNode')}

    def importFolder(self):
        import qt,slicer
        from . import language
        if self.pending is not None or self.w.running or self.w.draft is not None:return
        title=('Choose DICOM study folder (keep files accessible)' if language.english else
               'Wybierz folder badania DICOM (pozostaw pliki dostępne)')
        from .study_import import start_folder
        folder=qt.QFileDialog.getExistingDirectory(slicer.util.mainWindow(),title,start_folder())
        if folder:self.open(False,str(folder))

    def open(self,delayed=False,folder=None):
        import slicer
        w=self.w
        if w.running or w.draft is not None or self.pending is not None:return
        if delayed and not w.report:return
        self.pending=(delayed,set(self.nodes()),w.report,w.vol.currentNode())
        self.stable=None
        self.ticks=0
        progress=None
        try:
            if folder:
                from .activity import ImportActivity
                progress=ImportActivity()
                progress.update('scan')
            slicer.util.selectModule('DICOM')
            self.browser=None
            try:
                widget=slicer.modules.dicom.widgetRepresentation().self()
                self.browser=getattr(widget,'browserWidget',None)
                if self.browser and hasattr(self.browser,'openBrowser'):self.browser.openBrowser()
            except Exception:
                logging.debug('Use default DICOM browser',exc_info=True)
            if folder:
                if not self.browser:self.browser=slicer.modules.DICOMWidget.browserWidget
                from . import language
                bar=slicer.util.mainWindow().statusBar()
                bar.showMessage('Checking CT files…' if language.english else 'Sprawdzanie plików TK…',30000)
                try:
                    answer=None
                    choices=[]
                    def select(candidates,series):
                        nonlocal answer,choices
                        choices,answer=self.pick(candidates,progress)
                        if self.pending is None:return None
                        if answer=='manual':
                            from .phases import manual_series
                            return manual_series(series,language.english)
                        return answer
                    result=self.session.load(self.browser,folder,progress.update,select=select)
                finally:
                    bar.clearMessage()
                if result is None:
                    self.stop()
                    slicer.util.selectModule('LithoQuant')
                    return
                count,total=result
                self.plan=None
                w.vol.setCurrentNode(None)
                w.confirm.checked=False
                if self.pending is None:
                    self.session.close()
                    return
                self.pending=(False,set(self.nodes()),None,None)
                progress.close()
                if answer!='manual':
                    # Only the optional series may be omitted after a failed retry.
                    if answer[0] not in self.session.candidates:
                        raise ValueError('Brak TK bez kontrastu / Missing noncontrast CT')
                    if answer[1] not in self.session.candidates:
                        answer=(answer[0],None)
                    return self.startSelected(answer,choices)
                message=('Select a single noncontrast CT series and click Load.' if language.english else
                         'Wybierz jedną serię TK bez kontrastu i kliknij Load.')
                slicer.util.mainWindow().statusBar().showMessage((('CT series' if language.english else 'Serie TK')+f' {count} · DICOM {total} · ')+message,30000)
            if not folder and not delayed and self.session.temp and self.session.candidates:
                from .study_import import active
                if active(slicer.dicomDatabase)==self.session.temp and self.propose(progress):
                    return
            self.timer.start()
        except Exception as exc:
            if progress:progress.close()
            logging.exception("LQ DICOM import")
            self.stop()
            slicer.util.selectModule('LithoQuant')
            slicer.util.errorDisplay(str(exc))

        finally:
            if progress:progress.close()

    def pick(self,candidates,progress=None):
        import slicer
        from . import phases,language
        choices=[]
        failed=False
        total=len(candidates)
        if progress:progress.update('preview',0,total)
        for i,(uid,rows) in enumerate(candidates.items(),1):
            try:
                info=phases.summarize(uid,rows)
                if info:choices.append(info)
            except Exception:
                failed=True
                logging.exception("CT sampling failed")
            if progress:progress.update('preview',i,total)
        choices.sort(key=lambda s:(s['tm'] is None,s['tm'] or 0,s['number']))
        if progress:progress.update('pause')
        if failed:
            slicer.util.warningDisplay('Some previews failed. Verify phases manually.' if language.english
                else 'Nie udało się odczytać części podglądów. Sprawdź fazy ręcznie.')
        if not choices:return [],'manual'
        return choices,phases.choose(slicer.util.mainWindow(),choices,language.english,auto=not failed)

    def propose(self,progress=None):
        choices,answer=self.pick(self.session.candidates,progress)
        if answer=='manual':return False
        return self.startSelected(answer,choices)

    def startSelected(self,answer,choices):
        import slicer
        from DICOMLib import DICOMUtils
        self.stop()
        if hasattr(self.browser,'closeBrowser'):self.browser.closeBrowser()
        slicer.util.selectModule('LithoQuant')
        if not answer:return True
        from .activity import Activity
        self.activity=Activity(bool(answer[1]),bool(self.w.auto.checked))
        try:
            self.activity.stage('native')
            return self.loadConfirmed(answer,choices,DICOMUtils)
        finally:
            self.activity.close()
            self.activity=None

    def loadConfirmed(self,answer,choices,DICOMUtils):
        import slicer
        db=slicer.dicomDatabase
        loaded=[]
        def load(uid):
            before=set(self.nodes())
            DICOMUtils.loadSeriesByUID([uid],enabledPluginClassNames=['DICOMScalarVolumePlugin'])
            nodes=self.nodes()
            fresh=[nodes[k] for k in nodes.keys()-before]
            loaded.extend(fresh)
            if len(fresh)!=1:raise ValueError('Sprawdź serię w DICOM Database / Check series in DICOM Database')
            node=fresh[0]
            key=identity(node,db)
            ids=set(node.GetAttribute('DICOM.instanceUIDs').split())
            if key[2]!=uid or ids!=set(db.instancesForSeries(uid)) or node.GetImageData().GetDimensions()[2]!=len(ids):
                raise ValueError('Niepełny wolumen TK / Incomplete CT volume')
            return node,key
        try:
            fixed,a=load(answer[0])
            moving=None
            if answer[1]:
                self.activity.stage("delayed")
                moving,b=load(answer[1])
                validate_pair(a,b)
                moving.SetAttribute('LithoQuant.Delayed','1')
        except Exception:
            for n in loaded:
                if n.GetScene():slicer.mrmlScene.RemoveNode(n)
            raise
        self.w.vol.setCurrentNode(fixed)
        if not self.w.vol.currentNode() or self.w.vol.currentNode().GetID()!=fixed.GetID():
            raise ValueError('Błąd wyboru TK / CT selection failed')
        self.w.confirm.checked=True
        self.plan=(fixed.GetID(),fixed.GetImageData().GetMTime(),
                   moving.GetID() if moving else None,moving.GetImageData().GetMTime() if moving else None)
        appLogic=slicer.app.applicationLogic()
        appLogic.GetSelectionNode().SetReferenceActiveVolumeID(fixed.GetID())
        appLogic.PropagateVolumeSelection()
        slicer.util.setSliceViewerLayers(background=fixed,foreground=None,label=None)
        slicer.util.resetSliceViews()
        self.w.info.text=('CT · '+str(next(s['number'] for s in choices if s['uid']==answer[0]))+
            (' + '+str(next(s['number'] for s in choices if s['uid']==answer[1])) if moving else ''))
        # Only the confirmed, fully loaded phase selection starts an analysis.
        self.w.onRun()
        return True

    def applyPlan(self,fixed,report):
        import slicer
        if not self.plan or self.plan[:2]!=(fixed.GetID(),fixed.GetImageData().GetMTime()):return False
        if not self.plan[2]:return True
        moving=slicer.mrmlScene.GetNodeByID(self.plan[2])
        if not moving or not moving.GetImageData() or moving.GetImageData().GetMTime()!=self.plan[3]:
            self.plan=None
            return False
        validate_pair(identity(fixed,slicer.dicomDatabase),identity(moving,slicer.dicomDatabase))
        try:self.w.scene3d.ukm.preview(moving)
        finally:self.w.focusResult(report)
        return True

    def poll(self):
        import slicer
        if self.pending is None:return
        try:
            delayed,old,report,fixed=self.pending
            self.ticks+=1
            module=slicer.util.selectedModule()
            if not isinstance(module,str):
                module=getattr(module,'name','')
                if callable(module):module=module()
            if module not in ('DICOM','LithoQuant') or self.ticks>2000:
                self.stop()
                return
            if slicer.mrmlScene.IsBatchProcessing():return
            nodes=self.nodes()
            fresh=set(nodes)-old
            if not fresh:
                if module=='LithoQuant':self.stop()
                return
            if any(not nodes[k].GetImageData() for k in fresh):return
            state=sorted((k,nodes[k].GetImageData().GetMTime(),nodes[k].GetAttribute('DICOM.instanceUIDs')) for k in fresh)
            if state!=self.stable:
                self.stable=state
                return
            import qt
            modal=getattr(qt.QApplication,"activeModalWidget",None)
            if (modal() if callable(modal) else modal):return
            self.stop()
            try:
                if self.browser and hasattr(self.browser,'closeBrowser'):self.browser.closeBrowser()
            except Exception:
                logging.debug('DICOM browser already closed',exc_info=True)
            slicer.util.selectModule('LithoQuant')
            w=self.w
            if fixed and fixed.GetScene():
                slicer.util.setSliceViewerLayers(background=fixed,foreground=None,label=None)
            if len(fresh)!=1:raise ValueError('Wczytaj tylko jedną serię TK / Load just one CT series')
            selected=nodes[next(iter(fresh))]
            incoming=identity(selected,slicer.dicomDatabase)
            if delayed:
                if (not fixed or not fixed.GetScene() or report is not w.report or not w.vol.currentNode()
                        or fixed.GetID()!=w.vol.currentNode().GetID() or fixed.GetID()!=w.volumeId
                        or fixed.GetImageData().GetMTime()!=report['mtime']
                        or fixed.GetAttribute('DICOM.instanceUIDs')!=w.measuredUIDs):
                    raise ValueError('Powtórz pomiar / Repeat measurement')
                validate_pair(identity(fixed,slicer.dicomDatabase),incoming)
                self.plan=None
                selected.SetAttribute('LithoQuant.Delayed','1')
                try:
                    w.scene3d.ukm.preview(selected)
                finally:
                    w.focusResult(report)
            else:
                self.plan=None
                w.vol.setCurrentNode(selected)
                w.confirm.checked=False
                w.guiding=True
                w.guideStep(False)
                slicer.util.setSliceViewerLayers(background=selected,foreground=None,label=None)
                slicer.util.resetSliceViews()
        except Exception as exc:
            self.stop()
            logging.exception('LithoQuant DICOM')
            slicer.util.selectModule('LithoQuant')
            slicer.util.errorDisplay(str(exc))
