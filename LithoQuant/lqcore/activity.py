"""One transient status window per confirmed study. All Qt work stays on the UI thread."""
import time
from concurrent.futures import ThreadPoolExecutor
from queue import SimpleQueue
from . import language

def compute(fn,*args,log=None):
    """Only for array/file operations. Relay any log callbacks to the main thread."""
    import qt,slicer
    messages=SimpleQueue()
    with ThreadPoolExecutor(max_workers=1) as pool:
        future=pool.submit(fn,*args,**({'log':messages.put} if log else {}))
        while True:
            done=future.done()
            while not messages.empty():
                log(messages.get())
            if done:return future.result()
            slicer.app.processEvents(qt.QEventLoop.ExcludeUserInputEvents)
            time.sleep(.045)

class Activity:
    def __init__(self,delayed,segment,recalculate=False):
        import qt,slicer
        self.start=time.monotonic()
        self.en=language.english
        self.steps={} if recalculate else {'native':('Wczytywanie TK bez kontrastu','Loading noncontrast CT')}
        if delayed:self.steps['delayed']=('Wczytywanie fazy opóźnionej','Loading delayed CT')
        if segment:self.steps['organs']=('Segmentacja narządów','Organ segmentation')
        self.steps.update(stones=('Pomiar złogów i gęstości','Stone volume and attenuation'),
                          results=('Zapis wyników i wizualizacja 3D','Saving results and preparing 3D view'))
        if delayed:self.steps.update(right=('Rekonstrukcja UKM · prawa nerka','Collecting system · right kidney'),
                                     left=('Rekonstrukcja UKM · lewa nerka','Collecting system · left kidney'))
        self.window=qt.QDialog(slicer.util.mainWindow())
        self.window.setWindowFlags(qt.Qt.Dialog | qt.Qt.CustomizeWindowHint | qt.Qt.WindowTitleHint)
        self.window.windowTitle='LithoQuant'
        self.window.setMinimumWidth(440)
        layout=qt.QVBoxLayout(self.window)
        layout.setContentsMargins(24,18,24,18)
        layout.setSpacing(12)
        self.title=qt.QLabel()
        self.title.setStyleSheet('font-size:17px;font-weight:bold')
        self.bar=qt.QProgressBar()
        self.bar.setRange(0,len(self.steps))
        self.bar.setTextVisible(False)
        self.bar.setFixedHeight(16)
        self.bar.setStyleSheet('QProgressBar{background:#dce7ea;border:0px;border-radius:6px} QProgressBar::chunk{background:#008477;border-radius:6px}')
        self.status=qt.QLabel()
        for item in (self.title,self.bar,self.status):layout.addWidget(item)
        self.timer=qt.QTimer(self.window)
        self.timer.connect('timeout()',self.tick)
        self.timer.setInterval(300)
        self.index=0

    def tick(self):
        if self.window is None:return
        t=time.monotonic()-self.start
        label='Stage' if self.en else 'Etap'
        busy='Working' if self.en else 'Trwa analiza'
        self.status.text=f'{label} {self.index+1}/{len(self.steps)}     ·     {int(t)//60:02d}:{int(t)%60:02d}     ·     {busy}'+'.'*(1+int(t*3)%3)

    def stage(self,key):
        if self.window is None or key not in self.steps:return
        import qt,slicer
        self.index=list(self.steps).index(key)
        self.title.text=self.steps[key][int(self.en)]
        self.bar.setRange(0,len(self.steps) if self.index else 0)
        self.bar.setValue(self.index)
        self.tick()
        self.timer.start()
        self.window.show()
        self.window.repaint()
        slicer.app.processEvents(qt.QEventLoop.ExcludeUserInputEvents)

    def close(self):
        if self.window is None:return
        self.timer.stop()
        self.window.hide()
        self.window.deleteLater()
        self.window=None

class ImportActivity(Activity):
    """Report stages and real counts without estimating the size of the disc."""
    def __init__(self):
        super().__init__(False,False)
        self.steps={
            'scan':('Sprawdzanie plików DICOM','Checking DICOM files'),
            'preview':('Przygotowywanie podglądów TK','Preparing CT previews'),
            'index':('Importowanie wybranych serii TK','Importing selected CT series'),
            'verify':('Sprawdzanie kompletności serii','Checking series completeness')}
        self.detail=''
        self.nextUpdate=0

    def tick(self):
        if self.window is None:return
        elapsed=int(time.monotonic()-self.start)
        label='Stage' if self.en else 'Etap'
        self.status.text=f'{label} {self.index+1}/{len(self.steps)}     ·     {elapsed//60:02d}:{elapsed%60:02d}     ·     {self.detail}'

    def update(self,key,count=0,total=None):
        if self.window is None:return
        if key=='pause':
            self.timer.stop()
            self.window.hide()
            return
        if key=='scan' and count and time.monotonic()<self.nextUpdate:return
        self.nextUpdate=time.monotonic()+.12
        if key=='preview':
            self.detail=('Series' if self.en else 'Serie')+f' {count}/{total}'
        elif key=='verify':
            self.detail='Checking series' if self.en else 'Kontrola serii'
        else:
            self.detail=('Files' if self.en else 'Pliki')+f' {count}'
        if key=='preview' and count and total:
            import qt,slicer
            self.bar.setValue(total+count)
            self.tick()
            slicer.app.processEvents(qt.QEventLoop.ExcludeUserInputEvents)
            return
        self.stage(key)
        if key=='preview' and total:
            self.bar.setRange(0,4*total)
            self.bar.setValue(total+count)
