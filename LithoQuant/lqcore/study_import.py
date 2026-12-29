"""One disposable, link-only index per study. Never initialize or clear a user database."""
import logging
import re
import os
import tempfile
from pathlib import Path


_INDEX = re.compile(r'dicomdir(?:[._-]?[0-9]+)?(?:\.dcm)?', re.I)


def optical_roots():
    if os.name != 'nt':
        return []
    import ctypes
    api = ctypes.WinDLL('kernel32', use_last_error=True)
    mask = api.GetLogicalDrives()
    return [chr(65+i)+':/' for i in range(26) if mask & (1 << i)
            and api.GetDriveTypeW(chr(65+i)+':'+chr(92)) == 5]


def choose_root(roots, desktop):
    first = None
    for root in roots:
        try:
            with os.scandir(root) as files:
                for entry in files:
                    if _INDEX.fullmatch(entry.name) or entry.name.upper() in ( 'DICOM', 'IMAGE', 'IMAGES'):
                        return str(root)
            if first is None:
                first = str(root)
        except OSError:
            continue
    return first or desktop


def start_folder():
    import qt
    desktop = qt.QStandardPaths.writableLocation(qt.QStandardPaths.DesktopLocation)
    try:
        return choose_root(optical_roots(), desktop)
    except OSError:
        return desktop


# Scan every potential study branch, including sibling folders for other phases.
_IMAGE_DIRS = {'image', 'images', 'dicom'}
_SUPPORT_DIRS = {
    'cdviewer', 'weasis', 'viewer-mac.app', 'dicomviewer', 'radiantviewer',
    'czytaj_mnie_pliki', 'licencje', 'licenses', 'documentation', 'dokumentacja',
    'materiały', 'materialy', '__macosx', 'system volume information', '$recycle.bin',
}
_SUPPORT_TYPES = (
    '.exe', '.dll', '.inf', '.ini', '.html', '.htm', '.js', '.jar', '.pdf',
    '.txt', '.bat', '.scpt', '.scptd', '.applescript', '.dylib', '.class',
    '.css', '.ico', '.lnk', '.cmd', '.msi', '.chm', '.rtf', '.jnlp',
)


def _media_files(folder):
    def failed(error):
        raise error
    for root, dirs, files in os.walk(folder, onerror=failed, followlinks=False):
        dirs[:] = sorted(
            (d for d in dirs if d.casefold() not in _SUPPORT_DIRS
             and not d.casefold().endswith(('.app', '.scptd'))),
            key=lambda d: (d.casefold() not in _IMAGE_DIRS, d.casefold()))
        for name in files:
            if name.casefold() == 'dicomdir' or name.casefold().endswith(_SUPPORT_TYPES):
                continue
            yield os.path.join(root, name)


def _header(path, tags):
    import pydicom
    # Keep extensionless images and raw datasets supported by alpha 24.
    with open(path, 'rb') as stream:
        prefix = stream.read(132)
        part10 = prefix[128:] == b'DICM'
        raw = prefix[:2] in (b'\x08\x00', b'\x00\x08', b'\x02\x00')
        named = path.casefold().endswith(('.dcm', '.dicom'))
        if not part10 and not raw:
            if named:
                raise ValueError('Nieczytelny DICOM / Unreadable DICOM')
            return None
        stream.seek(0)
        ds = pydicom.dcmread(stream, specific_tags=tags, stop_before_pixels=True,
                             force=not part10)
        # Media Storage Directory Storage has no CT image attributes.
        if getattr(getattr(ds, 'file_meta', None), 'MediaStorageSOPClassUID', '') == '1.2.840.10008.1.3.10':
            return None
        if not ds.get('Modality') and not ds.get('SOPInstanceUID') and (named or part10):
            if (_INDEX.fullmatch(os.path.basename(path))
                    and not getattr(ds.file_meta, 'MediaStorageSOPClassUID', None)
                    and not any(ds.get(k) for k in ('Rows', 'Columns', 'SeriesInstanceUID', 'StudyInstanceUID'))):
                return None
            raise ValueError('Niepełny nagłówek DICOM / Incomplete DICOM header')
        return ds


def choose_study(options):
    import qt, slicer
    from .language import english
    dlg = qt.QDialog(slicer.util.mainWindow())
    dlg.setWindowTitle("LithoQuant · " + ("Select CT study" if english else "Wybierz badanie TK"))
    layout = qt.QVBoxLayout(dlg)
    layout.addWidget(qt.QLabel("Check the patient and date. Select one study." if english else
                               "Sprawdź dane pacjenta i datę. Wybierz jedno badanie."))
    table = qt.QTableWidget(len(options), 7)
    table.setHorizontalHeaderLabels(
        ["Patient", "Patient ID", "Date", "Study", "3D series", "Images", "Study UID"] if english else
        ["Pacjent", "ID pacjenta", "Data", "Opis badania", "Serie 3D", "Obrazy", "UID badania"])
    table.setEditTriggers(qt.QAbstractItemView.NoEditTriggers)
    table.setSelectionMode(qt.QAbstractItemView.SingleSelection)
    table.setSelectionBehavior(qt.QAbstractItemView.SelectRows)
    table.setSortingEnabled(False)
    for row, (key, meta, series, count) in enumerate(options):
        name, date, desc = meta
        if len(date)==8 and date.isdigit():
            date = f"{date[:4]}-{date[4:6]}-{date[6:]}"
        for col, value in enumerate((name.replace("^"," "), key[0], date, desc, series, count, key[1])):
            item = qt.QTableWidgetItem(str(value).strip() or "—")
            if not series:
                item.setFlags(qt.Qt.NoItemFlags)
            table.setItem(row,col,item)
    table.resizeColumnsToContents()
    for col, width in enumerate((210,130,115,260,90,90,160)):
        table.setColumnWidth(col,width)
    layout.addWidget(table)
    if any(not entry[2] for entry in options):
        layout.addWidget(qt.QLabel("Disabled studies have no regular 3D CT series." if english else
                                   "Wyszarzone badania nie mają spójnej serii 3D TK."))
    buttons = qt.QHBoxLayout()
    cancel = qt.QPushButton("Cancel" if english else "Anuluj")
    accept = qt.QPushButton("Import selected study" if english else "Importuj wybrane badanie")
    accept.setEnabled(False)
    buttons.addWidget(cancel)
    buttons.addWidget(accept)
    layout.addLayout(buttons)
    def selected():
        cells = table.selectedItems()
        return table.row(cells[0]) if cells else -1
    def changed():
        row = selected()
        accept.setEnabled(row >= 0 and bool(options[row][2]))
    table.connect("itemSelectionChanged()",changed)
    cancel.connect("clicked()",dlg.reject)
    accept.connect("clicked()",dlg.accept)
    dlg.resize(1120,350)
    try:
        code = dlg.exec_() if hasattr(dlg,'exec_') else dlg.exec()
        row = selected()
        return options[row][0] if code and row >= 0 and options[row][2] else None
    finally:
        dlg.deleteLater()


def inventory(folder, paths=None, candidates=None, chooser=None, progress=None):
    import pydicom
    tags = ['PatientID','StudyInstanceUID','SeriesInstanceUID','SOPInstanceUID',
            'SeriesNumber','Modality','ImageType','ImagePositionPatient','ImageOrientationPatient','NumberOfFrames','SeriesDescription','Rows','Columns','PixelSpacing','FrameOfReferenceUID','PatientName','StudyDate','StudyDescription']
    from . import phases
    studies = {}
    for n,path in enumerate(_media_files(folder),1):
        if progress:progress('scan',n-1)
        try:
            ds = _header(path, tags)
        except Exception as exc:
            relative = os.path.relpath(path, folder)
            raise RuntimeError(f'Błąd odczytu / Read error: {relative} ({type(exc).__name__}: {exc})') from exc
        if ds is None or ds.get('Modality') != 'CT' or phases.auxiliary(ds):
            continue
        study, group, uid = [str(ds.get(tag) or '').strip() for tag in tags[1:4]]
        if not all((study, group, uid)):
            raise ValueError('Brak identyfikatora TK / Missing CT UID')
        key = (str(ds.get('PatientID') or '').strip(), study)
        if key not in studies:
            meta = tuple(str(ds.get(t) or '').strip() for t in tags[-3:])
            studies[key] = (meta, {}, {}, {}, {})
        meta, raw, series, seen, files = studies[key]
        if uid in seen and seen[uid] != group:
            raise ValueError('Konflikt identyfikatorów DICOM / Conflicting DICOM IDs')
        if uid not in seen:
            phases.record(raw,ds,path)
            files[uid] = path
        seen[uid] = group
        series.setdefault(group, (str(ds.get('SeriesNumber','?')),set()))[1].add(uid)
    if not studies:
        raise ValueError('Nie znaleziono TK / No CT found')
    ready = {}
    options = []
    for key, (meta, raw, series, seen, files) in studies.items():
        stacks = {}
        valid = _validated(raw, series, stacks)
        ready[key] = valid, stacks, files
        options.append((key, meta, len(valid), sum(len(ids) for _,ids in valid.values())))
    if not any(item[2] for item in options):
        raise ValueError("Brak spójnych serii 3D TK / No regular CT stack")
    if len(options)>1 and progress:progress('pause')
    key = options[0][0] if len(options)==1 else (chooser or choose_study)(options)
    if key is None:
        return None
    valid, stacks, files = ready[key]
    if not valid:
        raise ValueError("Brak spójnych serii 3D TK / No regular CT stack")
    if paths is not None:
        paths.clear()
        paths.update((uid, files[uid]) for _,ids in valid.values() for uid in ids)
    if candidates is not None:
        candidates.clear()
        candidates.update(stacks)
    return valid


def _validated(raw, series, candidates):
    from . import phases
    valid={}
    rejected=[]
    for group,(number,ids) in series.items():
        rows=raw.get(group,[])
        stack=phases.stack(rows) if len(rows)==len(ids) else []
        if not stack:
            rejected.append(number)
            continue
        valid[group]=(number,ids)
        if candidates is not None:candidates[group]=stack
    if rejected:
        logging.warning("LQ: unsupported CT geometry / series: %s",rejected)
    return valid


def verify(db, series):
    problems = []
    for group, (number, expected) in series.items():
        found = set(db.instancesForSeries(group))
        if expected != found:
            problems.append('#%s  %d/%d  (+%d)' %
                            (number,len(found & expected),len(expected),len(found - expected)))
    if problems:
        raise ValueError('Niepełny import TK / Incomplete CT import\n'+'\n'.join(problems))


def active(db):
    return Path(str(db.databaseFilename)).resolve().parent if db.isOpen and db.databaseFilename else None


def discard(directory):
    # Only remove private index files. Never recursively delete copied images.
    try:
        for stem in ('ctkDICOM.sql','ctkDICOMTagCache.sql'):
            for suffix in ('','-shm','-wal','-journal'):
                (directory/(stem+suffix)).unlink(missing_ok=True)
        directory.rmdir()
    except OSError:
        logging.warning('LithoQuant: temporary DICOM index could not be fully removed')


class StudySession:
    def __init__(self):
        self.candidates = {}
        self.temp = self.original = self.browser = None

    def switch(self, directory):
        import qt, slicer
        settings = qt.QSettings()
        key = slicer.dicomDatabaseDirectorySettingsKey
        saved = settings.value(key)
        try:
            self.browser.setDatabaseDirectory(directory.as_posix())
            if active(slicer.dicomDatabase) != directory:
                raise RuntimeError('Nie zmieniono bazy DICOM / DICOM database switch failed')
        finally:
            if saved is None:
                settings.remove(key)
            else:
                settings.setValue(key,saved)

    def close(self, *args):
        import slicer
        if not self.temp:
            return
        current = active(slicer.dicomDatabase)
        if current is None or current == self.temp:
            self.switch(self.original)
        discard(self.temp)
        self.candidates = {}
        self.temp = self.original = self.browser = None

    def load(self, browser, folder, progress=None, *, select):
        import slicer
        paths = {}
        candidates = {}
        series = inventory(folder, paths, candidates, progress=progress)
        if series is None:
            return None
        # Select before switching databases. Preserve source order for optical media.
        selected = select(candidates, series)
        if not selected:
            return None
        native, delayed = selected
        if native not in series or delayed == native or (delayed is not None and delayed not in series):
            raise ValueError('Nieprawidłowy wybór faz / Invalid phase selection')
        series = {k:series[k] for k in selected if k is not None}
        candidates = {k:candidates[k] for k in series}
        wanted = set().union(*(ids for _,ids in series.values()))
        paths = {uid:path for uid,path in paths.items() if uid in wanted}
        if set(paths) != wanted:
            raise ValueError('Brak plików wybranej serii / Missing selected files')
        if progress:progress('index',len(paths))
        db = slicer.dicomDatabase
        previous = active(db)
        if previous is None:
            raise RuntimeError('Otwórz bazę DICOM / Open a DICOM database')
        old = self.temp
        original = self.original if old == previous else previous
        self.browser = browser
        fresh = Path(tempfile.mkdtemp(prefix='LQ_DICOM_',dir=slicer.app.temporaryPath)).resolve()
        try:
            self.switch(fresh)
            import ctk
            indexer = ctk.ctkDICOMIndexer()
            indexer.addListOfFiles(db, list(paths.values()), False)
            indexer.waitForImportFinished()
            if active(db) != fresh:
                raise RuntimeError('Zmieniono bazę / DICOM database changed')
            if progress:progress('verify')
            missing = [paths[uid] for group, (_, expected) in series.items()
                       for uid in expected.difference(db.instancesForSeries(group))]
            if missing:
                # A stale DICOMDIR may omit files that are physically present.
                import ctk
                indexer = ctk.ctkDICOMIndexer()
                try:
                    indexer.addListOfFiles(db, missing, False)
                    indexer.waitForImportFinished()
                except Exception:
                    logging.exception("LithoQuant: DICOM retry failed")
                if active(db) != fresh:
                    raise RuntimeError('Zmieniono bazę / DICOM database changed')
            try:
                verify(db, series)
            except ValueError as exc:
                from . import language
                ok = {uid:item for uid,item in series.items()
                      if set(db.instancesForSeries(uid)) == item[1]}
                if native not in ok:
                    raise
                numbers = ', '.join('#'+str(n) for n,_ in ok.values())
                prompt = (f"Skip incomplete series and import only {numbers}? Continue without the excretory phase?"
                          if language.english else
                          f"Pominąć niepełne serie i wczytać tylko {numbers}? Kontynuować bez fazy wydalniczej?")
                if progress:progress('pause')
                if not slicer.util.confirmYesNoDisplay(str(exc)+'\n\n'+prompt):
                    self.switch(previous)
                    discard(fresh)
                    return None
                if active(db) != fresh:
                    raise RuntimeError('Zmieniono bazę / DICOM database changed')
                if progress:progress('verify')
                # Keep excluded series out of the manual browser as well.
                clean = Path(tempfile.mkdtemp(prefix='LQ_DICOM_',dir=slicer.app.temporaryPath)).resolve()
                self.switch(clean)
                discard(fresh)
                fresh = clean
                series = ok
                candidates = {k:v for k,v in candidates.items() if k in series}
                indexer = ctk.ctkDICOMIndexer()
                indexer.addListOfFiles(db,[paths[u] for _,ids in series.values() for u in ids],False)
                indexer.waitForImportFinished()
                if active(db) != fresh:
                    raise RuntimeError('Zmieniono bazę / DICOM database changed')
                verify(db, series)
        except Exception:
            if active(db) in (None, fresh):
                self.switch(previous)
            if active(db) != fresh:
                discard(fresh)
            raise
        self.candidates = {uid:rows for uid,rows in candidates.items() if len(rows)==len(series[uid][1])}
        self.temp, self.original = fresh, original
        if old:
            discard(old)
        return len(series), sum(len(ids) for _,ids in series.values())
