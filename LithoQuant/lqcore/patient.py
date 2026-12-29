"""Read only identifiers attached to the measured CT, never the active DICOM browser."""
from datetime import datetime
import re

TAGS=('0010,0010','0010,0030','0010,0040','0010,1010','0008,0020','0010,0020','0020,000D','0020,000E')
HEADERS=('Imię','Nazwisko','Wiek w dniu TK (lata)','Płeć DICOM','Data urodzenia','Data TK','Wiek DICOM')
EN=('Given name','Family name','Age at CT (years)','DICOM sex','Date of birth','CT date','DICOM age')
MISSING='Brak wiarygodnych danych DICOM. Wczytaj oryginalną serię TK przez moduł DICOM.'
MIXED='Niespójne dane DICOM. Sprawdź serię i pacjenta.'
def date(s):
    if re.fullmatch(r'[0-9]{8}',s):
        try:return datetime.strptime(s,'%Y%m%d').date()
        except ValueError:pass

def read(vol,db):
    ids=(vol.GetAttribute('DICOM.instanceUIDs') or '').split()
    if not ids:raise ValueError(MISSING)
    first=None
    for uid in dict.fromkeys(ids):
        path=db.fileForInstance(uid)
        if not path or str(db.fileValue(path,'0008,0018')).strip()!=uid:raise ValueError(MISSING)
        values=tuple(str(db.fileValue(path,t) or '').strip() for t in TAGS)
        if not all(values[-2:]):raise ValueError(MISSING)
        if first is None:first=values
        if first!=values:raise ValueError(MIXED)
    name,dob,sex,age,day,*_=first
    family,given,middle=(name.split('=')[0].split('^')+['',''])[:3]
    given=' '.join((given,middle)).strip()
    if not (family or given) or '\ufffd' in name:raise ValueError(MISSING)
    birth,scan=date(dob),date(day)
    if birth and scan and birth>scan:raise ValueError(MIXED)
    raw=age if re.fullmatch('[0-9]{3}[DWMY]',age) else ''
    years=''
    if birth and scan:
        years=str(scan.year-birth.year-int((scan.month,scan.day)<(birth.month,birth.day)))
    elif raw.endswith('Y'):years=str(int(raw[:-1]))
    return (given,family.strip(),years,sex,birth.isoformat() if birth else '',scan.isoformat() if scan else '',raw)

def safe(x):
    x=' '.join(x.split())
    return "'"+x if x.startswith(('=','+','-','@')) else x
