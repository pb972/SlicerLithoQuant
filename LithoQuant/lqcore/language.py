"""Presentation and CSV localization. Internal keys and file references stay fixed."""
import csv,json,re
from pathlib import Path
english=False
_words=json.loads(Path(__file__).with_name('english.json').read_text(encoding='utf-8'))
_pattern=re.compile('|'.join((r'(?<!\w)' if k[0].isalnum() else '')+re.escape(k)+(r'(?!\w)' if k[-1].isalnum() else '') for k in sorted(_words,key=len,reverse=True)))
def tr(value):
    if not english or not isinstance(value,str):return value
    value=_pattern.sub(lambda m:_words[m.group()],value)
    return re.sub(r'(?<=\d),(?=\d)', '.',value)

class Writer:
    def __init__(self,stream,delimiter=';',patient_data=None,extra=None):
        self.extra=extra
        self.patient_data=patient_data
        self.writer=csv.writer(stream,delimiter=delimiter)
        self.header=True
    def writerow(self,row):
        if english:
            row=[v if not self.header and (i==0 or i==15) else tr(v) for i,v in enumerate(row)]
        if self.extra:row=list(row)+self.extra[0 if self.header else 1]
        if self.patient_data:
            from . import patient
            fields=(patient.EN if english else patient.HEADERS) if self.header else tuple(map(patient.safe,self.patient_data))
            row=list(row)+list(fields)
        self.header=False
        return self.writer.writerow(row)
