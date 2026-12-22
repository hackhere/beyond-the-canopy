"""Resume standard download jobs without duplicate Windows workers."""
import os, re, subprocess, sys, datetime
from canopy.data.download import ROOT
from canopy.data.status import main as inventory

jobs={
    'metadata':'download.py metadata',
    'esc50':'download.py esc50',
    'wgh':'download.py wgh',
    'unlabelled':'download.py wgh-unlabelled --limit 20',
    'caltech':'images.py caltech',
    'inaturalist':'images.py inaturalist',
    'swg':'images.py swg --per-class 40',
    'pairs':'pairs.py'
}
def main():
    os.chdir(ROOT)
    if os.name=='nt':
        query=r"""Get-CimInstance Win32_Process -Filter "Name='python.exe'" | Where-Object { $_.CommandLine -match '(images|download|pairs)(\.py)?' } | ForEach-Object { $_.CommandLine }"""
        commands=subprocess.check_output(['powershell.exe','-Command',query],text=True).replace('\\','/')
    else:
        commands=subprocess.check_output(['ps','-eo','args'],text=True)
    procs=[]
    (ROOT/'logs').mkdir(exist_ok=True)
    for name,cmd in jobs.items():
        prefix=cmd.split(' --')[0]
        script,_,arg=prefix.partition(' ')
        # Jobs started before the move ran as scripts/<name>.py; new ones run as -m canopy.data.<name>.
        if re.search(r'(scripts/'+re.escape(script)+r'|canopy\.data\.'+re.escape(script[:-3])+r')'+(r'\s+'+re.escape(arg) if arg else '')+r'(?:\s|$)',commands):
            print('Already running',prefix)
            continue
        if '--check' in sys.argv:
            print('Inactive',prefix)
            continue
        stamp=datetime.datetime.now().strftime('%Y%m%d-%H%M%S')
        logfile=ROOT/'logs'/f'{name}-{stamp}.log'
        with logfile.open('w') as log:
            script,*rest=cmd.split()
            proc=subprocess.Popen([sys.executable,'-u','-m','canopy.data.'+script[:-3],*rest],stdout=log,stderr=subprocess.STDOUT)
        print('Started',name,proc.pid,logfile,flush=True)
        procs.append(proc)
    inventory()
    if procs:
        print('Keep this terminal open for transfers. Re-run to resume interruptions.',flush=True)
        codes=[p.wait() for p in procs]
        inventory()
        if any(codes):sys.exit('Some transfers failed. Inspect logs and rerun the failed sources.')

if __name__=='__main__':main()
