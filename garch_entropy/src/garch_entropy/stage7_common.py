"""Stage7 local immutable input verification and cached portfolio context."""
from pathlib import Path
import hashlib
import pandas as pd
import numpy as np
from .stage6_common import manifest as old_manifest,load_contexts,OUT as OLD6,ASSETS,SYMS
OUT=Path('research_results_stage7')
def setup():
    OUT.mkdir(exist_ok=True);(OUT/'.gitignore').write_text('*\n!.gitignore\n',encoding='utf8')
def manifest():
    old=old_manifest()
    files=list(OLD6.rglob('*'))+list(Path('src/garch_entropy').glob('stage6*.py'))+list(Path('tests').glob('test_stage6*.py'))+[Path('STAGE6_README.md')]
    rows=[]
    for f in sorted(set(files)):
        if f.is_file():rows.append(dict(path=f.as_posix(),bytes=f.stat().st_size,sha256=hashlib.sha256(f.read_bytes()).hexdigest()))
    return pd.concat([old,pd.DataFrame(rows)],ignore_index=True).sort_values('path').reset_index(drop=True)
if __name__=='__main__':
    setup();h=manifest();h.to_csv(OUT/'input_manifest.csv',index=False)
    close,c=load_contexts()
    print('immutable input files',len(h),'cohorts',len(c),'hard Q',sum(x['coverage'] for x in c),'days',sum(len(close.loc[x['execution']:x['end']])-1 for x in c),flush=True)
