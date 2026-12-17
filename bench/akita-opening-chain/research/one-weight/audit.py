"""Independent decoding and exact percentile checks on both references."""
from pathlib import Path
file=Path(__file__).resolve().parents[1]/'quality-confirm'/'audit.py'
source=file.read_text().replace('len(d)==7441 and len(a)==24 and len(s)==7',
                              'len(d)==5315 and len(a)==28 and len(s)==5')
for target in ('base','once24'):
    text=source.replace("if r['mode']=='base'","if r['mode']=="+repr(target)).replace(
        "if arm=='base':continue","if arm in ('base',"+repr(target)+"):continue").replace(
        "if r['mode']==arm and r['judge']=='eligible'",
        "if r['mode']==arm and r['reference']=="+repr(target)+" and r['judge']=='eligible'").replace(
        "base[int(x['item'])]['correct']","base[int(x['item'])]['eligible']")
    exec(compile(text,str(file),'exec'),{})
