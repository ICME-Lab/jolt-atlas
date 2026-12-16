"""Run the independent GSM8K decoder and exact interval check on three arms."""
from pathlib import Path
audit=Path(__file__).resolve().parents[1]/'quality-confirm'/'audit.py'
source=audit.read_text().replace('len(d)==7441 and len(a)==24 and len(s)==7',
              "len(d)==3189 and len(a)==12 and len(s)==3")
source=source.replace("if r['mode']==arm and r['judge']=='eligible'",
                      "if r['mode']==arm and r['reference']=='base' and r['judge']=='eligible'")
exec(compile(source,str(audit),'exec'))
