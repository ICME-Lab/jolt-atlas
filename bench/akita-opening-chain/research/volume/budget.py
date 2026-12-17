"""Count past and active volume hours separately, including any overlap."""
import datetime as dt, json, sys
from decimal import Decimal as D
from pathlib import Path

if not __debug__:
    raise RuntimeError("checks require assertions")
root = Path(sys.argv[1])
def read(p):
    return json.loads((root/p).read_text(), parse_float=D)
def hour(iso):
    return int(dt.datetime.fromisoformat(iso.replace('Z', '+00:00')).timestamp() // 3600)

when = sys.argv[2] if len(sys.argv) > 2 else dt.datetime.now(dt.timezone.utc).isoformat(timespec='seconds')
last = hour(when)
runs = read('attempts.json')
assert last >= hour(runs[-1]['end'])
assert all((r['absent'] or (r.get('stopped') and r['idle_s'] == 1200)) and r['retained'] for r in runs)
reserve = active = D(0)
for file, size, guard in [('storage.json', 300, D('0.065')), ('storage-50.json', 50, D('0.012'))]:
    bill = read(file)
    assert bill['GB'] == size and last >= hour(bill['as_of'])
    final = hour(bill['retired']) if 'retired' in bill else last
    if 'retired' not in bill:
        active += guard
    assert hour(bill['provisioned']) <= final <= last
    hours = {i:D(0) for i in range(hour(bill['provisioned']),final+1)}
    for row in bill['rows']:
        i = hour(row['startTime'])
        hours[i] = hours.get(i,D(0)) + D(row['totalAmount'])
    reserve += sum(max(guard,a) for a in hours.values())
    print('GB', size, 'UTC buckets', len(hours), 'posted storage', sum(hours.values()))
compute = max(max(r['compute_usd'], r['reconciled_usd'], r['guarded_usd']) for r in runs)
left = 50 - reserve - compute
print('as of', when, 'compute guard', compute, 'storage guard', reserve, 'total', compute + reserve, 'remaining', left)
if active:
    print('additional full hours at current guard with no other costs', max(0,int(left//active)))
