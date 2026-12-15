"""Combine the cumulative compute guard with each hour of retained storage."""
import datetime as dt,json,sys
from decimal import Decimal as D
from pathlib import Path
if not __debug__:raise RuntimeError("checks require assertions")
root=Path(sys.argv[1])
runs=json.loads((root/'attempts.json').read_text(),parse_float=D)
bill=json.loads((root/'storage.json').read_text(),parse_float=D)
guard=D('0.065')
def hour(iso):return int(dt.datetime.fromisoformat(iso.replace('Z','+00:00')).timestamp()//3600)
first=hour(bill['provisioned'])
when=sys.argv[2] if len(sys.argv)>2 else dt.datetime.now(dt.timezone.utc).isoformat(timespec='seconds')
last=hour(when)
assert bill['GB']==300 and last>=max(hour(bill['as_of']),hour(runs[-1]['end']))
assert all((r['absent'] or (r.get('stopped') and r['idle_s']==1200)) and r['retained'] for r in runs)
hours={i:D(0) for i in range(first,last+1)}
for r in bill['rows']:hours[hour(r['startTime'])]+=D(r['totalAmount'])
reserve=sum(max(guard,a) for a in hours.values())
compute=max(max(r['compute_usd'],r['reconciled_usd'],r['guarded_usd']) for r in runs)
left=50-reserve-compute
print('as of',when,'UTC buckets',len(hours),'posted storage',sum(hours.values()))
print('compute guard',compute,'storage guard',reserve,'total',compute+reserve,'remaining',left)
print('additional full hours at current guard with no other costs',max(0,int(left//guard)))
