import json, sys, collections, statistics as st
p = sys.argv[1]
d = json.load(open(p))
print({k: (v if k!='vessels' else len(v)) for k,v in d.items()})
vs = d['vessels']
print("vessel keys:", list(vs[0].keys()))
print("pos sample:", vs[0]['positions'][:2])
types = collections.Counter(v['ship_type'] for v in vs)
print("ship_type top:", types.most_common(15))
tank = [v for v in vs if v['ship_type'] is not None and 80 <= int(v['ship_type']) <= 89]
print("tankers:", len(tank))
npos = [len(v['positions']) for v in vs]
print("positions total", sum(npos), "median/vessel", st.median(npos))
# quality checks
bad = collections.Counter()
for v in vs:
    for q in v['positions']:
        if q['sog'] is None or q['sog'] >= 102.3: bad['sog_na']+=1
        if q['cog'] is None or q['cog'] >= 360: bad['cog_na']+=1
        if q['heading'] is None or q['heading'] == 511: bad['hdg_511']+=1
        if q['rot_raw'] is None or q['rot_raw'] == -128: bad['rot_na']+=1
        if not (40.8 < q['lat'] < 41.4 and 28.8 < q['lon'] < 29.4): bad['out_bbox']+=1
    if v['length_m'] in (None,0): bad['no_len']+=1
    if v['draft_m'] in (None,0): bad['no_draft']+=1
print("quality:", dict(bad))
lat=[q['lat'] for v in vs for q in v['positions']]; lon=[q['lon'] for v in vs for q in v['positions']]
print("bbox", min(lat),max(lat),min(lon),max(lon))
for v in tank[:5]:
    print({k:v[k] for k in v if k!='positions'}, len(v['positions']))
dt=[b['ts']-a['ts'] for v in tank for a,b in zip(v['positions'],v['positions'][1:])]
if dt: print("tanker dt median", st.median(dt), "max", max(dt))
