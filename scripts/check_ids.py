import json, sys
a = json.load(open(sys.argv[1])); b = json.load(open(sys.argv[2]))
end = a['vessels']; start = b['vessels']
A = {v['track_id']: v for v in end}; B = {v['track_id']: v for v in start}
common = set(A) & set(B)
print("ids day1", len(A), "day2", len(B), "common", len(common))
print("id range day1", min(A), max(A), "day2", min(B), max(B))
# continuity at midnight for common ids
cont = 0; n = 0
for t in list(common):
    pa = A[t]['positions']; pb = B[t]['positions']
    if pa and pb and pa[-1]['ts'] > 86400*0 and pb[0]['ts'] - pa[-1]['ts'] < 600:
        n += 1
        d = abs(pa[-1]['lat']-pb[0]['lat']) + abs(pa[-1]['lon']-pb[0]['lon'])
        if d < 0.01 and A[t]['length_m'] == B[t]['length_m']: cont += 1
print("near-midnight pairs", n, "spatially continuous+same length", cont)
