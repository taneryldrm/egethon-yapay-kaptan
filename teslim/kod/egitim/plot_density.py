import sys, pandas as pd, numpy as np, matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path
P = Path(sys.argv[1]); out = sys.argv[2]
st = pd.read_parquet(P/"vessels_static.parquet")
tk = st[(st.ship_type>=80)&(st.ship_type<=89)&(st.length_m>=100)][["date","track_id"]]
dfs=[]
for f in sorted((P/"traffic").glob("*.parquet"))[:15]:
    d=f.stem[4:]; ids=set(tk[tk.date==d].track_id)
    x=pd.read_parquet(f,columns=["track_id","lat","lon"]); dfs.append(x[x.track_id.isin(ids)])
x=pd.concat(dfs)
fig,ax=plt.subplots(figsize=(8,10))
ax.hist2d(x.lon,x.lat,bins=[500,600],range=[[28.95,29.20],[40.95,41.27]],cmap="magma",norm=matplotlib.colors.LogNorm())
for la in [41.015,41.20]: ax.axhline(la,color="c",lw=.6)
ax.set_xticks(np.arange(28.95,29.21,.025)); ax.set_yticks(np.arange(40.95,41.28,.025)); ax.grid(alpha=.3)
plt.savefig(out,dpi=110,bbox_inches="tight"); print(len(x))
