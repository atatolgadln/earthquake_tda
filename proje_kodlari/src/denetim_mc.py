import sys; sys.path.insert(0,'src')
import numpy as np, pandas as pd, hazirlik as hz
from mc_gk import mc_summary
d=hz.read_raw(); d=d[~d.source.str.contains('lead')&(d.time>='2015-01-01')&(d.mag>=1.0)].copy()
d['x'],d['y']=hz.project(d.lon,d.lat); d=d[hz.in_domain(d.x,d.y)]
d['win']=d.time.dt.year.astype(str)+np.where(d.time.dt.month<=6,'-H1','-H2')
pil=pd.read_csv('tables/pilot_stage4_windows_2015_2025.csv').set_index('window')
rows=[]
for w,g in d.groupby('win'):
    s=mc_summary(g.mag.values); rows.append({'win':w,'MAXC':s['MAXC+0.2'],'MAXC_p':pil.loc[w,'Mc_MAXC+0.2'],'G90':s['GFT90'],'G90_p':pil.loc[w,'Mc_GFT90'],'G95':s['GFT95'],'G95_p':pil.loc[w,'Mc_GFT95']})
print(pd.DataFrame(rows).to_string(index=False))
