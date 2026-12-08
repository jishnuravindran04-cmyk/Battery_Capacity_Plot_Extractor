#!/usr/bin/env python3
"""Click axes and legend swatches to make/revise a per-paper extraction profile."""
import argparse,json
from pathlib import Path
import matplotlib.pyplot as plt
from PIL import Image
from extract import sha256

def main():
 p=argparse.ArgumentParser(description=__doc__)
 p.add_argument('image',help='Native embedded-image PNG saved by extract.py')
 p.add_argument('--pdf',required=True);p.add_argument('--page',required=True,type=int)
 p.add_argument('--image-index',required=True,type=int)
 p.add_argument('--id',required=True);p.add_argument('--profiles',default='my_profiles.json')
 p.add_argument('--x-kind',choices=['cycles','time'],required=True)
 p.add_argument('--x-unit',required=True);p.add_argument('--y-unit',required=True)
 a=p.parse_args()
 if a.image_index<0:p.error('This editor currently supports embedded images only (index >= 0)')
 im=Image.open(a.image);fig,ax=plt.subplots(figsize=(13,9));ax.imshow(im)
 def click(title,n):
  ax.set_title(title);fig.canvas.draw_idle();pts=plt.ginput(n,timeout=0)
  if len(pts)!=n:raise SystemExit('Cancelled; profile not saved')
  return pts
 corners=click('Click TOP LEFT and BOTTOM RIGHT corners of the plot axes',2)
 xcal=[];ycal=[]
 for axis,cal in [('x',xcal),('y',ycal)]:
  for i in range(2):
   pt=click(f'Click {axis}-axis labelled tick {i+1} (widely separated ticks)',1)[0]
   val=float(input(f'Numeric value of {axis} tick {i+1}: '));cal.append([pt[0 if axis=='x' else 1],val])
 curves=[]
 while True:
  label=input('Curve ID to sample from legend (blank to finish; blank initially uses colour families): ').strip()
  if not label:break
  x,y=click(f'Click the CENTRE of the legend line for {label}',1)[0]
  curves.append({'id':label,'swatch':[round(x),round(y)]})
 excludes=[]
 while input('Exclude an inset/legend/annotation rectangle? [y/N] ').lower()=='y':
  pts=click('Click TOP LEFT and BOTTOM RIGHT of excluded region',2)
  excludes.append([round(v) for pt in pts for v in pt])
 profile={'id':a.id,'page':a.page,'image_index':a.image_index,'box':[round(v) for pt in corners for v in pt],
  'x_calibration':xcal,'y_calibration':ycal,'x_kind':a.x_kind,'x_unit':a.x_unit,'y_unit':a.y_unit,
  'curves':curves,'exclude':excludes,'calibration_source':'user clicked ticks and legend','status':'needs_review'}
 target=Path(a.profiles);data=json.loads(target.read_text()) if target.exists() else {}
 key=sha256(Path(a.pdf));specs=data.setdefault(key,[])
 specs[:]=[s for s in specs if s['id']!=a.id];specs.append(profile)
 target.write_text(json.dumps(data,indent=2));print('Saved',target);plt.close(fig)

if __name__=='__main__':main()
