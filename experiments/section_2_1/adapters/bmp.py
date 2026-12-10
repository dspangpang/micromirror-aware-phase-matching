"""Apply the original continuous-run raster crop to the stock eight-bit capture entry."""
import sys,json
from pathlib import Path
import bpy
args=sys.argv[sys.argv.index('--')+1:]
sim=Path(args[args.index('--simulator')+1]);req=Path(args[args.index('--request')+1])
sys.path[:0]=[str(sim/'blender'),str(sim.parent/'code')]
import stereo_with_projector_parented as entry
import blender_capture
setup=entry.setup_render
def cropped(cfg):
 setup(cfg)
 meta=json.loads((req.parent/'roi.json').read_text());w,h=meta['resolution'];x0,y0,x1,y1=meta['crop']
 r=bpy.context.scene.render;assert [r.resolution_x,r.resolution_y]==[w,h]
 r.use_border=True;r.use_crop_to_border=True
 r.border_min_x=(x0+.125)/w;r.border_max_x=(x1+.125)/w;r.border_min_y=(h-y1+.125)/h;r.border_max_y=(h-y0+.125)/h
entry.setup_render=cropped
blender_capture.main()
