#!/usr/bin/env python3
"""Render saved hydrostatic checkpoints with VisPy; no integration or restart."""
from pathlib import Path
import argparse,json,hashlib,subprocess
import numpy as np
ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--root',type=Path,required=True);a=ap.parse_args();root=a.root.resolve()
coord=Path('/tmp/warpsph-gpu-coordination/acsph-status.json')
coord.write_text(json.dumps(dict(active=True,work='Hydrostatic saved-checkpoint VisPy rendering only',historicalPausedPid=979363))+'\n')
from warpSPHBootstrap import bootstrap
bootstrap(precision='float32')
import torch
from vispy import app,scene
from matplotlib import colormaps
import imageio.v2 as imageio
app.use_app('egl');canvas=scene.SceneCanvas(size=(1280,740),show=False,bgcolor='white')
grid=canvas.central_widget.add_grid(spacing=8)
title=scene.Label('',color='black',font_size=12);title.height_max=65;grid.add_widget(title,row=0,col=0,col_span=2)
markers=[]
for i,text in enumerate(('Speed: fixed 0–0.05 m/s','Pressure: fixed 0–5 (rho0 = 1)')):
 label=scene.Label(text,color='black',font_size=12);label.height_max=30;grid.add_widget(label,row=1,col=i)
 view=grid.add_view(row=2,col=i,border_color='#999');view.camera=scene.PanZoomCamera(aspect=1)
 view.camera.set_range(x=(-.56,.56),y=(-.56,.56),margin=.02)
 wall=np.array([[-.5,.5],[-.5,-.5],[.5,-.5],[.5,.5]],np.float32);scene.visuals.Line(pos=wall,color='#444444',width=1,parent=view.scene)
 markers.append(scene.visuals.Markers(parent=view.scene,antialias=0))
footer=scene.Label('Saved full-checkpoint frames; nonuniform physical-time spacing; no interpolation.',color='black',font_size=10);footer.height_max=28;grid.add_widget(footer,row=3,col=0,col_span=2)
summary=json.loads((root/'summary.json').read_text());dest=root/'videos';dest.mkdir(exist_ok=True);receipts=[]
for row in summary:
 paths=sorted((root/row['id']).glob('checkpoint-*.pt'))
 if not paths:continue
 frames=[];video=dest/(row['id']+'.mp4')
 with imageio.get_writer(video,fps=12,codec='libx264',quality=8,macro_block_size=2) as writer:
  for path in paths:
   data=torch.load(path,map_location='cpu',weights_only=False);st=data['system']['state'];keep=st.kinds!=2;f=st.kinds[keep]==0
   x=st.positions[keep].numpy();speed=st.velocities[keep].norm(dim=-1).numpy();p=st.pressures[keep].numpy()
   for marker,colors in zip(markers,(colormaps['viridis'](np.clip(speed/.05,0,1)),colormaps['coolwarm'](np.clip(p/5,0,1)))):
    colors[~f]=[.6,.6,.6,1];marker.set_data(x.astype('f4'),face_color=colors.astype('f4'),edge_width=0,size=3.4)
   title.text=f"{row['id']} | Warp FP32, BDF2 / SSPRK3 | t = {float(data['system']['t']):.6f}s\n{row['status']} | same stopping targets −5.5 / −4.5 | max speed {speed[f].max():.5f}m/s"
   frame=canvas.render()
   for unused in range(12):writer.append_data(frame)
   frames.append(dict(checkpoint=path.name,time=float(data['system']['t']),step=data['step']))
   if path==paths[-1]:imageio.imwrite(dest/(row['id']+'-final.png'),frame)
 probe=json.loads(subprocess.check_output(['ffprobe','-v','error','-count_frames','-select_streams','v:0','-show_entries','stream=width,height,nb_read_frames','-show_entries','format=duration','-of','json',str(video)],text=True))
 assert int(probe['streams'][0]['nb_read_frames'])==12*len(paths)
 subprocess.run(['ffmpeg','-v','error','-i',str(video),'-f','null','-'],check=True,capture_output=True)
 receipts.append(dict(id=row['id'],video=str(video),frames=frames,probe=probe,decodedEveryFrame=True,sha256=hashlib.sha256(video.read_bytes()).hexdigest()))
 print('VIDEO',row['id'],len(paths),'checkpoint frames',flush=True)
canvas.close();(dest/'manifest.json').write_text(json.dumps(receipts,indent=2)+'\n')

coord.write_text(json.dumps(dict(active=False,gpuLockReleased=True,work='Hydrostatic ablation and videos finished',historicalPausedPid=979363))+'\n')
