import tkinter as tk
from tkinter import ttk, messagebox
import threading, time, queue, json, platform, subprocess, sys
from pathlib import Path
from collections import deque
import cv2
import numpy as np
from calibration import ball_position
from tracking import Tracker
from adaptive import detect_seed, color_seed
from recording import finalize_recording
import csv
from wizard import open_wizard, load
from PIL import Image, ImageTk
ROOT=Path(__file__).resolve().parent
OUT=ROOT/'captures'; OUT.mkdir(exist_ok=True)
class App:
 def __init__(self, root):
  self.root=root; root.title('ShotLab V0.2.3 | Adaptive Detection'); self.profile=load(); self.latest_raw=None; self.ai_info={}; root.geometry('1050x780')
  self.stop=threading.Event(); self.commands=queue.Queue(); self.frames=queue.Queue(1); self.events=queue.Queue(); self.worker=None; self.stats={}; self.ai_frames=queue.Queue(1); self.ai_results=queue.Queue(1); self.ai_stop=threading.Event(); self.ai_worker=None; self.boxes=[]; self.recording=False; self.confidence=tk.StringVar(value='0.25'); self.fp16=tk.BooleanVar(value=True); self.ai_config=(.25,True); self.session=0
  bar=ttk.Frame(root,padding=10); bar.pack(fill='x')
  self.device=tk.StringVar(value='0'); self.mode=tk.StringVar(value='1920x1200 @ 120'); self.backend=tk.StringVar(value='DirectShow'); self.exposure=tk.StringVar(value='-11'); self.status=tk.StringVar(value='Ready'); self.metrics=tk.StringVar(value='No camera connected')
  for label,var,values in [('Camera index',self.device,['0','1','2','3','4','5']),('Mode',self.mode,['1920x1200 @ 120','1920x1080 @ 120','1280x720 @ 200','1280x720 @ 60','1920x1080 @ 30','640x480 @ 30']),('Backend',self.backend,['DirectShow','Media Foundation'])]:
   ttk.Label(bar,text=label).pack(side='left',padx=4); ttk.Combobox(bar,textvariable=var,values=values,width=19,state='readonly').pack(side='left')
  ttk.Button(bar,text='Start',command=self.start).pack(side='left',padx=4); ttk.Button(bar,text='Stop',command=self.halt).pack(side='left')
  controls=ttk.Frame(root,padding=8); controls.pack(fill='x')
  ttk.Label(controls,text='Exposure (driver units)').pack(side='left'); ttk.Entry(controls,textvariable=self.exposure,width=6).pack(side='left',padx=4)
  for label,cmd in [('Set manual',self.manual),('Auto',lambda:self.commands.put(('auto',None))),('Driver settings',lambda:self.commands.put(('settings',None))),('Record / stop',lambda:self.commands.put(('record',None))),('Export report',self.report),('AI on / off',self.toggle_ai),('Calibration',lambda:open_wizard(self))]: ttk.Button(controls,text=label,command=cmd).pack(side='left',padx=3)
  options=ttk.Frame(root); options.pack(fill='x'); ttk.Label(options,text='AI confidence').pack(side='left'); ttk.Entry(options,textvariable=self.confidence,width=6).pack(side='left'); ttk.Checkbutton(options,text='GPU FP16',variable=self.fp16).pack(side='left'); ttk.Label(options,text='Apply by toggling AI off/on; tracking CSV saved automatically').pack(side='left'); ttk.Label(root,textvariable=self.metrics,padding=8).pack(fill='x'); self.preview=ttk.Label(root,anchor='center'); self.preview.pack(fill='both',expand=True); ttk.Label(root,textvariable=self.status,padding=8,wraplength=1000).pack(fill='x'); root.protocol('WM_DELETE_WINDOW',self.close); root.after(40,self.tick)
 def manual(self):
  try: self.commands.put(('manual',float(self.exposure.get())))
  except ValueError: self.status.set('Enter a numeric exposure value.')
 def start(self):
  if self.worker and self.worker.is_alive(): return
  while not self.commands.empty(): self.commands.get_nowait()
  self.session+=1; self.latest_raw=None; self.stop.clear(); self.stats={}; self.boxes=[]; self.status.set('Opening camera...'); self.worker=threading.Thread(target=self.capture,args=(int(self.device.get()),self.mode.get(),self.backend.get()),daemon=True); self.worker.start()
 def halt(self): self.stop.set(); self.status.set('Stopping capture...')
 def capture(self,index,mode,backend):
  cap=None; writer=None; timestamps=None; count=0; failures=0; gaps=0; last=None; recent=deque(); start=time.perf_counter(); rec_count=0
  try:
   size,fps=mode.split(' @ '); w,h=map(int,size.split('x')); fps=int(fps); cap=cv2.VideoCapture(index,cv2.CAP_DSHOW if backend=='DirectShow' else cv2.CAP_MSMF)
   if not cap.isOpened(): raise RuntimeError('Cannot open camera. Try another index or close other camera apps.')
   for prop,val in [(cv2.CAP_PROP_FOURCC,cv2.VideoWriter_fourcc(*'MJPG')),(cv2.CAP_PROP_FRAME_WIDTH,w),(cv2.CAP_PROP_FRAME_HEIGHT,h),(cv2.CAP_PROP_FPS,fps)]: cap.set(prop,val)
   actual_fps=cap.get(cv2.CAP_PROP_FPS); actual_w=int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)); actual_h=int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)); fourcc=int(cap.get(cv2.CAP_PROP_FOURCC)); codec=''.join(chr((fourcc>>8*i)&255) for i in range(4)); codec=codec if all(32<=ord(c)<=126 for c in codec) else 'unknown (0x%08X)'%(fourcc & 0xffffffff); start=time.perf_counter(); self.events.put('Camera open. Verify negotiated mode and measured FPS.')
   while not self.stop.is_set():
    while not self.commands.empty():
     cmd,val=self.commands.get_nowait()
     if cmd=='manual':
      a=cap.set(cv2.CAP_PROP_AUTO_EXPOSURE,0.25); b=cap.set(cv2.CAP_PROP_EXPOSURE,val); self.events.put(f'Manual request: auto flag={a}, exposure flag={b}, readback={cap.get(cv2.CAP_PROP_EXPOSURE)}. Verify visually; driver units vary.')
     elif cmd=='auto': self.events.put(f'Auto exposure request accepted: {cap.set(cv2.CAP_PROP_AUTO_EXPOSURE,0.75)} (driver dependent)')
     elif cmd=='settings': cap.set(cv2.CAP_PROP_SETTINGS,1)
     elif cmd=='record':
      if writer is not None: writer.release(); writer=None; timestamps.close(); timestamps=None; self.events.put(finalize_recording(path))
      else:
       name=time.strftime('%Y%m%d_%H%M%S')+f'_{time.time_ns()%1000000}'; path=OUT/(name+'.avi'); writer=cv2.VideoWriter(str(path),cv2.VideoWriter_fourcc(*'MJPG'),actual_fps if actual_fps>0 else fps,(actual_w,actual_h)); rec_count=0
       if not writer.isOpened(): writer.release(); writer=None; self.events.put('Cannot open recording file')
       else: timestamps=open(OUT/(name+'.csv'),'w'); timestamps.write('frame,host_monotonic_seconds\n'); self.events.put(f'Recording {path.name}; encoding may reduce FPS')
    ok,frame=cap.read(); now=time.perf_counter()
    if not ok:
     failures+=1; time.sleep(.01)
     if failures>=100 and count==0: raise RuntimeError('No frames received')
     continue
    count+=1; self.latest_raw=frame; recent.append(now)
    while recent and recent[0]<now-2: recent.popleft()
    if last is not None and now-last>1.5/fps: gaps+=1
    last=now; measured=(len(recent)-1)/(recent[-1]-recent[0]) if len(recent)>1 else 0
    if writer is not None: writer.write(frame); rec_count+=1; timestamps.write(f'{rec_count},{now:.9f}\n')
    self.stats=dict(requested_mode=mode,backend=backend,index=index,negotiated_width=actual_w,negotiated_height=actual_h,negotiated_fps=actual_fps,codec=codec,frame_width=frame.shape[1],frame_height=frame.shape[0],measured_fps=round(measured,2),average_fps=round(count/max(now-start,.001),2),frames=count,read_failures=failures,long_host_gaps=gaps,gap_reference_fps=fps,elapsed_seconds=round(now-start,2),exposure_readback=cap.get(cv2.CAP_PROP_EXPOSURE),recording=writer is not None)
    if self.frames.empty(): self.frames.put_nowait(frame)
    if self.ai_worker and self.ai_worker.is_alive() and not self.ai_stop.is_set():
     try: self.ai_frames.get_nowait()
     except queue.Empty: pass
     try: self.ai_frames.put_nowait((self.session,count,now,frame))
     except queue.Full: pass
  except Exception as e: self.events.put(str(e))
  finally:
   if writer is not None: writer.release()
   if timestamps is not None:
    timestamps.close(); self.events.put(finalize_recording(path))
   if cap is not None: cap.release()
   self.events.put('Capture stopped. Report retains last successful frame statistics.')
 def toggle_ai(self):
  if self.ai_worker and self.ai_worker.is_alive(): self.ai_stop.set(); self.boxes=[]; return
  try:
   conf=float(self.confidence.get()); assert 0<conf<1
  except (ValueError,AssertionError): self.status.set('Confidence must be between 0 and 1'); return
  self.ai_config=(conf,self.fp16.get());
  while not self.ai_frames.empty():
   try: self.ai_frames.get_nowait()
   except queue.Empty: break
  self.ai_stop.clear(); self.ai_worker=threading.Thread(target=self.detect,daemon=True); self.ai_worker.start()
 def detect(self):
  try:
   import torch
   from ultralytics import YOLO
   device=0 if torch.cuda.is_available() else 'cpu'; conf,half=self.ai_config; half=half and device==0
   self.ai_info={'device':torch.cuda.get_device_name(0) if device==0 else 'CPU','fp16':half,'threshold':conf}; self.events.put('Loading YOLO11n...')
   model=YOLO(str(ROOT/'yolo11n.pt')); tracker=Tracker(); session=None; last_ai=-1e9; confidence=0.; n=0; first=None
   path=OUT/('tracking_'+time.strftime('%Y%m%d_%H%M%S')+f'_{time.time_ns()%1000000}.csv')
   with path.open('w',newline='') as f:
    log=csv.writer(f); log.writerow(['session','frame','host_seconds','source','ai_confidence_last','accepted','cx_px','cy_px','diameter_px','rms_px','coverage','range_mm','world_x_mm','world_y_mm','world_z_mm','state','reason','ai_attempted','ai_found','ai_threshold','ai_input_size']); self.events.put(f'AI ready: {self.ai_info["device"]}; logging {path.name}')
    while not self.ai_stop.is_set():
     try: sid,seq,t,frame=self.ai_frames.get(timeout=.2)
     except queue.Empty: continue
     if sid!=session: tracker.reset(); session=sid; last_ai=-1e9; n=0; first=None
     seed=None; source='optical'; attempted=False; t0=time.perf_counter()
     if tracker.box is None or tracker.state!='TRACKING' or t-last_ai>=.15:
      attempted=True
      seed,confidence,threshold,input_size=detect_seed(model,frame,tracker,conf,device,half);  self.ai_info['inference_ms']=round((time.perf_counter()-t0)*1000,1); last_ai=t; source='AI'

     fit=tracker.update(frame,t,seed,color_seed(frame,tracker.box) if seed is None and tracker.state=='LOST' else None); annotated=frame.copy(); n+=1; first=t if first is None else first; self.ai_info['processing_fps']=round((n-1)/max(t-first,.001),1)
     label=f'{tracker.state} | {tracker.reason} | last AI {confidence:.0%}'; values=['']*9
     if tracker.box is not None:
      x,y,X,Y=tracker.box.astype(int); cv2.rectangle(annotated,(x,y),(X,Y),(0,255,0),2)
     if fit is not None:
      center,rad,rms,pts,coverage=fit; cv2.circle(annotated,tuple(np.round(center).astype(int)),round(rad),(255,200,0),2)
      for p,q in zip(tracker.trail,tracker.trail[1:]): cv2.line(annotated,p,q,(0,220,255),2)
      label=f'{source} | D {2*rad:.1f}px | RMS {rms:.2f}px | coverage {coverage:.0%}'; values=[*center,2*rad,rms,coverage,'','','','']; profile=self.profile; lens=profile.get('lens')
      if lens and lens['size']==[frame.shape[1],frame.shape[0]]:
       try:
        pos=ball_position(lens,pts,profile.get('diameter_mm',238.5),profile.get('pose')); values[5]=pos['range_mm']; label+=f" | est {pos['range_mm']/304.8:.2f}ft"
        if 'world_mm' in pos: values[6:9]=pos['world_mm']
       except (ValueError,ArithmeticError,np.linalg.LinAlgError): pass
     log.writerow([sid,seq,f'{t:.9f}',source,confidence,int(fit is not None),*values,tracker.state,tracker.reason,int(attempted),int(seed is not None),threshold if attempted else '',input_size if attempted else '']); f.flush()
     for y,text in [(28,f"{self.ai_info['device']} | AI {self.ai_info.get('inference_ms',0)} ms | processed {self.ai_info['processing_fps']} FPS"),(58,label)]:
      cv2.putText(annotated,text,(12,y),cv2.FONT_HERSHEY_SIMPLEX,.75,(0,0,0),5); cv2.putText(annotated,text,(12,y),cv2.FONT_HERSHEY_SIMPLEX,.75,(255,255,255),2)
     try: self.ai_results.get_nowait()
     except queue.Empty: pass
     try: self.ai_results.put_nowait((sid,annotated))
     except queue.Full: pass
  except Exception as e: self.events.put(f'AI unavailable: {e}')
 def tick(self):
  while not self.events.empty(): self.status.set(self.events.get_nowait())
  s=self.stats
  if s: self.metrics.set(f"{s['frame_width']}×{s['frame_height']} | {s['codec']} | negotiated {s['negotiated_fps']:.1f} FPS | measured {s['measured_fps']:.1f} | avg {s['average_fps']:.1f} | frames {s['frames']} | read failures {s['read_failures']} | gaps vs requested {s['long_host_gaps']}"+(' | REC' if s['recording'] else ''))
  frame=None
  if not self.frames.empty(): frame=self.frames.get_nowait()
  if self.ai_worker and self.ai_worker.is_alive() and not self.ai_stop.is_set():
   frame=None
   if not self.ai_results.empty():
    sid,im=self.ai_results.get_nowait(); frame=im if sid==self.session else None
  if frame is not None:
   im=Image.fromarray(cv2.cvtColor(frame,cv2.COLOR_BGR2RGB)); im.thumbnail((1000,620)); self.photo=ImageTk.PhotoImage(im); self.preview.configure(image=self.photo)
  self.root.after(40,self.tick)
 def report(self):
  path=OUT/('diagnostics_'+time.strftime('%Y%m%d_%H%M%S')+'.json'); path.write_text(json.dumps(dict(platform=platform.platform(),python=sys.version,opencv=cv2.__version__,stats=self.stats,ai=self.ai_info,notes='Host delivery timing only; long gaps are not verified sensor drops.'),indent=2)); self.status.set(f'Report saved: {path}')
 def close(self):
  self.stop.set(); self.ai_stop.set(); self.wait_close()
 def wait_close(self):
  if self.worker and self.worker.is_alive(): self.root.after(100,self.wait_close)
  else: self.root.destroy()
if __name__=='__main__':
 root=tk.Tk(); App(root); root.mainloop()
