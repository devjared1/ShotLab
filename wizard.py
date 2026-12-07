import tkinter as tk
from tkinter import ttk, filedialog, messagebox, simpledialog
from pathlib import Path
import json, cv2
from calibration import lens_calibrate,pose_calibrate
ROOT=Path(__file__).resolve().parent
PROFILE=ROOT/'court_profile.json'
def load():
    return json.loads(PROFILE.read_text()) if PROFILE.exists() else {}
def save(p): PROFILE.write_text(json.dumps(p,indent=2))
def open_wizard(app):
    win=tk.Toplevel(app.root); win.title('ShotLab calibration'); win.geometry('740x620'); p=load(); images=[]
    name=tk.StringVar(value=p.get('name','Outdoor')); diameter=tk.StringVar(value=str(p.get('diameter_mm',238.5))); height=tk.StringVar(value=str(p.get('rim_height_mm',3048))); square=tk.StringVar(value='30'); status=tk.StringVar(value='Stop capture before changing court or camera settings.');
    for label,var in [('Court name',name),('Measured ball diameter (mm)',diameter),('Rim height (mm)',height),('Measured checker square (mm)',square)]:
        row=ttk.Frame(win); row.pack(fill='x',padx=12,pady=3); ttk.Label(row,text=label,width=32).pack(side='left'); ttk.Entry(row,textvariable=var).pack(side='left')
    def run(fn):
        try: fn()
        except Exception as e: messagebox.showerror('Calibration',str(e),parent=win)
    def settings():
        d,h=float(diameter.get()),float(height.get())
        if not 100<d<350 or not 500<h<5000: raise ValueError('Check dimensions in mm')
        p.update(name=name.get(),diameter_mm=d,rim_height_mm=h)
    def snap():
        if not app.worker or not app.worker.is_alive() or app.latest_raw is None: raise ValueError('Start camera first')
        images.append(app.latest_raw.copy()); status.set(f'{len(images)} views captured; vary tilt and position')
    def import_images():
        for f in filedialog.askopenfilenames(parent=win,filetypes=[('Images','*.png *.jpg *.jpeg')]):
            im=cv2.imread(f)
            if im is not None: images.append(im)
        status.set(f'{len(images)} views loaded')
    def calibrate():
        settings(); s=float(square.get());
        if s<=0: raise ValueError('Square must be positive')
        p['lens']=lens_calibrate(images,s); p.pop('pose',None); status.set(f"Lens RMS {p['lens']['rms']:.3f} px; {p['lens']['views']} views. Aim below 0.5 px. Pose cleared.")
    def pose():
        settings(); rows=[list(map(float,l.replace(',',' ').split())) for l in points.get('1.0','end').splitlines() if l.strip()];
        if any(len(r)!=5 for r in rows): raise ValueError('Each row: X Y Z u v')
        p['pose']=pose_calibrate(p['lens'],[r[:3] for r in rows],[r[3:] for r in rows]); status.set(f"Pose RMS {p['pose']['rms']:.3f} px; aim below 2 px; verify independent points.")
    def store():
        settings(); save(p); app.profile=load(); status.set('Active profile saved')
    def export():
        settings(); f=filedialog.asksaveasfilename(parent=win,defaultextension='.json');
        if f: Path(f).write_text(json.dumps(p,indent=2))
    def restore():
        f=filedialog.askopenfilename(parent=win,filetypes=[('JSON','*.json')]);
        if f:
            q=json.loads(Path(f).read_text()); p.clear(); p.update(q); name.set(p.get('name','Court')); diameter.set(str(p.get('diameter_mm',238.5))); height.set(str(p.get('rim_height_mm',3048))); status.set('Loaded; Save active to apply')
    bar=ttk.Frame(win); bar.pack(fill='x',padx=10,pady=6)
    for label,fn in [('Capture view',snap),('Import images',import_images),('Clear views',lambda:(images.clear(),status.set('Views cleared'))),('Calibrate lens',calibrate)]: ttk.Button(bar,text=label,command=lambda f=fn:run(f)).pack(side='left',padx=3)
    ttk.Label(win,text='Pose correspondences: X Y Z u v (mm, pixels), one measured point per row.\nOrigin rim center, X right from court, Y toward board, Z up. At least 8 noncoplanar points.',wraplength=710).pack(padx=10,pady=5)
    points=tk.Text(win,height=10); points.pack(fill='both',expand=True,padx=12)
    bar=ttk.Frame(win); bar.pack(fill='x',padx=10,pady=6)
    for label,fn in [('Solve pose',pose),('Save active',store),('Export profile',export),('Load profile',restore)]: ttk.Button(bar,text=label,command=lambda f=fn:run(f)).pack(side='left',padx=3)
    ttk.Label(win,textvariable=status,wraplength=710).pack(fill='x',padx=12,pady=8)
