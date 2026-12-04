"""Tkinter settings for config.yaml. Run: python -m visual_agent.settings_ui

Changes apply on next agent start (calibration in practice mode applies live).
No secrets are handled here.
"""
from __future__ import annotations
import subprocess, sys
import tkinter as tk
from tkinter import messagebox
from .config import load_config, save_config

class SettingsApp(tk.Tk):
    def __init__(self):
        super().__init__(); self.title("Visual Agent Settings"); self.resizable(False, False)
        self.cfg=load_config()
        self.vars={}
        rows=[
            ("face_gate","min_face_area_ratio","Min face area ratio",0.02,0.12,0.005),
            ("face_gate","center_tolerance","Face centre tolerance",0.20,0.80,0.01),
            ("face_gate","stable_seconds","Face stable seconds",0.10,1.50,0.05),
            ("face_gate","hand_keepalive_seconds","Hand keeps control (s, face hidden)",0,60,1),
            ("gestures","pinch_threshold","Pinch threshold (ratio)",0.15,0.50,0.01),
            ("scroll","scroll_up_speed","Scroll up speed",5,40,1),
            ("scroll","scroll_down_speed","Scroll down speed",5,40,1),
            ("scroll","smoothing_alpha","Smoothing alpha",0.10,0.80,0.05),
            ("air_mouse","region_width","Air-mouse area width (smaller = faster)",0.25,0.90,0.05),
            ("air_mouse","region_height","Air-mouse area height",0.25,0.90,0.05),
            ("air_mouse","smoothing","Air-mouse steadiness (lower = steadier)",0.2,3.0,0.1),
            ("air_mouse","responsiveness","Air-mouse responsiveness (higher = less lag)",0.0,0.03,0.001),
        ]
        r=0
        for sec,key,label,lo,hi,step in rows:
            tk.Label(self,text=label).grid(row=r,column=0,sticky="w",padx=8,pady=3)
            v=tk.DoubleVar(value=float(self.cfg[sec][key])); self.vars[(sec,key)]=v
            tk.Scale(self,from_=lo,to=hi,resolution=step,orient="horizontal",variable=v,length=220).grid(row=r,column=1)
            tk.Label(self,textvariable=v,width=6).grid(row=r,column=2); r+=1
        for sec,key,label in [("face_gate","enabled","Face gate (require your face in view)"),
                              ("actions","enable_click","Pinch click / drag"),("actions","enable_volume","Thumb volume"),
                              ("actions","enable_page_keys","Swipe page/browser keys"),
                              ("air_mouse","enabled","Air mouse on at start (palm moves cursor)")]:
            v=tk.BooleanVar(value=bool(self.cfg.get(sec,{}).get(key, False))); self.vars[(sec,key)]=v
            tk.Checkbutton(self,text=label,variable=v).grid(row=r,column=0,columnspan=2,sticky="w",padx=8); r+=1
        self.draw_var=tk.BooleanVar(value=self.cfg.get("air_mouse",{}).get("mode","mouse")=="draw")
        tk.Checkbutton(self,text="Air mouse starts in Draw mode (index finger paints)",variable=self.draw_var).grid(row=r,column=0,columnspan=2,sticky="w",padx=8); r+=1
        tk.Button(self,text="Save",command=self.save,width=14).grid(row=r,column=0,pady=8)
        tk.Button(self,text="Launch tray icon",command=self.tray,width=16).grid(row=r,column=1,pady=8)
        tk.Label(self,text="Tip: press c in the agent for practice/calibration (live).").grid(row=r+1,column=0,columnspan=3,sticky="w",padx=8,pady=4)
    def save(self):
        for (sec,key),v in self.vars.items():
            self.cfg.setdefault(sec,{})[key]= v.get() if isinstance(v,tk.BooleanVar) else round(float(v.get()),4)
        self.cfg.setdefault("air_mouse",{})["mode"]="draw" if self.draw_var.get() else "mouse"
        save_config(self.cfg); messagebox.showinfo("Visual Agent","Settings saved. Restart the agent to apply.")
    def tray(self):
        subprocess.Popen([sys.executable,"-m","visual_agent.tray"])

def main(): SettingsApp().mainloop()
if __name__=="__main__": main()
