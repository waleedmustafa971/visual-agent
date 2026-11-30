import tkinter as tk
root=tk.Tk(); root.title("GESTURE SCROLL TEST - watch these lines move"); root.geometry("560x380+760+320"); root.attributes("-topmost", True)
txt=tk.Text(root, wrap="word", font=("Consolas",14)); sb=tk.Scrollbar(root, command=txt.yview); txt.config(yscrollcommand=sb.set)
txt.pack(side="left", fill="both", expand=True); sb.pack(side="right", fill="y")
for i in range(300): txt.insert("end", f"LINE {i:03d}  -  scroll test line\n")
txt.yview_moveto(0.5)
lab=tk.Label(root, text="INDEX+MIDDLE = down | INDEX only = up", bg="yellow", font=("Arial",11,"bold")); lab.place(x=10,y=8)
root.after(600, txt.focus_force)
root.mainloop()


