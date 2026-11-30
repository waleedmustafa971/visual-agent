"""OpenCV HUD overlay."""
from __future__ import annotations

def draw_hud(frame, state, gesture, fps, scroll_units=0, face_boxes=None, debug=True, gate_reason="", extra_lines=None):
    try: import cv2
    except ImportError: return frame
    h,w=frame.shape[:2]
    active = getattr(state,"value",str(state))=="CONTROL_ACTIVE"
    banner="CONTROL ACTIVE" if active else "CONTROL PAUSED"
    color=(0,200,0) if active else (0,165,255)
    cv2.rectangle(frame,(0,0),(w,64),color,-1)
    cv2.putText(frame,banner,(12,26),cv2.FONT_HERSHEY_SIMPLEX,0.8,(0,0,0),2)
    cv2.putText(frame,f"State: {getattr(state,'value',state)}  Gesture: {getattr(gesture,'value',gesture)}",(12,52),cv2.FONT_HERSHEY_SIMPLEX,0.55,(0,0,0),1)
    cv2.putText(frame,f"FPS: {fps:.1f}",(w-130,26),cv2.FONT_HERSHEY_SIMPLEX,0.6,(0,0,0),2)
    if scroll_units: cv2.putText(frame,f"Scroll: {scroll_units:+d}",(w-160,52),cv2.FONT_HERSHEY_SIMPLEX,0.55,(0,0,0),1)
    if debug and face_boxes:
        for (x,y,bw,bh) in face_boxes:
            cv2.rectangle(frame,(int(x*w),int(y*h)),(int((x+bw)*w),int((y+bh)*h)),(255,200,0),2)
    if gate_reason and not active:
        cv2.putText(frame,gate_reason,(12,h-16),cv2.FONT_HERSHEY_SIMPLEX,0.55,(0,165,255),2)
    if extra_lines:
        y=84
        for line in extra_lines[:6]:
            cv2.putText(frame,str(line),(12,y),cv2.FONT_HERSHEY_SIMPLEX,0.5,(255,255,0),1); y+=20
    if debug:
        cv2.putText(frame,"q/Esc quit | d debug | p pause | c practice | m air-mouse | o settings",(12,h-38),cv2.FONT_HERSHEY_SIMPLEX,0.45,(255,255,255),1)
    return frame
