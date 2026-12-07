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
        for line in extra_lines[:8]:
            cv2.putText(frame,str(line),(12,y),cv2.FONT_HERSHEY_SIMPLEX,0.5,(255,255,0),1); y+=20
    if debug:
        cv2.putText(frame,"q quit | d debug | p pause | c practice | m air | b draw | t trackpad | f face | a AR | o settings",(12,h-38),cv2.FONT_HERSHEY_SIMPLEX,0.42,(255,255,255),1)
    return frame


def draw_air_overlay(frame, region, anchor=None, button_down=False, mode="mouse"):
    """Show the air-mouse active box (maps to the whole screen) and the tracked point."""
    try: import cv2
    except ImportError: return frame
    h,w=frame.shape[:2]
    color=(255,0,255) if mode=="draw" else (255,200,0)
    if region is not None:  # trackpad mode has no fixed box
        x0,y0,x1,y1=region
        cv2.rectangle(frame,(int(x0*w),int(y0*h)),(int(x1*w),int(y1*h)),color,1)
        cv2.putText(frame,"draw area" if mode=="draw" else "air-mouse area",(int(x0*w)+4,int(y1*h)-6),
                    cv2.FONT_HERSHEY_SIMPLEX,0.4,color,1)
    if anchor is not None:
        c=(int(anchor[0]*w),int(anchor[1]*h))
        cv2.circle(frame,c,9 if button_down else 6,(0,0,255) if button_down else (0,255,0),-1 if button_down else 2)
    return frame

def draw_camera_status(frame, status, seconds_since_frame, reconnects=0):
    """Overlay shown while the camera is stalled or reconnecting (app keeps running)."""
    try: import cv2
    except ImportError: return frame
    h,w=frame.shape[:2]
    cv2.rectangle(frame,(0,0),(w,64),(0,0,200),-1)
    cv2.putText(frame,"CAMERA RECONNECTING..." if status!="ok" else "WAITING FOR CAMERA FRAMES...",(12,28),
                cv2.FONT_HERSHEY_SIMPLEX,0.8,(255,255,255),2)
    cv2.putText(frame,f"no frame for {seconds_since_frame:.1f}s  |  actions off  |  reconnects: {reconnects}  |  q to quit",
                (12,54),cv2.FONT_HERSHEY_SIMPLEX,0.5,(255,255,255),1)
    cv2.putText(frame,"Close other apps using the camera (Teams/Zoom/Camera) if this persists.",(12,h-20),
                cv2.FONT_HERSHEY_SIMPLEX,0.5,(0,200,255),1)
    return frame
