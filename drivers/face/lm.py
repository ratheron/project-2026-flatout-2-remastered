import sys,json,numpy as np, mediapipe as mp
from pathlib import Path
from mediapipe.tasks import python as P
from mediapipe.tasks.python import vision as V
d=V.FaceLandmarker.create_from_options(V.FaceLandmarkerOptions(base_options=P.BaseOptions(model_asset_path="face.task"),num_faces=1,min_face_detection_confidence=.1,min_face_presence_confidence=.1))
out={}
for f in sorted(Path("in").glob("*.png")):
    im=mp.Image.create_from_file(str(f)); r=d.detect(im)
    if not r.face_landmarks: print(f.stem,"no face"); continue
    a=np.array([[p.x*im.width,p.y*im.height,p.z*im.width] for p in r.face_landmarks[0]]); out[f.stem]=a.round(2).tolist(); print(f.stem,len(a),"nose",a[1].round(),"chin",a[152].round(),"eyes",a[33].round(),a[263].round())
json.dump(out,open("lm.json","w"))
