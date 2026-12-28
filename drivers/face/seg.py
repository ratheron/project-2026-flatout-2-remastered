# hair masks of the head pictures: coarse classes from the segmenter, edges from grabcut + guided filter
import sys, json, numpy as np, cv2, mediapipe as mp
from pathlib import Path
from mediapipe.tasks import python as P
from mediapipe.tasks.python import vision as V
s=V.ImageSegmenter.create_from_options(V.ImageSegmenterOptions(base_options=P.BaseOptions(model_asset_path="seg.tflite"),output_confidence_masks=True,output_category_mask=False))
Path("out").mkdir(exist_ok=True)
for f in sorted(Path("in").glob(sys.argv[1] if len(sys.argv)>1 else "*.png")):
    im=cv2.imread(str(f)); r=s.segment(mp.Image(image_format=mp.ImageFormat.SRGB,data=cv2.cvtColor(im,cv2.COLOR_BGR2RGB)))
    c=[cv2.resize(m.numpy_view().squeeze().astype(np.float32),(im.shape[1],im.shape[0]),interpolation=cv2.INTER_CUBIC) for m in r.confidence_masks]  # background, hair, body skin, face skin, clothes, other
    hair=cv2.GaussianBlur(c[1],(0,0),3); bg0=im[0,0].astype(int); far=np.abs(im.astype(int)-bg0).max(-1)
    g=np.full(hair.shape,cv2.GC_PR_BGD,np.uint8); g[hair>.5]=cv2.GC_PR_FGD; g[hair>.93]=cv2.GC_FGD; g[hair<.06]=cv2.GC_BGD; g[far<9]=cv2.GC_BGD
    a,b=np.zeros((1,65)),np.zeros((1,65)); cv2.grabCut(im,g,None,a,b,4,cv2.GC_INIT_WITH_MASK)
    m=((g==1)|(g==3)).astype(np.float32); m=np.minimum(m,np.clip((far-6)/22,0,1)).astype(np.float32); al=cv2.ximgproc.guidedFilter(im,m,6,30.) if hasattr(cv2,"ximgproc") else cv2.GaussianBlur(m,(0,0),1.2)
    cv2.imwrite(f"out/{f.stem}_hair.png",(np.clip(al,0,1)*255).astype(np.uint8)); cv2.imwrite(f"out/{f.stem}_class.png",np.argmax(np.stack(c),0).astype(np.uint8)); print(f.stem,round(float(al.mean()),3),hasattr(cv2,"ximgproc"))
