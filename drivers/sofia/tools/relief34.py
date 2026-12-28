"""Depth of the face between head_left and head_34, when the two pictures contradict each other (head_34 drawn flatter than head_left: nose too far out, edge of the jaw too far back in the 3/4 view).
driver.py: relief34=dict(front=.93, jaw=3.): front = share of the depth in front of the eyes that stays, jaw = mm by which the edge of the jaw comes forward, cheek = mm by which the cheeks beside nose and mouth come forward, mouth = mm by which the lips go back (seen at 34 as one line from the far cheek to the mouth). Only the depth changes, so the front view stays exactly.
Hook: portrait.py, after midline.hook and before corner.hook. r/simz.py shows beforehand what the two numbers do to the points of pairs.sh"""
from surface import *

def field(c,P):
    o=c.relief34; L=c.landmarks; w=lambda k: float(c.origin[2])+float(c.scale[2])*L[k][2]; h=lambda k: float(c.origin[1])+float(c.scale[1])*L[k][1]; x,y,z=np.abs(P[:,0]),P[:,1],P[:,2]; z0=w('outerEye')+o.get('plane',9.); eye=h('outerEye'); chin=h('chinTip')
    d=(o.get('front',1.)-1)*np.maximum(z-z0,0)*(1-smooth(y,eye+22,eye+60)*(1-o.get('brow',.35)))*smooth(y,chin-45,chin-8)
    j=o.get('jaw',0.)*smooth(z0-z,0,25)*smooth(z,o.get('back',-14.),14.)*smooth(eye-y,8,42)*smooth(y,chin-34,chin-6)*smooth(x,12,34)
    m=h('lipSeam'); y_=y-m; a,b=o.get('cheek_x',(16,38)); in_=1-smooth(x,a,b); k=o.get('cheek',0.)*(1-in_)*(1-smooth(y_,42,60))*smooth(y_,-46,-30)*smooth(z,0,24); l=o.get('mouth',0.)*in_*np.exp(-(y_/14)**2/2)*smooth(z,40,60); return d+j+k-l,z0

def hook(model,reg):
    c=reg.c
    for name,q in model.parts:
        if name not in('Portrait','Neck'): continue
        P=q['pos']*1000; n0=normals(P,q['tris']); d,z0=field(c,P); P2=P.copy(); P2[:,2]+=d; n1=normals(P2,q['tris']); N=q['normal']+(n1-n0); q.update(pos=np.where(np.abs(d)[:,None]>1e-6,P2,P)/1000,normal=N/np.maximum(np.linalg.norm(N,axis=1),1e-9)[:,None]); print(f'{name}: relief for head_34, plane of the eyes at {z0:.0f} mm, moved by {d.min():.1f} .. {d.max():.1f} mm')
