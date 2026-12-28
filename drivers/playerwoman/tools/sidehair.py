"""Pointed tufts along the outline of the hair as the front (and 34) sees it (HAIR.md, after Jack's spikes): there the hair ended in the smooth edge of the head.
A tuft is a narrow fin: it runs along the hair (down, a little outwards and back), stands upright on it, comes out of the surface at its root and ends in a point that stands off. It faces forward and is painted straight from head_front at its
own place (moved inwards until all of it lies on full hair of the picture), so from the front it belongs to the hair around it; from the side it is seen on its edge; from behind the game does not draw it (wound to the front).
First tries: strips lying on the hair (good from the front, a stack of boards from the side), fins in the colour of the side picture (dark saw teeth from the front). 8 triangles each, no transparency.

driver.py: tufts=dict(sides=dict(at=((x,y),(x,y)) two free places on the skin, 172 wide and 436 high, rows=((angle, from, to, gap, low, high), ...), long=mm, tilt=degrees, front=share of the light from the front)); a row = the line where the hair is
seen on its edge: angle of the surface to the front in degrees (90 = outline from the front), height from .. to in mm, gap between two tufts, how far the tip stands off at the lower and the upper end, optional the lowest place of a tip."""
from surface import *
from scipy import ndimage as nd
from strands import palette,warm,gray,mm
from skin import matte,classes
from sheet import View

def build(model,reg,H,S):
    c=reg.c; a_=model.atlas; R=np.random.default_rng(S.get('seed',5)); V=View(c,'front'); I=reg.head['front'].original.astype(np.float32); mk=np.asarray(matte(c.name,'front'),np.float32); cl=classes(c.name,'front'); ax=c.skull_axis
    full=nd.binary_erosion((mk>.9)&(cl==1),iterations=4); iy,ix=nd.distance_transform_edt(~full,return_indices=True)[1]; C=I[iy,ix]; C=warm(C,palette(reg),full=True); r0=104; W=172; Hh=436; U0={-1:int(ax-400),1:int(ax+400)-W}; P0={}
    for sg,(X,Y) in zip((-1,1),S['at']):
        assert not a_.mask[Y-2:Y+Hh+2,X-2:X+W+2].any(),'the place of the side hair on the skin is taken'
        a_.pixels[Y:Y+Hh,X:X+W,:3]=C[r0:r0+Hh,U0[sg]:U0[sg]+W].clip(0,255).astype('uint8'); a_.pixels[Y:Y+Hh,X:X+W,3]=255; a_.mask[Y-3:Y+Hh+3,X-3:X+W+3]=True; P0[sg]=(X,Y)
    G_=nd.gaussian_filter(gray(I),2.); n_t=0; note=[]; tang=lambda v,n: unit((v-(v@n)*n)[None])[0]; at=lambda p,k=6: (np.asarray(H.at(p[None],k)[0],float).reshape(3),np.asarray(H.at(p[None],k)[1],float).reshape(3))
    turn=np.degrees(np.arctan2(np.abs(H.N[:,0]),H.N[:,2])); flat=np.abs(H.N[:,1])<.8; T_=np.array([0,.25,.5,.78,1.]); lo=np.array([-3.2,-2.4,-1.1,.42,.95]); up=np.array([-1.4,.3,.64,.86,1.])      # lower and upper edge: mm below the surface, or share of the height of the tip
    def over(q): e=H.at(q,4); return ((q-np.asarray(e[0]))*np.asarray(e[1])).sum(1)      # mm above the hair
    for ang,y0,y1,gap,h0,h1,*low_ in S['rows']:
        for sg in(-1,1):
            y=y0+R.uniform(0,gap); done=0; why=[0,0,0,0]; again=0
            while y<y1:
                k=np.nonzero((H.P[:,0]*sg>30)&(np.abs(H.P[:,1]-y)<1.5)&(np.abs(turn-ang-R.uniform(-7,7))<5)&flat&(H.w>.9))[0]; yy=y; again+=1
                if again>6: y+=gap*R.uniform(.55,1.45); again=0; continue      # six tries per tuft
                if not len(k): why[0]+=1; continue
                p=H.P[R.choice(k)].astype(float); f=(yy-y0)/(y1-y0); high=(h0+(h1-h0)*f)*R.uniform(.6,1.4); L=S.get('long',18.)*(.55+.45*high/(.5*(h0+h1)))*R.uniform(.85,1.15); go=np.array([sg*R.uniform(.0,.35),-.85,R.uniform(-.4,-.05)]); p,n=at(p); line=[p]; N_=[n]; g=tang(go,n)
                for _ in range(20): p,n=at(p+g*L/20); g=tang(.7*g+.3*tang(go,n),n); line.append(p); N_.append(n)
                line,N_=np.array(line),np.array(N_); F=np.column_stack([np.interp(T_*20,np.arange(21),line[:,e]) for e in range(3)]); Nn=unit(np.column_stack([np.interp(T_*20,np.arange(21),N_[:,e]) for e in range(3)])); G=unit(np.gradient(F,axis=0)); K=np.cross(Nn,G); w_=H.at(F,4)[3]
                if F[:,1].max()>S.get('high',1e9) or (np.asarray(w_)<.85).any() or F[:,1].min()<(low_[0] if low_ else S.get('low',757.)): why[1]+=1; continue
                a=np.radians(R.uniform(-1,1)*S.get('tilt',25.)); O=unit(Nn*[1,1,.35]); Wd=unit(O*np.cos(a)+K*np.sin(a)); hl=np.where(T_<.7,lo,lo*high); hu=np.where(T_<.2,up,up*high); hu=np.maximum(hu,hl+.06); X=np.stack([F+Wd*hl[:,None],F+Wd*hu[:,None]],1); P=X.reshape(-1,3)      # rows from the root to the tip
                if over(X[0]).max()>-.3 or over(X[1:3,0]).max()>.1 or over(X[3:].reshape(-1,3)).min()<-.2: why[3]+=1; continue      # over a hollow the root would hang in the air
                tone=.5*gray(np.asarray(H.at(F,6)[2],float)).mean()+80
                u,r,_=V.to(reg.portrait(P)); r=np.repeat(np.asarray(r).reshape(-1,2).mean(1),2); best=None      # both points of a row on one height of the skin: shared.py finds the rows of a part by that
                for s in np.arange(0,60,3.):      # px inwards: the first places on full hair, of these the one as light as the hair the picture shows there
                    uu=u-sg*s; q=np.array([[uu[2*i+j]+(uu[2*i+2+j]-uu[2*i+j])*m,r[2*i+j]+(r[2*i+2+j]-r[2*i+j])*m] for i in range(4) for j in(0,1) for m in(0,.5,1.)]); qi=q.round().astype(int).clip(0,1253)
                    if not full[qi[:,1],qi[:,0]].all(): continue
                    v=-abs(G_[qi[:,1],qi[:,0]].mean()-tone)-.3*s
                    if best is None or v>best[0]: best=(v,uu)
                if best is None: why[2]+=1; continue
                x0,Y0=P0[sg]; UV=np.column_stack([x0+(best[1]-U0[sg]).clip(2,W-3)+.5,Y0+(r-r0).clip(2,Hh-3)+.5])
                SO=getattr(model,'locks_',None)
                if SO: q_=SO[int(np.argmin([abs(t['tone']-tone)+R.uniform(0,14) for t in SO]))]; x_0,y_0,w_0,h_0=q_['at']; UV=np.column_stack([np.tile([x_0+.8,x_0+w_0-.8],5),np.repeat(y_0+.8+T_*(h_0-1.6),2)])      # a straightened lock of the pictures: hair along the tuft from every side, not across it
                n_=unit(np.repeat(Nn,2,0)+S.get('front',.8)*np.array([0,.2,1.]))
                for e in(0,4):
                    x_=P[e:e+6]; tri=grid(3,2); m_=np.cross(x_[tri[:,1]]-x_[tri[:,0]],x_[tri[:,2]]-x_[tri[:,0]]); tri=np.where((m_[:,2]>0)[:,None],tri,tri[:,::-1]); model.add('Fringe',x_,tri,UV[e:e+6],6,n_[e:e+6]); n_t+=len(tri)
                y+=gap*R.uniform(.55,1.45); again=0; done+=1; note.append(round(high,1))
            print(f'side hair: row {ang} degrees, side {sg}: {done} tufts, tries without success (no hair, too low, not in the picture, root in the air) {why}')
    # above the ear a roll of hair faces the front, but the skin has the side picture there, drawn out to level stripes: these triangles get the front picture as well (3 mm deep, from the side they are hardly seen)
    if S.get('roll'):
        i0=[i for i,(n,_) in enumerate(model.parts) if n=='Portrait'][0]; q_=dict(model.parts[i0][1]); T=q_['tris'].copy(); p=q_['pos']*1000; f=np.cross(p[T[:,1]]-p[T[:,0]],p[T[:,2]]-p[T[:,0]]); f=unit(f); m_=p[T].mean(1); x0_,y0_,y1_,z0_,z1_=S['roll']; add={k_:[q_[k_]] for k_ in('pos','normal','uv','W')}; n0=len(p); c_n=0
        for sg in(-1,1):
            k=np.nonzero((m_[:,0]*sg>x0_)&(m_[:,1]>y0_)&(m_[:,1]<y1_)&(m_[:,2]>z0_)&(m_[:,2]<z1_)&(f[:,2]>.27)&(f[:,2]>S.get('roll_front',1.2)*np.abs(f[:,0])))[0]      # those that show more to the side keep the side picture, else light shards stand above the ear from there
            if not len(k): continue
            j,b=np.unique(T[k],return_inverse=True); u,r,_=V.to(reg.portrait(p[j])); x0,Y0=P0[sg]; UV=np.column_stack([x0+(u-U0[sg]).clip(2,W-3)+.5,Y0+(r-r0).clip(2,Hh-3)+.5])/4096; [add[e_].append(q_[e_][j]) for e_ in('pos','normal','W')]; add['uv'].append(UV.astype(q_['uv'].dtype)); T[k]=n0+b.reshape(-1,3); n0+=len(j); c_n+=len(k)
        model.parts[i0]=('Portrait',dict(q_,tris=T,**{k_:np.concatenate(v) for k_,v in add.items()})); print('side hair: front picture on',c_n,'triangles above the ears')
    print(f'side hair: {len(note)} tufts with {n_t} triangles, tips stand off by {min(note)} .. {max(note)} mm')
