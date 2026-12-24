"""One explicitly seamed, opaque, single-shell panel subsurface. No file IO."""
from collections import defaultdict
import math
import numpy as np
from scipy.spatial import cKDTree

ROWS=((1.057,.173),(1.079,.165),(1.102,.155),(1.124,.148),(1.146,.142),
      (1.170,.141),(1.192,.128),(1.215,.122),(1.237,.117),(1.261,.114),
      (1.284,.111),(1.306,.110),(1.329,.111),(1.352,.112),(1.376,.113),
      (1.398,.117),(1.418,.121),(1.438,.125),(1.456,.126),(1.475,.126),(1.492,.126))
CELL_HALF=12
SIDE_LAST=5
BOUNDS_BUFFER=.008
TORSO=('root','pelvis.L','pelvis.R','spine05','spine04','spine03','spine02','spine01',
       'clavicle.L','clavicle.R','breast.L','breast.R')


def panels_coords(front):
    ret=[]
    for y,w in ROWS:
        for k in range(-CELL_HALF,CELL_HALF+1):
            x=w*k/CELL_HALF
            a=max(0.,(y-1.302)/(ROWS[-1][0]-1.302))
            neck_drop=(.068 if front else .037)*a*a*max(0.,1.-(x/.086)**2)**2
            ret.append((x,y-neck_drop))
    return np.array(ret)


def quads(nr,nc):
    f=[]
    for i in range(nr-1):
        for j in range(nc-1):
            a=i*nc+j;b=a+1;c=a+nc;d=c+1
            f.extend(((a,b,d),(a,d,c)))
    return np.array(f,dtype='i4')


def skin_field(stock,points):
    arm=stock.arm['L']+stock.arm['R']; p=stock.pos
    idx=np.flatnonzero((arm<.27)&(p[:,1]>1.02)&(p[:,1]<1.515)&(abs(p[:,0])<.22))
    allowed={stock.joint_names[j] for j in TORSO}
    ds,pool=cKDTree(p[idx]).query(points,k=9,workers=1)
    js=np.zeros((len(points),4),dtype='<u2');ws=np.zeros((len(points),4),dtype='<f4')
    for i,(dd,cs) in enumerate(zip(ds,pool)):
        alpha=np.exp(-((dd-dd[0])/.024)**2)
        mass=defaultdict(float)
        for j,a in zip(idx[cs],alpha):
            for bone,w in zip(stock.js[j],stock.ws[j]):
                if bone in allowed and w>0:
                    mass[bone]+=float(a*w)
        if not mass:
            raise ValueError('torso cage weights have no allowed support')
        first=sorted(mass.items(),key=lambda p:(-p[1],p[0]))[:4]
        total=sum(w for _,w in first)
        js[i,:len(first)]=[k for k,_ in first]
        ws[i,:len(first)]=[w/total for _,w in first]
    return js,ws


def bind_envelope(stock,xy,f,front):
    # For each projected *whole cage face*, use all source facets whose XY
    # bounding boxes overlap, not the nearest ray hit at each vertex.
    source=stock.pos[stock.faces]
    xylo=source[:,:,:2].min(1); xyhi=source[:,:,:2].max(1)
    bound=source[:,:,2].max(1) if front else source[:,:,2].min(1)
    knots=[1.057,1.174,1.30,1.372,1.427,1.492]
    plain_z=([.030,.049,.050,.014,-.020,-.043] if front else [-.170,-.146,-.166,-.184,-.171,-.168])
    weightmul=1. if front else -1.
    if front:
        setbound=np.full(len(xy),-np.inf)
    else:
        setbound=np.full(len(xy),np.inf)
    for face in f:
        datum=xy[face]
        corners=datum-datum[0]
        assert np.linalg.det(corners[1:])>1.e-10
        lo,hi=datum.min(0)-1.e-9,datum.max(0)+1.e-9
        k=(xylo[:,0]<=hi[0])&(xyhi[:,0]>=lo[0])&(xylo[:,1]<=hi[1])&(xyhi[:,1]>=lo[1])
        if k.any():
            upper=float(bound[k].max() if front else bound[k].min())+weightmul*BOUNDS_BUFFER
            setbound[face]=np.maximum(setbound[face],upper) if front else np.minimum(setbound[face],upper)
    empty=~np.isfinite(setbound)
    setbound[empty]=np.interp(xy[empty,1],knots,plain_z)
    return np.column_stack((xy,setbound))


def make(stock):
    nc=2*CELL_HALF+1
    nr=len(ROWS)
    main_faces=quads(nr,nc)
    h=nr*nc
    forward=bind_envelope(stock,panels_coords(True),main_faces,True)
    rear=bind_envelope(stock,panels_coords(False),main_faces,False)
    P=[x.copy() for x in np.r_[forward,rear]]
    F=main_faces.tolist()+((main_faces[:,::-1])+h).tolist()
    boundary=set((a,b) for i,j,k in F for a,b in ((i,j),(j,k),(k,i)))
    others={k:np.arange(m,m+len(main_faces),dtype='i4') for k,m in [('front',0),('back',len(main_faces))]}

    def join(port,params,kind,sign):
        front=list(port)
        if (front[0],front[1]) in boundary:
            front.reverse()
        aft=[k+h for k in front]
        assert all((b,a) in boundary for a,b in zip(front,front[1:]))
        assert all((a,b) in boundary for a,b in zip(aft,aft[1:]))
        rows=[front]; n=len(front)
        for t in params:
            jj=[]
            for p,q in zip(front,aft):
                b=(1.-t)*P[p]+t*P[q]
                if kind=='shoulder':
                    b[1]+=.005*math.sin(math.pi*t)
                else:
                    b[0]+=sign*.004*math.sin(math.pi*t)
                jj.append(len(P));P.append(b)
            rows.append(jj)
        rows.append(aft)
        base=len(F);fids=[[] for _ in range(n-1)]
        for a,b in zip(rows,rows[1:]):
            for j in range(n-1):
                fids[j].extend((len(F),len(F)+1))
                F.extend(((a[j],a[j+1],b[j+1]),(a[j],b[j+1],b[j])))
        assert len(F)>base
        return fids,front,aft

    for side,sign,col in [('R',-1.,0),('L',1.,nc-1)]:
        join([r*nc+col for r in range(SIDE_LAST+1)],(.25,.50,.75),'side',sign)
    last=(nr-1)*nc
    for side,sign,lo in [('R',-1.,1),('L',1.,20)]:
        strips,front,aft=join([last+lo+j for j in range(4)],(.20,.40,.60,.80),'shoulder',sign)
        for a,j in enumerate((0,2)):
            others[f'strap_{side}_strip_{a}']=np.array(strips[j],dtype='i4')
            others[f'strap_{side}_front_edge_{a}']=np.array(front[j:j+2],dtype='i4')
            others[f'strap_{side}_back_edge_{a}']=np.array(aft[j:j+2],dtype='i4')
    p=np.array(P,dtype='<f4')
    f=np.array(F,dtype='i4')
    edges=np.linalg.norm(p[f]-np.roll(p[f],-1,axis=1),axis=2)
    if edges.max()>.090:
        raise ValueError(f'new cage panel projected bound made an overlong edge: {edges.max()*1000.:.3f} mm')
    j,w=skin_field(stock,p)
    probes=np.array([rf*nc+CELL_HALF+t+side for rf in (2,6,10,14) for side in (0,h) for t in (0,)],dtype='i4')
    return dict(pos=p,faces=f,js=j,ws=w,alpha=np.array(1.,dtype='<f4'),containment_probes=probes,**others)
