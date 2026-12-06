import json,os
from math import log,log2,exp,erf,sqrt
M=json.loads(
    '{"base":8.0082,"lr":0.02,"trees":[[6,7.48,[1,3.28,[3,4.81,-20,-13],[20,6.4,-10,2]],[1,5.82,[6,8.23,-1,6],[7,4.28,16,3]]],[6,7.37,[1,2.92,[21,0.00929,-20,-15],[20,6.4,-9,1]],[1,5.56,[1,4.69,-1,4],[18,0.555,5,14]]],[6,7.15,[1,2.52,[6,5.36,-19,-14],[6,6.55,-11,-6]],[1,5.34,[6,8.2,-2,3],[18,0.581,4,11]]],[6,6.98,[1,2.67,[21,0.00586,-18,-13],[7,1.87,-1,-8]],[1,5.78,[6,8.68,-1,4],[13,0.262,11,0]]],[1,4.52,[6,6.15,[6,5.34,-15,-10],[6,7.04,-6,-2]],[1,6.22,[18,0.512,-1,4],[13,0.268,11,1]]],[1,4.53,[6,6.15,[21,0.00609,-13,-8],[1,3.65,-5,-2]],[6,8.95,[14,0.00146,4,0],[14,0.778,4,11]]],[1,4.52,[21,0.0144,[21,0.00487,-11,-7],[18,0.254,-6,-2]],[18,0.734,[14,0.329,3,-1],[6,11.5,4,13]]],[6,7.73,[6,5.75,[3,3.45,-9,-7],[7,0.896,4,-3]],[1,6.58,[17,6.62,3,-1],[13,0.244,8,0]]],[1,5.1,[6,6.49,[1,2.14,-7,-4],[13,-0.173,-5,-1]],[19,0.654,[7,4.55,3,-2],[6,11.3,3,11]]],[6,9.01,[1,3.45,[6,4.93,-7,-4],[7,0.896,3,-1]],[18,0.428,[3,7.78,-5,-1],[6,10.5,2,7]]],[6,8.59,[1,3.68,[3,4.17,-5,-2],[15,0.0468,0,-2]],[17,6.73,[6,11.6,3,11],[7,1.7,3,-2]]],[6,9.54,[21,0.0363,[6,5.05,-4,-2],[10,2.54,-1,1]],[7,3.88,[19,0.5,2,6],[5,11.4,0,-5]]],[6,9.83,[6,6.5,[6,4.93,-4,-2],[7,0.896,3,0]],[14,0.639,[21,0.609,-2,2],[11,0.41,1,7]]],[7,4.81,[6,9.9,[16,1.12,4,0],[17,6.62,5,1]],[0,9.76,[15,0.268,-2,-4],[20,0.867,1,-1]]],[1,6.64,[7,4.86,[11,0.637,-1,1],[12,0.0244,-1,-3]],[7,3.92,[12,0.083,2,7],[2,7.98,-3,1]]],[1,5.1,[21,0.00723,[3,3.38,-3,-2],[18,0.329,-2,0]],[11,0.323,[5,11.4,2,-1],[19,0.731,2,6]]],[1,6.59,[15,0.0536,[19,0.577,0,2],[15,0.385,-1,-4]],[19,0.731,[11,0.411,-1,2],5]],[7,4.55,[6,11.1,[11,0.202,-1,1],[14,0.617,-1,4]],[4,8.81,[6,8.26,-1,-4],[7,4.84,2,0]]],[20,1.24,[4,7.78,[16,3.19,-1,-3],[7,4.81,1,-1]],[11,0.347,[3,8.33,-2,2],[13,0.312,3,-2]]],[1,6.64,[15,0.00541,[16,3.84,1,-1],[15,0.384,-1,-3]],[19,0.731,[0,7.5,3,1],5]]]}'
)

S=0.725042910856442
T=100000.0
W=[1/log2(i+2) for i in range(10)]


def F(xs,ys):
    n=len(xs)
    if n<2:return 0.0,0.0,0.0
    mx=sum(xs)/n;my=sum(ys)/n
    sp=sum((x-mx)**2 for x in xs)
    if sp<=0:return 0.0,0.0,0.0
    sl=sum((x-mx)*(y-my) for x,y in zip(xs,ys))/sp
    tv=sum((y-my)**2 for y in ys)
    rv=sum((y-(my+sl*(x-mx)))**2 for x,y in zip(xs,ys))
    r2=max(0.0,1-rv/tv) if tv>1e-9 else 0.0
    return sl,r2,ys[-1]-(my+sl*(xs[-1]-mx))


def G(g):
    d=[float(v) for v in g["daily_visits"]]
    if len(d)<14:d=[0.0]*(14-len(d))+d
    d=d[-14:]
    v=float(g["visits"]);fv=float(g["favorites"])
    se=float(g["avg_session_min"]);ag=float(g["days_since_release"])
    bw=max(0.0,v-sum(d));sn=max(1.0,T-v)
    ld=d[-1];l3=sum(d[-3:]);l7=sum(d[-7:]);p3=sum(d[-6:-3])
    a=[(i,x) for i,x in enumerate(d) if x>0]
    na=len(a);sh=na/(na+4.0) if na else 0.0
    if na>=2:
        rs,r2,lr=F([i for i,_ in a],[log(x+1.0) for _,x in a])
    else:
        rs,r2,lr=0.0,0.0,0.0
    sl=rs*sh
    if na>=3:
        tl=a[-5:]
        r5,_,_=F([i for i,_ in tl],[log(x+1.0) for _,x in tl])
    else:
        r5=rs
    ds=sorted(d,reverse=True);pk=ds[0];ru=ds[1]
    md=0.5*(sorted(d)[6]+sorted(d)[7])
    lv=l3/3.0
    gr=exp(max(-0.25,min(0.35,sl)))-1.0
    fc=max(0.85,min(1.4,1.0+gr))
    if abs(fc-1.0)>1e-9:
        pa=lv*fc*(fc**30-1.0)/(fc-1.0)
    else:
        pa=30.0*lv
    fr=fv/max(1.0,v)
    return [
        log(v+1.0),log(ld+1.0),log(l3+1.0),log(l7+1.0),log(bw+1.0),
        log(sn),log(pa+1.0),log(ag+1.0),na/14.0,fr,log(se+1.0),fr*se,
        sl,r5*sh,r2,lr,min(100.0,(ru+1.0)/(md+1.0)),
        min(100.0,(pk+1.0)/(md+1.0)),(ld+1.0)/(pk+1.0),
        sum(1 for i in range(1,14) if d[i]>d[i-1])/13.0,
        (l3+10.0)/(p3+10.0),min(100.0,l3/(sn/30.0)),
    ]


def P(g):
    d=G(g);t=0.0
    for tr in M["trees"]:
        nd=tr
        while isinstance(nd,list):nd=nd[2] if d[nd[0]]<=nd[1] else nd[3]
        t+=nd
    mu=M["base"]+M["lr"]*t
    gap=log(max(1.0,T-float(g["visits"])))
    return 0.5*(1.0+erf((mu-gap)/S/sqrt(2.0)))


def H(ps):
    d=[1.0]+[0.0]*10
    for p in ps:
        q=1.0-p
        d[10]+=d[9]*p
        for m in range(9,0,-1):d[m]=d[m]*q+d[m-1]*p
        d[0]*=q
    return d


def K(ps):
    n=len(ps)
    if n==0:return 0
    bk=0;bu=H(ps)[0]
    for k in range(1,min(10,n)+1):
        rest=H(ps[k:]);u=0.0
        for mask in range(1<<k):
            pp=1.0;gn=0.0;h=0
            for i in range(k):
                if (mask>>i)&1:pp*=ps[i];gn+=W[i];h+=1
                else:pp*=1.0-ps[i]
            if pp==0.0:continue
            for e in range(11):
                rp=rest[e]
                if rp==0.0:continue
                sc=gn/sum(W[:max(k,min(h+e,10))])
                bars=((sc>=0.2)+(sc>=0.4)+(sc>=0.6))/3.0
                u+=pp*rp*(0.5*sc+0.5*bars)
        if u>bu:bu=u;bk=k
    if bk==0 and 0<n<=10:bk=1
    return bk


def R(gs):
    sc=[]
    for g in gs:
        if g["visits"]>=25000:continue
        sc.append((str(g["id"]),P(g)))
    sc.sort(key=lambda pr:(-pr[1],pr[0]))
    return [i for i,_ in sc[:K([p for _,p in sc])]]


if __name__=="__main__":
    idir=os.environ.get("MAKEFUN_INPUT_DIR","/input")
    odir=os.environ.get("MAKEFUN_OUTPUT_DIR","/output")
    os.makedirs(odir,exist_ok=True)
    for nm in sorted(os.listdir(idir)):
        if not nm.endswith(".in"):continue
        with open(os.path.join(idir,nm)) as fh:snap=json.load(fh)
        res={"ranked":R(snap.get("games",[]))}
        with open(os.path.join(odir,nm[:-3]+".out"),"w") as fh:
            json.dump(res,fh,separators=(",",":"))
