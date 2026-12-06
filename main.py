import json,math,os
M={"base":8.0082,"lr":0.02,"trees":[[6,7.48,[1,3.28,[3,4.81,-20,-13],[20,6.4,-10,2]],[1,5.82,[6,8.23,-1,6],[7,4.28,16,3]]],[6,7.37,[1,2.92,[21,0.00929,-20,-15],[20,6.4,-9,1]],[1,5.56,[1,4.69,-1,4],[18,0.555,5,14]]],[6,7.15,[1,2.52,[6,5.36,-19,-14],[6,6.55,-11,-6]],[1,5.34,[6,8.2,-2,3],[18,0.581,4,11]]],[6,6.98,[1,2.67,[21,0.00586,-18,-13],[7,1.87,-1,-8]],[1,5.78,[6,8.68,-1,4],[13,0.262,11,0]]],[1,4.52,[6,6.15,[6,5.34,-15,-10],[6,7.04,-6,-2]],[1,6.22,[18,0.512,-1,4],[13,0.268,11,1]]],[1,4.53,[6,6.15,[21,0.00609,-13,-8],[1,3.65,-5,-2]],[6,8.95,[14,0.00146,4,0],[14,0.778,4,11]]],[1,4.52,[21,0.0144,[21,0.00487,-11,-7],[18,0.254,-6,-2]],[18,0.734,[14,0.329,3,-1],[6,11.5,4,13]]],[6,7.73,[6,5.75,[3,3.45,-9,-7],[7,0.896,4,-3]],[1,6.58,[17,6.62,3,-1],[13,0.244,8,0]]],[1,5.1,[6,6.49,[1,2.14,-7,-4],[13,-0.173,-5,-1]],[19,0.654,[7,4.55,3,-2],[6,11.3,3,11]]],[6,9.01,[1,3.45,[6,4.93,-7,-4],[7,0.896,3,-1]],[18,0.428,[3,7.78,-5,-1],[6,10.5,2,7]]],[6,8.59,[1,3.68,[3,4.17,-5,-2],[15,0.0468,0,-2]],[17,6.73,[6,11.6,3,11],[7,1.7,3,-2]]],[6,9.54,[21,0.0363,[6,5.05,-4,-2],[10,2.54,-1,1]],[7,3.88,[19,0.5,2,6],[5,11.4,0,-5]]],[6,9.83,[6,6.5,[6,4.93,-4,-2],[7,0.896,3,0]],[14,0.639,[21,0.609,-2,2],[11,0.41,1,7]]],[7,4.81,[6,9.9,[16,1.12,4,0],[17,6.62,5,1]],[0,9.76,[15,0.268,-2,-4],[20,0.867,1,-1]]],[1,6.64,[7,4.86,[11,0.637,-1,1],[12,0.0244,-1,-3]],[7,3.92,[12,0.083,2,7],[2,7.98,-3,1]]],[1,5.1,[21,0.00723,[3,3.38,-3,-2],[18,0.329,-2,0]],[11,0.323,[5,11.4,2,-1],[19,0.731,2,6]]],[1,6.59,[15,0.0536,[19,0.577,0,2],[15,0.385,-1,-4]],[19,0.731,[11,0.411,-1,2],5]],[7,4.55,[6,11.1,[11,0.202,-1,1],[14,0.617,-1,4]],[4,8.81,[6,8.26,-1,-4],[7,4.84,2,0]]],[20,1.24,[4,7.78,[16,3.19,-1,-3],[7,4.81,1,-1]],[11,0.347,[3,8.33,-2,2],[13,0.312,3,-2]]],[1,6.64,[15,0.00541,[16,3.84,1,-1],[15,0.384,-1,-3]],[19,0.731,[0,7.5,3,1],5]]]}
S=.725042910856442
W=[1/math.log2(r+2) for r in range(10)]
def L(x,y):
 n=len(x)
 if n<2:return 0.,0.,0.
 a=sum(x)/n;b=sum(y)/n;q=sum((v-a)**2 for v in x)
 if q<=0:return 0.,0.,0.
 s=sum((v-a)*(w-b) for v,w in zip(x,y))/q
 t=sum((w-b)**2 for w in y)
 e=sum((w-(b+s*(v-a)))**2 for v,w in zip(x,y))
 return s,(max(0.,1-e/t) if t>1e-9 else 0.),y[-1]-(b+s*(x[-1]-a))
def F(g):
 d=[float(v) for v in g["daily_visits"]]
 if len(d)<14:d=[0.]*(14-len(d))+d
 d=d[-14:]
 V=float(g["visits"]);A=float(g["favorites"]);E=float(g["avg_session_min"]);G=float(g["days_since_release"])
 T=sum(d);P=max(0.,V-T);N=max(1.,100000.-V);a=d[-1];b=sum(d[-3:]);c=sum(d[-7:]);e=sum(d[-6:-3])
 z=[(i,v) for i,v in enumerate(d) if v>0];n=len(z);h=n/(n+4.) if n else 0.
 if n>=2:s,r,u=L([i for i,_ in z],[math.log(v+1) for _,v in z])
 else:s,r,u=0.,0.,0.
 if n>=3:q,_,_=L([i for i,_ in z[-5:]],[math.log(v+1) for _,v in z[-5:]])
 else:q=s
 y=sorted(d,reverse=True);pk=y[0];sd=y[1];o=sorted(d);md=.5*(o[6]+o[7])
 s2=min(100.,(sd+1)/(md+1));sm=min(100.,(pk+1)/(md+1));dp=(a+1)/(pk+1)
 uf=sum(1 for i in range(1,14) if d[i]>d[i-1])/13.
 lv=b/3.;gg=math.exp(max(-.25,min(.35,s*h)))-1
 fc=max(.85,min(1.4,1+gg))
 ea=lv*fc*(fc**30-1)/(fc-1) if abs(fc-1)>1e-9 else 30*lv
 fr=A/max(1.,V)
 return [math.log(V+1),math.log(a+1),math.log(b+1),math.log(c+1),math.log(P+1),math.log(N),math.log(ea+1),math.log(G+1),n/14,fr,math.log(E+1),fr*E,s*h,q*h,r,u,s2,sm,dp,uf,(b+10)/(e+10),min(100.,b/(N/30))]
def U(x):
 s=M["base"]
 for t in M["trees"]:
  n=t
  while isinstance(n,list):n=n[2] if x[n[0]]<=n[1] else n[3]
  s+=M["lr"]*n
 return s
def P(z):return .5*(1+math.erf(z/math.sqrt(2)))
def B(v):
 d=[1.]+[0.]*10
 for p in v:
  q=1-p;d[10]+=d[9]*p
  for m in range(9,0,-1):d[m]=d[m]*q+d[m-1]*p
  d[0]*=q
 return d
def K(ps):
 km=min(10,len(ps))
 if not km:return 0
 bv=B(ps)[0];bk=0
 for k in range(1,km+1):
  r=B(ps[k:]);ac=0.
  for mask in range(1<<k):
   pr=1.;gt=0.;h=0
   for i in range(k):
    if mask>>i&1:pr*=ps[i];gt+=W[i];h+=1
    else:pr*=1-ps[i]
   if not pr:continue
   for tr in range(11):
    pt=r[tr]
    if not pt:continue
    dn=sum(W[:max(k,min(h+tr,10))]);sc=gt/dn
    ac+=pr*pt*(.5*sc+.5*((sc>=.2)+(sc>=.4)+(sc>=.6))/3)
  if ac>bv:bv=ac;bk=k
 if bk==0 and 0<len(ps)<=10:bk=1
 return bk
def R(gs):
 o=[]
 for g in gs:
  if g["visits"]>=25000:continue
  m=U(F(g));o.append((str(g["id"]),P((m-math.log(max(1.,100000.-float(g["visits"]))))/S)))
 o.sort(key=lambda t:(-t[1],t[0]))
 return [g for g,_ in o[:K([p for _,p in o])]]
def main():
 i=os.environ.get("MAKEFUN_INPUT_DIR","/input");u=os.environ.get("MAKEFUN_OUTPUT_DIR","/output")
 os.makedirs(u,exist_ok=True)
 for n in sorted(os.listdir(i)):
  if not n.endswith(".in"):continue
  with open(os.path.join(i,n)) as f:s=json.load(f)
  with open(os.path.join(u,n[:-3]+".out"),"w") as f:json.dump({"ranked":R(s.get("games",[]))},f,separators=(",",":"))
if __name__=="__main__":main()
