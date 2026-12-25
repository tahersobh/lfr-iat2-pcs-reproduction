"""Python counterpart to LFR V3 R. 1000 outer replications default; 12000 retained + 2000 burn-in, thin=1. Pilot: --reps 20. Requires numpy scipy pandas numba matplotlib."""
import os
os.environ['OPENBLAS_NUM_THREADS']='1'; os.environ['OMP_NUM_THREADS']='1'
import argparse,time,math,pickle,json
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np,pandas as pd
from scipy.special import logsumexp,gammaln,ndtri,expit
from scipy.optimize import brentq,minimize
from scipy.stats import rankdata,gaussian_kde
from numba import njit
TRUE=np.array([.6,.4]); T0=.5; SEED=20261113; RATE=np.array([1.5,1.5]); METHODS=['MLE','MPS','B_MCMC','B_IS']; PARAMS=['alpha','beta','S','h']
def quantities(p):
 p=np.asarray(p);return np.stack((p[...,0],p[...,1],np.exp(-p[...,0]*T0-p[...,1]*T0*T0/2),p[...,0]+T0*p[...,1]),axis=-1)
def plan(n,m,s,rng):
 total=n-m;k=m-1
 if s in ('R4','R5'):
  p=.05 if s=='R4' else .20;return rng.multinomial(total,np.r_[p*(1-p)**np.arange(k),(1-p)**k])
 w=np.ones(k) if s=='R1' else np.exp((-4 if s=='R2' else 4)*np.linspace(0,1,k));v=total*w/w.sum();r=np.floor(v).astype(int);e=total-r.sum()
 if e:r[np.floor((np.arange(e)+.5)*k/e).astype(int) if s=='R1' else np.argsort(-(v-r),kind='stable')[:e]]+=1
 return np.r_[r,0]
@njit(cache=True)
def gen(n,m,R,T1,T2,p,expo):
 y=np.empty(m);r=np.zeros(m,np.int64);B=A=0;risk=n;h=d1=d2=0.
 for i in range(m):
  h+=expo[i]/risk;x=2*h/(p[0]+np.sqrt(p[0]**2+2*p[1]*h))
  if x>T2:break
  y[B]=x;B+=1;risk-=1
  if B==m:break
  if x<=T1:r[A]=R[i];A+=1;risk-=R[i]
 ts=y[B-1] if B==m else T2
 for i in range(B):
  w=1+(r[i] if i<A else 0);d1+=w*y[i];d2+=w*y[i]**2
 return y[:B],r[:A],ts,risk,np.array([d1+risk*ts,(d2+risk*ts**2)/2])
def simulate(sc,rng,p=TRUE):
 n,m=sc['n'],sc['m'];y,r,ts,rs,D=gen(n,m,plan(n,m,sc['Scheme'],rng),sc['T1'],sc['T2'],p,rng.exponential(size=m));assert len(y)+r.sum()+rs==n and ts<=sc['T2'] and np.all(np.diff(y)>0);return y,r,ts,rs,D,'III' if len(y)<m else 'I' if ts<=sc['T1'] else 'II'
def design(cal=600):
 d=[dict(n=n,m=round(n*f),Scheme=s,Group='Main',q1=.35,q2=.8) for n in [60,80,120,160] for f in [.75,.5] for s in ['R1','R2','R3','R4','R5']]+[dict(n=80,m=round(80*f),Scheme='R1',Group='Threshold',q1=q1,q2=q2) for q1,q2 in [(.15,.60),(.50,.85),(.65,.95)] for f in [.75,.5]];keys={}
 for i,s in enumerate(d):
  key=(s['n'],s['m'],s['q1'],s['q2'])
  if key not in keys:
   rng=np.random.default_rng(SEED+700001+len(keys));t=dict(s,T1=np.inf,T2=np.inf,Scheme='R1');t['T1']=np.quantile([simulate(t,rng)[2] for _ in range(cal)],s['q1']);t['T2']=max(np.quantile([simulate(t,rng)[2] for _ in range(cal)],s['q2']),t['T1']*(1+1e-8));keys[key]=(t['T1'],t['T2'])
  s['T1'],s['T2']=keys[key];s['Scenario']=f'S{i+1:02d}'
 return d
def ll(p,y,D):return np.log(p[0]+p[1]*y).sum()-D@p
def classical(s,method):
 y,r,ts,rs,D,_=s;B=len(y)
 if not B:return None,None
 scale=B/D
 if method=='MLE':
  a,b=scale;d=b*y-a;der=lambda w:np.sum(d/(a+w*d));w=0 if der(0)<=0 else 1 if der(1)>=0 else brentq(der,0,1,xtol=1e-13);p=scale*np.array([1-w,w]);X=np.column_stack((np.ones(B),y));J=(X/(X@p)[:,None]).T@(X/(X@p)[:,None]);assert ll(p,y,D)>=ll(TRUE,y,D)-1e-6
 else:
  prev=np.r_[0,y[:-1]];X=np.column_stack((y-prev,(y*y-prev*prev)/2))
  def f(p):return np.log(-np.expm1(-X@p)).sum()-D@p
  def g(p):
   u=X@p;return X.T@(np.exp(-u)/(-np.expm1(-u)))-D
  axes=[]
  for j in range(2):
   unit=np.eye(2)[j]*scale;fn=lambda x:g(unit*x)[j]*scale[j];hi=1.
   while fn(hi)>0:hi*=2
   axes.append(unit*brentq(fn,1e-12,hi,xtol=1e-12))
  if g(axes[0])[1]*scale[1]<=1e-9:p=axes[0]
  elif g(axes[1])[0]*scale[0]<=1e-9:p=axes[1]
  else:
   opt=minimize(lambda z:-f(z*scale),[.5,.5],jac=lambda z:-g(z*scale)*scale,bounds=[(1e-12,None)]*2,method='L-BFGS-B',options={'ftol':1e-13,'gtol':1e-9,'maxiter':500});p=opt.x*scale
   if np.max(np.abs(g(p)*scale))>1e-3:raise RuntimeError('MPS KKT failed')
  u=X@p;J=X.T@(X*(np.exp(-u)/(-np.expm1(-u))**2)[:,None]);assert f(p)>=f(TRUE)-1e-6
 V=np.linalg.inv(J) if B>=2 and np.all(p>0) and np.linalg.cond(J)<1e12 else None;return p,V
def delta(p,V):
 if p is None or V is None:return np.full((4,2),np.nan)
 x=quantities(p);G=np.array([[1/p[0],0],[0,1/p[1]],[-T0/(1-x[2]),-T0*T0/2/(1-x[2])],[1/x[3],T0/x[3]]]);se=np.sqrt(np.einsum('ij,jk,ik->i',G,V,G));c=np.log(x);c[2]=np.log(x[2]/(1-x[2]));a=c[:,None]+se[:,None]*np.array([-1,1])*1.95996398454
 with np.errstate(over='ignore'):b=np.exp(a);b[2]=expit(a[2]);return b
@njit(cache=True)
def _pv(a,b,X,D,kind):
 if a<0 or b<0 or a+b<=0:return -np.inf
 ans=-D[0]*a-D[1]*b
 for i in range(len(X)):
  u=a*X[i,0]+b*X[i,1]
  if u<=0:return -np.inf
  ans+=np.log(u) if kind==0 else np.log(-np.expm1(-u))
 return ans
@njit(cache=True)
def _pd(a,b,da,db,X,D,kind):
 ans=-D[0]*da-D[1]*db
 for i in range(len(X)):
  u=a*X[i,0]+b*X[i,1];v=da*X[i,0]+db*X[i,1]
  if u<=0:return np.inf
  ans+=v/u if kind==0 else v*np.exp(-u)/(-np.expm1(-u))
 return ans
@njit(cache=True)
def _profile(z,c0,c1,X,D,kind):
 # Profile at c0*alpha+c1*beta=z, with nonnegative parameters.
 if c0==0 or c1==0:
  fixed_a=z/c0 if c0>0 else 0.;fixed_b=z/c1 if c1>0 else 0.
  da=1. if c0==0 else 0.;db=1. if c1==0 else 0.
  if _pd(fixed_a,fixed_b,da,db,X,D,kind)<=0:return _pv(fixed_a,fixed_b,X,D,kind)
  hi=max(1.,len(X)/(D[0]*da+D[1]*db));lo=0.
  for _ in range(80):
   if _pd(fixed_a+hi*da,fixed_b+hi*db,da,db,X,D,kind)<=0:break
   hi*=2
  for _ in range(32):
   mid=(lo+hi)/2
   if _pd(fixed_a+mid*da,fixed_b+mid*db,da,db,X,D,kind)>0:lo=mid
   else:hi=mid
  mid=(lo+hi)/2;return _pv(fixed_a+mid*da,fixed_b+mid*db,X,D,kind)
 if z<=0:return -np.inf
 a=z/c0;b=z/c1
 if _pd(0,b,a,-b,X,D,kind)<=0:return _pv(0,b,X,D,kind)
 if _pd(a,0,a,-b,X,D,kind)>=0:return _pv(a,0,X,D,kind)
 lo=0.;hi=1.
 for _ in range(32):
  w=(lo+hi)/2
  if _pd(a*w,b*(1-w),a,-b,X,D,kind)>0:lo=w
  else:hi=w
 w=(lo+hi)/2;return _pv(a*w,b*(1-w),X,D,kind)
@njit(cache=True)
def _projection(p,X,D,kind,t0):
 ans=np.full((4,2),np.nan);cut=_pv(p[0],p[1],X,D,kind)-1.920729410347062
 cs=np.array([[1.,0.],[0.,1.],[t0,t0*t0/2],[1.,t0]])
 for j in range(4):
  c0,c1=cs[j];center=c0*p[0]+c1*p[1]
  if _profile(0.,c0,c1,X,D,kind)>=cut:lower=0.
  else:
   lo=0.;hi=center
   for _ in range(32):
    mid=(lo+hi)/2
    if _profile(mid,c0,c1,X,D,kind)<cut:lo=mid
    else:hi=mid
   lower=(lo+hi)/2
  lo=center;hi=max(2*center,0.1)
  for _ in range(80):
   if _profile(hi,c0,c1,X,D,kind)<cut:break
   hi*=2
  for _ in range(32):
   mid=(lo+hi)/2
   if _profile(mid,c0,c1,X,D,kind)>=cut:lo=mid
   else:hi=mid
  upper=(lo+hi)/2
  if j==2:ans[j,0]=np.exp(-upper);ans[j,1]=np.exp(-lower)
  else:ans[j,0]=lower;ans[j,1]=upper
 return ans

def profile_intervals(p,s,method):
 if p is None or not np.all(np.isfinite(p)) or not len(s[0]):return np.full((4,2),np.nan)
 y=s[0];D=s[4];kind=int(method=='MPS')
 if kind:
  prev=np.r_[0,y[:-1]];X=np.column_stack((y-prev,(y*y-prev*prev)/2))
 else:X=np.column_stack((np.ones(len(y)),y))
 return _projection(p,X,D,kind,T0)

def exact(s,rate):
 y,_,_,_,D,_=s;B=len(y);lc=np.r_[0.,np.full(B,-np.inf)]
 for i,x in enumerate(y,1):lc[1:i+1]=np.logaddexp(lc[1:i+1],lc[:i]+np.log(x))
 k=np.arange(B+1);sh=np.column_stack((1+B-k,1+k));r=D+rate;lw=lc+(gammaln(sh)-sh*np.log(r)).sum(axis=1);w=np.exp(lw-logsumexp(lw));mu=w@(sh/r);S=w@np.exp(-sh@np.log1p(np.array([T0,T0*T0/2])/r));return np.r_[mu,S,mu[0]+T0*mu[1]]
@njit(cache=True)
def target_scalar(e0,e1,y,r0,r1):
 if abs(e0)>700 or abs(e1)>700:return -np.inf
 a=np.exp(e0);b=np.exp(e1);v=e0+e1-r0*a-r1*b
 if len(y)==0:return v
 # Algebraic scaling of the positive likelihood polynomial; fallback to logs
 # if the product becomes too small. No approximation to the target density.
 scale=a+b*y[-1]
 if not np.isfinite(scale) or scale<=0:return -np.inf
 aa=a/scale;bb=b/scale;prod=1.
 for x in y:prod*=aa+bb*x
 if prod>1e-250:return v+len(y)*np.log(scale)+np.log(prod)
 for x in y:v+=np.log(a+b*x)
 return v
@njit(cache=True)
def target(e,y,r):return target_scalar(e[0],e[1],y,r[0],r[1])
@njit(cache=True)
def mcmc(y,r,init,seed,keep,burn):
 np.random.seed(seed);e=np.log(init);lp=target(e,y,r);sd=np.full(2,.12);acc=np.zeros(2);batch=np.zeros(2);draw=np.empty((keep,2))
 for i in range(burn+keep):
  for j in range(2):
   cand=e[j]+np.random.normal()*sd[j];v=target_scalar(cand if j==0 else e[0],cand if j==1 else e[1],y,r[0],r[1])
   if np.log(np.random.random())<v-lp:
    e[j]=cand;lp=v
    if i<burn:batch[j]+=1
    else:acc[j]+=1
  if i<burn and (i+1)%50==0:
   for j in range(2):sd[j]*=np.exp(max(-.2,min(.2,batch[j]/50-.4)));batch[j]=0
  if i>=burn:
   draw[i-burn,0]=np.exp(e[0]);draw[i-burn,1]=np.exp(e[1])
 return draw,acc/keep
def shortest(x,w=None,mass=.95):
 n=len(x)
 if w is None:
  x=np.sort(x);k=math.ceil(mass*n);i=np.argmin(x[k-1:]-x[:n-k+1]);return np.array([x[i],x[i+k-1]])
 o=np.argsort(x);x=x[o];w=w[o]/w.sum();c=np.r_[0,np.cumsum(w)];c[-1]=1.;i=np.flatnonzero(c[:-1]<=1-mass+1e-14);j=np.clip(np.searchsorted(c,np.minimum(c[i]+mass,1),side='left')-1,i,n-1);k=np.argmin(x[j]-x[i]);return np.array([x[i[k]],x[j[k]]])
def importance(s,init,rng,M,rate):
 y,_,_,_,D,_=s;r=D+rate;mu=init.copy()
 for _ in range(20):
  u=mu[0]/(mu[0]+mu[1]*y);mu=(1+np.array([u.sum(),len(y)-u.sum()]))/r
 sh=np.maximum(.5,(1+r*mu)/4);ra=sh/mu;sh0=np.ones(2);ra0=np.minimum(r/2,1/mu);choose=rng.random(M)<.85;x=rng.gamma(np.where(choose[:,None],sh,sh0),1/np.where(choose[:,None],ra,ra0))
 def lg(a,b):return (a*np.log(b)-gammaln(a)+(a-1)*np.log(x)-b*x).sum(axis=1)
 lq=np.logaddexp(np.log(.85)+lg(sh,ra),np.log(.15)+lg(sh0,ra0));lp=-x@r
 if len(y):
  scale=x[:,0]+x[:,1]*y[-1];aa=x[:,0]/scale;bb=x[:,1]/scale;prod=np.ones(M)
  for v in y:prod*=aa+bb*v
  ok=prod>1e-250;lp[ok]+=len(y)*np.log(scale[ok])+np.log(prod[ok])
  if not np.all(ok):
   for v in y:lp[~ok]+=np.log(x[~ok,0]+x[~ok,1]*v)
 lw=lp-lq;w=np.exp(lw-logsumexp(lw));v=quantities(x);return w@v,np.array([shortest(v[:,j],w) for j in range(4)]),1/(w@w),w.max()
def job(args):
 sc,reps,keep,burn,M,boot,rate,*extras=args;offset=extras[0] if extras else 0;classical_interval=extras[1] if len(extras)>1 else "profile";raw=[];cases=[];diags=[];errors=[];truth=quantities(TRUE);sid=int(sc['Scenario'][1:])
 for i in range(offset+1,offset+reps+1):
  seed=SEED+sid*100000+i;s=simulate(sc,np.random.default_rng(seed));y,r,ts,rs,D,case=s;ref=exact(s,rate);row=dict(Scenario=sc['Scenario'],Replicate=i,Case=case,B=len(y),A=len(r),Rstar=rs,Tstar=ts);ans=[];fits=[]
  for method in METHODS[:2]:
   t=time.perf_counter()
   try:p,V=classical(s,method)
   except Exception as e:p=V=None;errors.append((sc['Scenario'],i,method,str(e)))
   fits.append(p);row[method+'_boundary']=np.nan if p is None else int(np.any(p==0));ci=profile_intervals(p,s,method) if classical_interval=="profile" else delta(p,V)
   if boot and method=='MPS' and p is not None:
    br=np.random.default_rng(seed+50000000);draw=[]
    for _ in range(boot):
     try:
      q,_=classical(simulate(sc,br,p),method)
      if q is not None:draw.append(quantities(q))
     except Exception:pass
    ci=np.quantile(draw,[.025,.975],axis=0).T if len(draw)>=max(40,math.ceil(.9*boot)) else np.full((4,2),np.nan)
   ans.append((quantities(p) if p is not None else np.full(4,np.nan),ci,time.perf_counter()-t))
  init=fits[0] if fits[0] is not None and np.all(fits[0]>0) else np.array([1/ts,1/ts**2]);t=time.perf_counter();d,acc=mcmc(y,D+rate,init,seed+30000000,keep,burn);v=quantities(d);ans.append((v.mean(axis=0),np.array([shortest(v[:,j]) for j in range(4)]),time.perf_counter()-t));t=time.perf_counter();e,ci,ess,mw=importance(s,init,np.random.default_rng(seed+40000000),M,rate);ans.append((e,ci,time.perf_counter()-t));cases.append(row);diags.append(dict(Scenario=sc['Scenario'],Replicate=i,Accept_alpha=acc[0],Accept_beta=acc[1],IS_ESS=ess,IS_max_weight=mw,IS_low_ESS=int(ess<100)))
  for j,(est,ci,elapsed) in enumerate(ans):
   for k in range(4):
    lo,hi=ci[k];valid=np.isfinite(lo) and np.isfinite(hi) and hi>=lo and np.isfinite(est[k]);raw.append((sc['Scenario'],i,METHODS[j],PARAMS[k],truth[k],est[k],lo,hi,valid,valid and lo<=truth[k]<=hi,hi-lo if valid else np.nan,ref[k] if j>=2 else np.nan,elapsed))
 return raw,cases,diags,errors
def checkpoint_job(args):
 task,path=args;path=Path(path)
 if path.exists():
  with path.open('rb') as f:return pickle.load(f)
 result=job(task);tmp=path.with_suffix('.tmp')
 with tmp.open('wb') as f:pickle.dump(result,f,protocol=5)
 os.replace(tmp,path);return result
def summary(raw,reps):
 rows=[]
 for (sc,m,p),z in raw.groupby(['Scenario','Method','Parameter'],sort=False):
  e=z.Estimate-z['True'];ok=np.isfinite(e);iv=z.Valid;er=e[ok];rows.append(dict(Scenario=sc,Method=m,Parameter=p,Attempted=reps,Success=int(ok.sum()),Valid_intervals=int(iv.sum()),Interval_rate=iv.sum()/reps,Mean=z.Estimate[ok].mean(),Bias=er.mean(),RMSE=np.sqrt((er**2).mean()),MRAB=(abs(er)/abs(z['True'][ok])).mean(),AIL=z.Length[iv].mean(),CP_all=z.Covered.sum()/reps,CP_valid=z.Covered[iv].mean(),Numerical_RMSE=np.sqrt(((z.Estimate-z.Exact)**2).mean()),Elapsed=z.Elapsed.mean()))
 return pd.DataFrame(rows)
def tex_row(c,star=False):
 return ' & '.join(map(str,c))+r' \\'+('*' if star else '')
def tex_rules(start,w,count=4):
 return ' '.join(r'\cmidrule(lr){%d-%d}'%(start+j*w,start+(j+1)*w-1) for j in range(count))
def tex_begin(title,label,spec):
 return [r'\begin{table}[H]',r'\simtabstyle',r'\caption{'+title+'}',r'\label{'+label+'}',r'\begin{adjustbox}{max totalsize={\linewidth}{0.86\textheight}}',r'\begin{tabular}{'+spec+'}',r'\toprule']
TEX_END=[r'\bottomrule',r'\end{tabular}',r'\end{adjustbox}',r'\end{table}','']
def fmt(v,d=4):return '--' if not np.isfinite(v) else f'{v:.{d}f}'
def tables(met,d,out,boot,reps,interval="profile"):
 ix=met.set_index(['Scenario','Method','Parameter']);names=dict(alpha=r'$\alpha$',beta=r'$\beta$',S=r'$S(0.5)$',h=r'$h(0.5)$');lines=[]
 def vals(sc,p,metrics):return [fmt(ix.loc[(sc,m,p),k],3 if k=='CP_all' else 4) for m in METHODS for k in metrics]
 def multi(labels,w):return [r'\multicolumn{%d}{c}{%s}'%(w,x) for x in labels]
 for tag,scs in [('n60_80',[s for s in d if s['Group']=='Main' and s['n']<=80]),('n120_160',[s for s in d if s['Group']=='Main' and s['n']>80]),('threshold',[s for s in d if s['Group']=='Threshold'])]:
  if not scs:continue
  sens=tag=='threshold';lead=['$n$','$m$',r'$\mathbf{R}$']+(['Pair'] if sens else []);L=len(lead)
  for kind in ['parameters','functions','intervals']:
   inter=kind=='intervals';ps=['alpha','beta'] if kind=='parameters' else ['S','h'];metrics=['AIL','CP_all'] if inter else ['Bias','RMSE','MRAB'];w=len(metrics);hdr=['MLE','MPS','MCMC-HPD','IS-HPD'] if inter else ['MLE','MPS','B-MCMC','B-IS']
   for chunk in range(0,len(scs),20):
    block=scs[chunk:chunk+20];title=('Interval estimation (MLE '+('profile likelihood' if interval=='profile' else 'log/logit delta')+'; MPS '+('bootstrap' if boot else 'profile-spacing approximation' if interval=='profile' else 'curvature')+'; CP is unconditional)' if inter else 'Point estimation of '+('LFR parameters' if kind=='parameters' else r'$S(0.5)$ and $h(0.5)$')+' (MRAB is a proportion)')+f'; {reps} replications per scenario.';label='tab:lfr_'+kind+'_'+tag+'_'+str(chunk//20+1)
    spec='@{}'+'c'*L+('c*{4}{rr}c*{4}{rr}' if inter else 'c*{4}{rrr}')+'@{}';lines+=tex_begin(title,label,spec)
    if inter:
     lines += [tex_row(lead+[r'\multicolumn{9}{c}{Parameters}',r'\multicolumn{9}{c}{Reliability and hazard}']),r'\cmidrule(lr){%d-%d} \cmidrule(lr){%d-%d}'%(L+1,L+9,L+10,L+18),tex_row(['']*L+['Est.']+multi(hdr,2)+['Est.']+multi(hdr,2)),tex_rules(L+2,2)+' '+tex_rules(L+11,2),tex_row(['']*L+['']+['AIL',r'CP$_{\rm all}$']*4+['']+['AIL',r'CP$_{\rm all}$']*4),r'\midrule']
    else:lines += [tex_row(lead+['Est.']+multi(hdr,3)),tex_rules(L+2,3),tex_row(['']*(L+1)+metrics*4),r'\midrule']
    for sc in block:
     first=[sc['n'],sc['m'],sc['Scheme']]+([f"Q{[.15,.50,.65].index(sc['q1'])+1}"] if sens else [])
     for j in range(2):
      pp=['alpha','beta'][j] if inter else ps[j];cells=(first if j==0 else ['']*L)+[names[pp]]+vals(sc['Scenario'],pp,metrics)
      if inter:
       q=['S','h'][j];cells += [names[q]]+vals(sc['Scenario'],q,metrics)
      lines.append(tex_row(cells,j==0))
     if sc is not block[-1]:lines.append(r'\hline')
    lines+=TEX_END
 (out/'Paper_tables.tex').write_text('\n'.join(lines))
def supporting_tables(out,d,reps):
 ca=pd.read_csv(out/'cases.csv');diag=pd.read_csv(out/'Algorithm_diagnostics_raw.csv');met=pd.read_csv(out/'MC_summary.csv');ds=pd.DataFrame(d)
 a=tex_begin('Common time thresholds calibrated using independent balanced-design experiments.','tab:lfr_thresholds','@{}cccrrrr@{}');a += [tex_row(['$n$','$m$','Design','$q_1$','$q_2$','$T_1$','$T_2$']),r'\midrule']
 for _,s in ds.drop_duplicates(['n','m','q1','q2']).iterrows():a.append(tex_row([s.n,s.m,'Main' if s.Group=='Main' else 'Q'+str([.15,.50,.65].index(s.q1)+1),fmt(s.q1,2),fmt(s.q2,2),fmt(s.T1),fmt(s.T2)]))
 (out/'Threshold_table.tex').write_text('\n'.join(a+TEX_END))
 lines=[]
 for start in range(0,len(d),24):
  a=tex_begin(f'Censoring case counts and boundary-solution counts; {reps} replications per scenario.','tab:lfr_cases_'+str(start//24+1),'@{}cccrrrrrrr@{}');a += [tex_row(['Code','$n$','$m$','R','I','II','III','MLE bd.','MPS bd.','B=0']),r'\midrule']
  for s in d[start:start+24]:
   z=ca[ca.Scenario==s['Scenario']];a.append(tex_row([s['Scenario'],s['n'],s['m'],s['Scheme'],*[int((z.Case==c).sum()) for c in ['I','II','III']],int(z.MLE_boundary.sum()),int(z.MPS_boundary.sum()),int((z.B==0).sum())]))
  lines+=a+TEX_END
 (out/'Case_boundary_table.tex').write_text('\n'.join(lines))
 lines=[]
 for start in range(0,len(d),24):
  a=tex_begin(f'Mean MCMC acceptance rates, importance sampling effective sample size and maximum weight; {reps} replications per scenario.','tab:lfr_alg_'+str(start//24+1),'@{}crrrrr@{}');a += [tex_row(['Code',r'Accept $\alpha$',r'Accept $\beta$','IS ESS','Max weight','ESS<100']),r'\midrule']
  for s in d[start:start+24]:
   z=diag[diag.Scenario==s['Scenario']];a.append(tex_row([s['Scenario'],fmt(z.Accept_alpha.mean(),3),fmt(z.Accept_beta.mean(),3),fmt(z.IS_ESS.mean(),1),fmt(z.IS_max_weight.mean(),4),int(z.IS_low_ESS.sum())]))
  lines+=a+TEX_END
 (out/'Algorithm_table.tex').write_text('\n'.join(lines))
 f=out/'Multichain_diagnostics.csv'
 if f.exists() and f.stat().st_size>10:
  z=pd.read_csv(f);a=tex_begin('Four-chain convergence diagnostics for two independently selected samples (12,000 retained draws per chain in the full study).','tab:lfr_multichain','@{}ccrrrrrr@{}');a += [tex_row(['Code','Quantity','Truth','MCMC mean','Exact mean',r'$\widehat R$','ESS','MCSE']),r'\midrule'];nm={'alpha':r'$\alpha$','beta':r'$\beta$','S':r'$S(0.5)$','h':r'$h(0.5)$'}
  for _,v in z.iterrows():a.append(tex_row([v.Scenario,nm[v.Parameter],fmt(v.Truth),fmt(v.Posterior_mean),fmt(v.Exact),fmt(v.Rank_split_Rhat),fmt(v.ESS_chain_sum,0),fmt(v.MCSE,5)]))
  (out/'Multichain_table.tex').write_text('\n'.join(a+TEX_END))
def acov(x):
 x=x-x.mean();n=len(x);f=np.fft.rfft(x,n=2*n);return np.fft.irfft(f*f.conj())[:n]/n
def ess(x):
 n=len(x);a=acov(x);r=a/a[0];pairs=r[1:2*(n//2-1)+1].reshape(-1,2).sum(axis=1);stop=np.flatnonzero(pairs<=0);pairs=pairs[:stop[0]] if len(stop) else pairs;return min(n,n/max(1,1+2*np.minimum.accumulate(pairs).sum()))
def split_rhat(ch):
 h=ch.shape[1]//2;x=np.concatenate([ch[:,:h],ch[:,-h:]],axis=0);W=x.var(axis=1,ddof=1).mean();return np.sqrt((h-1)/h+x.mean(axis=1).var(ddof=1)/W)
def rank_rhat(ch):
 def norm(z):return ndtri((rankdata(z.ravel())-.375)/(z.size+.25)).reshape(z.shape)
 return max(split_rhat(norm(ch)),split_rhat(norm(abs(ch-np.median(ch)))))
def geweke(x):
 def spec(y):
  a=acov(y);L=min(100,int(np.sqrt(len(y))));return max(.01*a[0],a[0]+2*np.sum((1-np.arange(1,L+1)/(L+1))*a[1:L+1]))
 a=x[:len(x)//10];b=x[len(x)//2:];return (a.mean()-b.mean())/np.sqrt(spec(a)/len(a)+spec(b)/len(b))
def diagnostics(d,out,keep,burn,rate):
 import matplotlib;matplotlib.use('Agg');import matplotlib.pyplot as plt
 records=[];details=[]
 for id in [x for x in ['S04','S40'] if any(z['Scenario']==x for z in d)]:
  sc=next(x for x in d if x['Scenario']==id);sid=int(id[1:]);s=simulate(sc,np.random.default_rng(SEED+60000000+sid));y,r,ts,rs,D,case=s;ref=exact(s,rate);init=np.array([1/ts,1/ts**2]);ch=[];acc=[]
  for j in range(4):
   a,b=mcmc(y,D+rate,init*np.exp(np.array([-1,1])*(j-1.5)),SEED+61000000+sid*10+j,keep,burn);ch.append(quantities(a));acc.append(b)
  ch=np.array(ch);acc=np.array(acc);pool=ch.reshape(-1,4);true=quantities(TRUE);details.append(dict(Scenario=id,n=sc['n'],m=sc['m'],Scheme=sc['Scheme'],Case=case,B=len(y),T1=sc['T1'],T2=sc['T2'],Mean_accept_alpha=acc[:,0].mean(),Mean_accept_beta=acc[:,1].mean()))
  fig,ax=plt.subplots(3,4,figsize=(13,8),layout='constrained');cols=['#2b638b','#ac5b32','#248477','#80558c'];lab=[r'$\alpha$',r'$\beta$',r'$S(0.5)$',r'$h(0.5)$'];it=np.arange(1,keep+1)
  for k in range(4):
   x=ch[:,:,k];es=sum(ess(a) for a in x);records.append(dict(Scenario=id,Parameter=PARAMS[k],Truth=true[k],Posterior_mean=pool[:,k].mean(),Exact=ref[k],Rank_split_Rhat=rank_rhat(x),ESS_chain_sum=es,MCSE=pool[:,k].std(ddof=1)/np.sqrt(es),Geweke_max_abs=max(abs(geweke(a)) for a in x)))
   for j in range(4):ax[0,k].plot(it[::3],x[j,::3],lw=.35,alpha=.6,color=cols[j],label=f'Chain {j+1}')
   ax[0,k].set(title='Trace: '+lab[k],xlabel='Retained iteration');xx=np.linspace(np.quantile(pool[:,k],.001),np.quantile(pool[:,k],.999),300);ax[1,k].hist(pool[:,k],bins=50,density=True,alpha=.25,color=cols[k]);ax[1,k].plot(xx,gaussian_kde(pool[::4,k])(xx),color=cols[k],lw=1.5);lo,hi=shortest(pool[:,k]);ax[1,k].axvspan(lo,hi,alpha=.10,color=cols[k]);ax[1,k].axvline(true[k],color='#444444',ls=':',lw=1,label='Truth');ax[1,k].axvline(ref[k],color='black',ls='--',lw=1,label='Exact mean');ax[1,k].set(title='Posterior: '+lab[k],xlabel=lab[k],ylabel='Density')
   for j in range(4):ax[2,k].plot(it,np.cumsum(x[j])/it,lw=.9,color=cols[j])
   ax[2,k].axhline(ref[k],ls='--',color='black',lw=1,label='Exact posterior mean');ax[2,k].set(title='Running mean: '+lab[k],xlabel='Retained iteration')
  ax[0,0].legend(fontsize=7);ax[1,0].legend(fontsize=7);ax[2,0].legend(fontsize=7);fig.suptitle(f'{id}: n={sc["n"]}, m={sc["m"]}, {sc["Scheme"]}, Case {case}, B={len(y)} | 4 chains, {keep:,} retained each',fontsize=13);fig.savefig(out/f'Diagnostics_{id}.png',dpi=200);fig.savefig(out/f'Diagnostics_{id}.pdf');plt.close(fig)
 pd.DataFrame(records).to_csv(out/'Multichain_diagnostics.csv',index=False);pd.DataFrame(details).to_csv(out/'Diagnostic_samples.csv',index=False)
def run(a):
 out=Path(a.out);out.mkdir(parents=True,exist_ok=True);d=design(a.calibration);pd.DataFrame(d).to_csv(out/'Scenario_design.csv',index=False);rate=np.zeros(2) if a.flat else RATE;start=time.time();d=[s for s in d if not a.scenarios or s['Scenario'] in a.scenarios.split(',')];pd.DataFrame(d).to_csv(out/'Scenario_design.csv',index=False);jobs=[(s,min(a.chunk,a.reps-offset),a.keep,a.burn,a.is_n,a.bootstrap,rate,offset,a.classical_interval) for s in d for offset in range(0,a.reps,a.chunk)];raw=[];cases=[];diags=[];errs=[];mcmc(np.array([.5,1.]),np.array([2.,2.]),np.array([.5,.5]),123,40,20)
 ck=out/'checkpoints';ck.mkdir(exist_ok=True);signature={k:v for k,v in vars(a).items() if k not in ('workers','out')};signature['version']='V4.1-profile';signature['design']=d
 sigfile=ck/'signature.json';sigtext=json.dumps(signature,sort_keys=True)
 if sigfile.exists() and sigfile.read_text()!=sigtext:raise RuntimeError('Incompatible checkpoints; use a new --out directory.')
 sigfile.write_text(sigtext);tasks=[(task,str(ck/f'{task[0]["Scenario"]}_{task[-2]:05d}.pkl')) for task in jobs]
 with ProcessPoolExecutor(max_workers=a.workers) as pool:
  for args,res in zip(jobs,pool.map(checkpoint_job,tasks)):
   x,y,z,e=res;raw+=x;cases+=y;diags+=z;errs+=e;print(args[0]['Scenario'],args[-2]+args[1],len(x),'rows',flush=True)
 raw=pd.DataFrame(raw,columns=['Scenario','Replicate','Method','Parameter','True','Estimate','Lower','Upper','Valid','Covered','Length','Exact','Elapsed']);raw.to_csv(out/'raw.csv',index=False);ca=pd.DataFrame(cases);ca.to_csv(out/'cases.csv',index=False);dg=pd.DataFrame(diags);dg.to_csv(out/'Algorithm_diagnostics_raw.csv',index=False);pd.DataFrame(errs,columns=['Scenario','Replicate','Method','Message']).to_csv(out/'errors.csv',index=False);met=summary(raw,a.reps);met.to_csv(out/'MC_summary.csv',index=False);ca.groupby(['Scenario','Case']).size().unstack(fill_value=0).to_csv(out/'Case_frequencies.csv');ca.groupby('Scenario')[['MLE_boundary','MPS_boundary']].agg(['sum','count']).to_csv(out/'Boundary_summary.csv');dg.groupby('Scenario').mean(numeric_only=True).to_csv(out/'Algorithm_diagnostics.csv');tables(met,d,out,a.bootstrap,a.reps,a.classical_interval);diagnostics(d,out,a.keep,a.burn,rate);supporting_tables(out,d,a.reps);(out/'Settings.txt').write_text(str(vars(a))+'\nTruth '+str(TRUE)+'\nRate '+str(rate)+'\nElapsed wall seconds '+str(time.time()-start));print('DONE',time.time()-start,flush=True)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--reps',type=int,default=1000);p.add_argument('--keep',type=int,default=12000);p.add_argument('--burn',type=int,default=2000);p.add_argument('--is-n',type=int,default=12000);p.add_argument('--calibration',type=int,default=600);p.add_argument('--workers',type=int,default=4);p.add_argument('--bootstrap',type=int,default=0);p.add_argument('--classical-interval',choices=['profile','delta'],default='profile');p.add_argument('--flat',action='store_true');p.add_argument('--scenarios',default='');p.add_argument('--chunk',type=int,default=100);p.add_argument('--out',default='LFR_V4_results');run(p.parse_args())
