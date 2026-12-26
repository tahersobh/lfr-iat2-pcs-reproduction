"""Optional exact posterior-mean prior sensitivity study on the same 46x1000 data seeds.
No additional MCMC/IS runs, intervals, or posterior-approximation claims are made.
"""
import argparse,math
from pathlib import Path
import numpy as np,pandas as pd
from numba import njit
import LFR_IATII_V4 as v
@njit(cache=True)
def exact_fast(y,D,rate):
 B=len(y);lc=np.full(B+1,-np.inf);lc[0]=0.
 for i in range(B):
  z=np.log(y[i])
  for j in range(i+1,0,-1):lc[j]=np.logaddexp(lc[j],lc[j-1]+z)
 r0=D[0]+rate;r1=D[1]+rate;lw=np.empty(B+1)
 for k in range(B+1):
  a=1+B-k;b=1+k;lw[k]=lc[k]+math.lgamma(a)-a*np.log(r0)+math.lgamma(b)-b*np.log(r1)
 top=lw.max();w=np.exp(lw-top);w/=w.sum();ma=mb=ms=0.
 for k in range(B+1):
  a=1+B-k;b=1+k;ma+=w[k]*a/r0;mb+=w[k]*b/r1;ms+=w[k]*np.exp(-a*np.log1p(.5/r0)-b*np.log1p(.125/r1))
 return np.array([ma,mb,ms,ma+.5*mb])
def main():
 p=argparse.ArgumentParser();p.add_argument('--design-csv',required=True);p.add_argument('--out',required=True);p.add_argument('--reps',type=int,default=1000);args=p.parse_args();out=Path(args.out);out.mkdir(parents=True,exist_ok=True);d=pd.read_csv(args.design_csv).to_dict('records');truth=v.quantities(v.TRUE);rows=[];raw=[]
 for sc in d:
  sid=int(sc['Scenario'][1:]);data=[]
  for i in range(1,args.reps+1):
   s=v.simulate(sc,np.random.default_rng(v.SEED+sid*100000+i));a=exact_fast(s[0],s[4],1.5);b=exact_fast(s[0],s[4],0.0)
   if i in (1,args.reps):assert np.max(abs(a-v.exact(s,v.RATE)))<1e-9 and np.max(abs(b-v.exact(s,np.zeros(2))))<1e-9
   data.append([a,b]);raw.append([sc['Scenario'],i,*a,*b])
  x=np.array(data)
  for j,prior in enumerate(['Gamma(1,1.5)','Flat']):
   e=x[:,j,:]-truth
   for k,q in enumerate(v.PARAMS):rows.append(dict(Scenario=sc['Scenario'],Parameter=q,Prior=prior,Replications=args.reps,Bias=e[:,k].mean(),RMSE=np.sqrt(np.mean(e[:,k]**2)),MRAB=np.mean(abs(e[:,k])/abs(truth[k]))))
  print(sc['Scenario'],args.reps,flush=True)
 met=pd.DataFrame(rows);met.to_csv(out/'Prior_sensitivity_summary.csv',index=False);pd.DataFrame(raw,columns=['Scenario','Replicate',*['Gamma_'+q for q in v.PARAMS],*['Flat_'+q for q in v.PARAMS]]).to_csv(out/'Prior_sensitivity_raw.csv',index=False);avg=met.groupby(['Parameter','Prior'])[['Bias','RMSE','MRAB']].mean().reset_index();avg.to_csv(out/'Prior_sensitivity_average.csv',index=False)
 nm={'alpha':r'$\alpha$','beta':r'$\beta$','S':r'$S(0.5)$','h':r'$h(0.5)$'};lines=v.tex_begin(f'Prior sensitivity of exact posterior means: arithmetic averages of configuration-specific measures over {len(d)} configurations.','tab:lfr_prior_sensitivity','@{}c*{2}{rrr}@{}');lines+=[v.tex_row(['Quantity',r'\multicolumn{3}{c}{Gamma baseline}',r'\multicolumn{3}{c}{Flat prior}']),v.tex_rules(2,3,2),v.tex_row(['','Bias','RMSE','MRAB','Bias','RMSE','MRAB']),r'\midrule']
 for q in v.PARAMS:
  z=avg[avg.Parameter==q].set_index('Prior');lines.append(v.tex_row([nm[q]]+[v.fmt(z.loc[p,k]) for p in ['Gamma(1,1.5)','Flat'] for k in ['Bias','RMSE','MRAB']]))
 (out/'Prior_sensitivity.tex').write_text('\n'.join(lines+v.TEX_END));print('DONE',len(d)*args.reps,'datasets')
if __name__=='__main__':main()
