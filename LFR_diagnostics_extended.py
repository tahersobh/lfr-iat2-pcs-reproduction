"""Reproduce diagnostic samples and add rank/folded Rhat, bulk/tail ESS and MCSE.
Uses the same seeds and chains as LFR_IATII_V4.py. No new Monte Carlo results are fabricated.
"""
import argparse
from pathlib import Path
import numpy as np,pandas as pd
import arviz as az
from LFR_IATII_V4 import design,simulate,exact,mcmc,quantities,TRUE,RATE,SEED,PARAMS,rank_rhat,ess,geweke,diagnostics

def main():
 p=argparse.ArgumentParser();p.add_argument('--out',required=True);p.add_argument('--design-csv');a=p.parse_args();out=Path(a.out);out.mkdir(parents=True,exist_ok=True)
 ds=pd.read_csv(a.design_csv).to_dict('records') if a.design_csv else design();rows=[]
 for sc in ds:
  if sc['Scenario'] not in ('S04','S40'):continue
  sid=int(sc['Scenario'][1:]);s=simulate(sc,np.random.default_rng(SEED+60000000+sid));y,r,ts,rs,D,case=s;ref=exact(s,RATE);init=np.array([1/ts,1/ts**2]);chains=[];acc=[]
  for j in range(4):
   a,b=mcmc(y,D+RATE,init*np.exp(np.array([-1,1])*(j-1.5)),SEED+61000000+sid*10+j,12000,2000);chains.append(quantities(a));acc.append(b)
  x=np.asarray(chains);acc=np.asarray(acc)
  for k,q in enumerate(PARAMS):
   v=x[:,:,k];rh=float(az.rhat(v,method='rank'));bu=float(az.ess(v,method='bulk'));ta=float(az.ess(v,method='tail',prob=(.05,.95)));mc=float(az.mcse(v,method='mean'));rows.append(dict(Scenario=sc['Scenario'],Case=case,Parameter=q,Truth=quantities(TRUE)[k],Mean=v.mean(),Exact=ref[k],Rhat=rh,Bulk_ESS=bu,Tail_ESS=ta,MCSE=mc,Geweke_max_abs=max(abs(geweke(z)) for z in v),Accept_alpha=acc[:,0].mean(),Accept_beta=acc[:,1].mean(),Criteria_pass=rh<1.01 and min(bu,ta)>=400))
  np.savez_compressed(out/f'Chains_{sc["Scenario"]}.npz',draws=x,truth=quantities(TRUE),exact=ref,acceptance=acc)
 df=pd.DataFrame(rows);df.to_csv(out/'Extended_diagnostics.csv',index=False);print(df.to_string(index=False))
 nm={'alpha':r'$\alpha$','beta':r'$\beta$','S':r'$S(0.5)$','h':r'$h(0.5)$'}
 lines=[r'\begin{table}[H]',r'\simtabstyle',r'\caption{Four-chain convergence diagnostics for two representative simulated datasets. Each chain contains 12,000 retained draws after 2,000 burn-in iterations.}',r'\label{tab:lfr_extended_diagnostics}',r'\begin{adjustbox}{max width=\linewidth}',r'\begin{tabular}{@{}ccrrrrrr@{}}',r'\toprule',r'Code & Quantity & Mean & Exact mean & $\widehat R$ & Bulk ESS & Tail ESS & MCSE \\',r'\midrule']
 for z in df.itertuples():lines.append(f'{z.Scenario} & {nm[z.Parameter]} & {z.Mean:.4f} & {z.Exact:.4f} & {z.Rhat:.4f} & {z.Bulk_ESS:.0f} & {z.Tail_ESS:.0f} & {z.MCSE:.5f} '+r'\\')
 lines += [r'\bottomrule',r'\end{tabular}',r'\end{adjustbox}',r'\end{table}'];(out/'Extended_diagnostics.tex').write_text('\n'.join(lines)+'\n')
if __name__=='__main__':main()
