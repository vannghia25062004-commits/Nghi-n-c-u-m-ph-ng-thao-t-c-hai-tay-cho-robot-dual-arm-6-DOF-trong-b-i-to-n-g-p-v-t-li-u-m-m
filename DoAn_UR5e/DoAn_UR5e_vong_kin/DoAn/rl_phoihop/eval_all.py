import numpy as np, json, ppo_phoihop as P, env_phoihop as E
tr,te=P.load_refs(); env=E.DualEnv(te,seed=1)
out={}
rule=lambda o,e: np.zeros(6)
fast=lambda o,e: np.array([1.0,1.0,0,0,0,0])   # rate 1.6
out['rule']=P.evaluate(env,rule,te)
out['rule_fast']=P.evaluate(env,fast,te)
for s in (0,1):
    ag=P.Agent(E.OBS_DIM,E.ACT_DIM); ag.load(f'models/ppo_s{s}.npz')
    out[f'rl_s{s}']=P.evaluate(env,lambda o,e,ag=ag: ag.act(o,deterministic=True)[0],te)
json.dump(out,open('eval_all.json','w'),indent=1)
for k,v in out.items():
    for sc,m in v.items(): print(k,sc,{a:round(b,3) for a,b in m.items()})
