"""B-2 환경 검증: IK 규칙 정책으로 평가 위치에서 집어 놓기. 예: python scripts/check_scripted.py configs/dr/c0.yaml 20"""
import sys, numpy as np, yaml
sys.path.insert(0, __import__('os').path.dirname(__import__('os').path.dirname(__import__('os').path.abspath(__file__))))
from envs.so101_pick_place import SO101PickPlaceEnv
from envs.scripted import ScriptedPickPlace
from collections import Counter
cfg=sys.argv[1]; n=int(sys.argv[2])
pos=[(p['x'],p['y']) for p in yaml.safe_load(open('configs/eval_positions.yaml'))['positions']]
env=SO101PickPlaceEnv(cfg); pol=ScriptedPickPlace(env)
res=Counter(); errs=[]
for k in range(n):
    obs,_=env.reset(seed=k, options={'object_xy':pos[k%20]}); pol.reset()
    while True:
        obs,r,te,tr,info=env.step(pol(obs))
        if te or tr: break
    res[info['failure_type'] or 'success']+=1; errs.append(info['final_err_mm'])
    if len(sys.argv)>3: print(k,pos[k%20],info['failure_type'],round(info['final_err_mm'],1),round(info['episode_time_s'],1),'phase',pol.phase)
print(cfg, dict(res), 'median err mm', round(float(np.median(errs)),1))
