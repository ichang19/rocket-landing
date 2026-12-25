import itertools, numpy as np
from env import RocketLandingEnv
from pid import PIDController
from evaluate import pid_policy_factory
def score(c, n=150):
    e = RocketLandingEnv(seed=0); f = pid_policy_factory(c); ok=0
    for i in range(n):
        o,_=e.reset(seed=500000+i); c.reset(); d=False   # tuning seeds, disjoint from eval seeds
        while not d:
            o,r,t,tr,info=e.step(f(o,e)); d=t or tr
        ok+=info["success"]
    return 100*ok/n
best=None
for taper_h,kom,vtouch,kvx in itertools.product([10,20,30],[1.6,2.2,3.0],[0.7,1.0],[0.15,0.25]):
    sc = score(PIDController(taper_h=taper_h,kom=kom,vtouch=vtouch,kvx=kvx))
    if best is None or sc>best[0]: best=(sc,dict(taper_h=taper_h,kom=kom,vtouch=vtouch,kvx=kvx)); print(best, flush=True)
