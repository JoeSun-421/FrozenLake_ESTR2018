"""CPU runner for the fixed-budget FrozenLake experiments.

From the repository root in a fresh checkout, run:
    PYTHONPATH=src JAX_PLATFORMS=cpu python sweep.py 12
For the full set, use the arguments 4 6 8 10 12 14 16 instead.
Test environment: Python 3.10, numpy 1.26.4, scipy 1.15.3,
jax[cpu] 0.5.3 and gymnasium 1.4.0. Use a fresh output directory.

This reproduces the 500,000-step comparison. The baseline_16 config
supplies the common training schedule. The argument sets the actual
grid size and time limit. The original 1,000,000-step benchmark is
separate and uses config/baseline_12.json with the project CLI:
    uv run --locked frozenlake run --config config/baseline_12.json --output results/runs/benchmark_12

runs/12/results.csv contains 18 policies for each setting A through D.
A starts at zero. B starts at one. C also disables random exploration.
D also raises the learning rate from 0.1 to 0.2. Success is a fraction.
"""
import sys,json,csv
from pathlib import Path
import numpy as np
from frozenlake import learner as L,configuration as C,environment as E,evaluation as V
def run(n):
    root=Path('runs')/str(n)
    cfg=C.load('config/baseline_16.json')
    cfg['environment'].update(size=n,horizon=4*n*n)
    E.prepare(cfg,root)
    runs=json.loads((root/'runs.json').read_text())
    inputs=dict(np.load(root/'inputs.npz'))
    models=[tuple(inputs[k][i] for k in ('probability','next_state','reward','terminal')) for i in range(18)]
    device=L.jax.devices('cpu')[0]
    rows=[]
    for key,q0,eps,lr in [('A',0.,1.,.1),('B',1.,1.,.1),('C',1.,0.,.1),('D',1.,0.,.2)]:
        conf=C.merge(cfg,dict(name=f'{key}_{n}',variant='optimistic' if q0 else 'baseline',initialization=dict(method='optimistic' if q0 else 'zero',value=q0),training=dict(epsilon=dict(initial=eps,final=.05 if eps else 0.),alpha=dict(initial=lr,final=lr))))
        C.validate(conf)
        (root/(key+'.json')).write_text(json.dumps(conf,indent=2))
        c=L.initial_state(conf,runs,inputs['terminal_states'],device)
        fn=L.jax.jit(L.make_kernel(conf,len(runs)))
        first=np.zeros(18,int)
        checkpoints=[]
        for j in range(50):
            c,ev=fn(c,*(inputs[k] for k in ('probability','next_state','reward','terminal')))
            hit=np.asarray(ev[4])==1
            mask=(first==0)&hit.any(0)
            first[mask]=j*10000+hit.argmax(0)[mask]+1
            if j in (9,19,29,39,49):checkpoints.append(np.asarray(c['q']))
        q,v=np.asarray(c['q']),np.asarray(c['visits'])
        assert np.all(v.sum((1,2))==500000) and not q[inputs['terminal_states']].any()
        np.savez_compressed(root/(key+'.npz'),q=q,visits=v,first=first,goals=np.asarray(c['goals']),checkpoints=checkpoints)
        for i,r in enumerate(runs):
            m=V.exact_policy(q[i],models[i],4*n*n,.99)
            assert abs(sum(m[x] for x in ['success_probability','failure_probability','truncation_probability'])-1)<1e-9
            rows.append(dict(size=n,method=key,group=r['group'],map_seed=r['map_seed'],training_seed=r['training_seed'],goals=int(c['goals'][i]),first=first[i] or '',coverage=(v[i,~inputs['terminal_states'][i]]>0).mean(),**m))
        with (root/'results.csv').open('w',newline='') as f:
            w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
        print(n,key,[round(100*np.mean([r['success_probability'] for r in rows[-18:] if r['group']==g]),5) for g in ('main','validation')],flush=True)
if __name__ == "__main__":
    for size in sys.argv[1:] or ["12"]:
        run(int(size))
