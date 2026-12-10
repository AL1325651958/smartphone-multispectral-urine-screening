"""Training-only combination of all 56 new models and the two earlier references."""
import json,pickle
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
import explore_f1_frontier as b
import explore_metric_models as k
from optimize_f1 import threshold,metric
ROOT=b.ROOT;OUT=ROOT/'outputs/f1_frontier/combined'

def ranking(X,y,tr,prefix):
    refs=b.references(X,y,tr,prefix);scores=[json.loads((b.OUT/'cache'/f'{prefix}_{c["id"]}_selection.json').read_text(encoding='utf-8')) for c in b.configurations()]
    first=b.rank(refs,scores,y[tr]);ks=[json.loads((k.OUT/'cache'/f'{prefix}_{c["id"]}_selection.json').read_text(encoding='utf-8')) for c in k.configurations()]
    assert all(s['selection_indices']==tr.tolist() for s in scores+ks)
    best=max(ks,key=lambda s:(s['inner_F1'],s['inner_AUC']));newbest=max(scores+ks,key=lambda s:(s['inner_F1'],s['inner_AUC']));rows=list(first)+ks+[dict(best,id='BestMetric'),dict(newbest,id='Best56')]
    frozen=dict(first[0],id='FrontierSelection');rows.append(frozen)
    for label,base in [('Prev',refs[0]),('Ref50',refs[1]),('Frontier',frozen)]:
        for w in [.25,.5,.75]:
            prob=(1-w)*np.array(base['probability'])+w*np.array(best['probability']);t,f=threshold(y[tr],prob)
            rows.append(dict(id=f'Blend{label}Metric_{w}',members=[base['id'],best['id']],weights=[1-w,w],operation='mean',probability=prob.tolist(),threshold=t,inner_F1=f,inner_AUC=metric(y[tr],prob,prob>=t)['AUC']))
    aucbest=max(rows,key=lambda s:(s['inner_AUC'],s['inner_F1']))
    rng=np.random.default_rng(62026);groups=[np.flatnonzero(y[tr]==v) for v in [0,1]];counts=[]
    for _ in range(240):
        ix=np.concatenate([rng.choice(g,len(g),replace=True) for g in groups]);counts.append(np.bincount(ix,minlength=len(tr)))
    counts=np.array(counts,dtype=float).T;pred=np.stack([np.array(s['probability'])>=s['threshold'] for s in rows]);labels=y[tr].astype(bool)
    tp=(pred&labels).astype(float)@counts;fp=(pred&~labels).astype(float)@counts;fn=(~pred&labels).astype(float)@counts
    lower=np.quantile(2*tp/np.maximum(2*tp+fp+fn,1),.1,axis=1);i=max(range(len(rows)),key=lambda i:(lower[i],rows[i]['inner_F1'],rows[i]['inner_AUC']));stable=rows[i]
    rows += [dict(aucbest,id='AUCSelection',selection_choice=aucbest['id']),dict(stable,id='BootstrapLCBSelection',selection_choice=stable['id'],bootstrap_F1_q10=float(lower[i]))]
    # Auxiliary selection policies are reported individually; primary still optimizes inner F1.
    return sorted(rows,key=lambda s:(s['inner_F1'],s['inner_AUC']),reverse=True),refs

def eval_score(choice,lookup,basevalues):
    if choice['id'] in basevalues:return basevalues[choice['id']]
    return b.combine([basevalues[id] if id in basevalues else eval_score(lookup[id],lookup,basevalues) for id in choice['members']],choice['weights'],choice['operation'])

def deploy(choice,rows,refs,X,y,ma,path):
    lookup={s['id']:s for s in rows};tr=np.arange(len(y));baseconfigs={c['id']:c for c in b.configurations()};metricconfigs={c['id']:c for c in k.configurations()}
    def part(id):
        if id in baseconfigs:return dict(kind='new',saved=b.fit(baseconfigs[id],X,y,ma,tr,42,b.OUT/'cache'/f'final_{id}.pkl'))
        if id in metricconfigs:return dict(kind='metric',saved=k.fit(metricconfigs[id],X,y,tr,42,k.OUT/'cache'/f'final_{id}.pkl'))
        if id=='PreviousWorkflow':
            with (b.p.old.OUT/'error_improved_model.pkl').open('rb') as f:saved=pickle.load(f)
            return dict(kind='previous',saved=saved)
        if id=='Reference50':
            with (b.OUT/'reference50_model.pkl').open('rb') as f:s=pickle.load(f)
            assert len(s['parts'])==1 and s['parts'][0]['kind']=='reference50';return s['parts'][0]
        return dict(kind='nested',saved=node(lookup[id]))
    def node(row):return dict(id=row['id'],feature_names=b.FEATURES,threshold=row['threshold'],members=row['members'],weights=row['weights'],operation=row['operation'],parts=[part(id) for id in row['members']])
    saved=node(choice)
    with path.open('wb') as f:pickle.dump(saved,f,pickle.HIGHEST_PROTOCOL)
    return dict(id=choice['id'],threshold=choice['threshold'],members=choice['members'],weights=choice['weights'],operation=choice['operation'],model=path.name)

def main():
    OUT.mkdir(exist_ok=True,parents=True);df=pd.read_excel(ROOT/'data.xlsx');X=df[b.FEATURES].to_numpy(float);ma=df.MA.to_numpy(float);y=(ma>300).astype(int);old=json.loads((b.OUT/'results.json').read_text(encoding='utf-8'));repeats=[];folds=[]
    for rp in old['repeats']:
        rep=rp['repeat'];a=np.load(b.OUT/f'candidate_oof_repeat{rep}.npz');ka=np.load(k.OUT/f'candidate_oof_repeat{rep}.npz');basevalues={id:a[id][0] for id in ['PreviousWorkflow','Reference50']+[c['id'] for c in b.configurations()]};basevalues.update({c['id']:ka[c['id']][0] for c in k.configurations()});allp={};allpred={};pp=np.zeros(len(y));pr=np.zeros(len(y),int)
        for f in [f for f in old['folds'] if f['repeat']==rep]:
            tr=np.array(f['train_indices']);te=np.array(f['test_indices']);rows,refs=ranking(X,y,tr,f'rep{rep}_outer{f["fold"]}');top=rows[0];lookup={s['id']:s for s in rows}
            for s in rows:
                prob=eval_score(s,lookup,{id:v[te] for id,v in basevalues.items()});allp.setdefault(s['id'],np.zeros(len(y)))[te]=prob;allpred.setdefault(s['id'],np.zeros(len(y),int))[te]=prob>=s['threshold']
            pp[te]=allp[top['id']][te];pr[te]=allpred[top['id']][te];folds.append(dict(repeat=rep,fold=f['fold'],train_indices=tr.tolist(),test_indices=te.tolist(),selected=top['id'],threshold=top['threshold'],inner_F1=top['inner_F1'],members=top['members'],weights=top['weights'],operation=top['operation'],**metric(y[te],pp[te],pr[te])))
            print('COMBINED',rep,f['fold'],top['id'],round(folds[-1]['F1'],4),flush=True)
        repeats.append(dict(repeat=rep,selection_workflow=metric(y,pp,pr),selected_probability=pp.tolist(),selected_prediction=pr.tolist(),candidate_comparison=[dict(id=id,**metric(y,allp[id],allpred[id])) for id in allp]));np.savez_compressed(OUT/f'candidate_oof_repeat{rep}.npz',**{id:np.stack([allp[id],allpred[id]]) for id in allp})
    rows,refs=ranking(X,y,np.arange(len(y)),'final');deployment=deploy(rows[0],rows,refs,X,y,ma,OUT/'f1_combined_model.pkl')
    alternatives={}
    for id,name in [('AUCSelection','auc_selection_model.pkl'),('BootstrapLCBSelection','stable_selection_model.pkl')]:
        choice=next(s for s in rows if s['id']==id);alternatives[id]=deploy(choice,rows,refs,X,y,ma,OUT/name)
    exploratory={}
    for id,name in [('BlendRef50Diverse','candidate_diverse_model.pkl'),('LocalSVM_log_gamma2.0','candidate_local_svm_model.pkl')]:
        choice=next(s for s in rows if s['id']==id);exploratory[id]=deploy(choice,rows,refs,X,y,ma,OUT/name)
    r=dict(manifest=dict(old['manifest'],metric_configs=k.configurations(),total_new_configs=56),repeats=repeats,folds=folds,selection_mean={key:float(np.mean([rp['selection_workflow'][key] for rp in repeats])) for key in ['F1','AUC','precision','recall','accuracy','FP','FN']},deployment=deployment,alternative_deployments=alternatives,exploratory_candidates=exploratory,exploratory_candidate_note='Chosen for follow-up after reviewing current outer results; candidate metrics are exploratory, not unbiased deployment estimates',final_ranking=[{key:v for key,v in s.items() if key not in ['probability','selection_indices']} for s in rows])
    (OUT/'results.json').write_text(json.dumps(r,indent=2),encoding='utf-8');print('COMBINED COMPLETE',json.dumps(r['selection_mean']),json.dumps(deployment),flush=True)

if __name__=='__main__':
    with threadpool_limits(limits=1):main()
