"""Exploratory local-SVM refinement, with fully nested cross-fitted stacking."""
import json,pickle,time,hashlib
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.special import logit
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from threadpoolctl import threadpool_limits
import optimize_local_f1 as b
from optimize_f1 import threshold,metric
ROOT=b.ROOT;OUT=b.OUT/'refined'
STACK_IDS=['local_log_k10_gamma1.0_C2.0_weight1.0','local_log_k10_gamma2.0_C0.5_weight1.0','local_log_k40_gamma2.0_C2.0_weight1.0']

def transform(P,mode):return logit(np.clip(P,1e-5,1-1e-5)) if mode=='logit' else P

def meta_fit(P,y,C,balanced,mode):
    Z=transform(P,mode);scaler=StandardScaler().fit(Z)
    model=LogisticRegression(C=C,class_weight='balanced' if balanced else None,max_iter=2000).fit(scaler.transform(Z),y)
    return scaler,model

def meta_predict(scaler,model,P,mode):return model.predict_proba(scaler.transform(transform(P,mode)))[:,1]

def stack_matrices(X,y,tr,prefix):
    configs={c['id']:c for c in b.configs()};blocks=[]
    for j,(it,iv) in enumerate(StratifiedKFold(5,shuffle=True,random_state=123).split(X[tr],y[tr]),1):
        subtr=tr[it];Pv=[];Pt=[];splits=[]
        for sub,(jt,jv) in enumerate(StratifiedKFold(3,shuffle=True,random_state=919).split(X[subtr],y[subtr]),1):
            splits.append(dict(train_indices=subtr[jt].tolist(),valid_indices=subtr[jv].tolist()))
        for id in STACK_IDS:
            c=configs[id];prob=np.zeros(len(subtr))
            for sub,s in enumerate(splits,1):
                jt=np.array(s['train_indices']);jv=np.array(s['valid_indices']);model=b.fit(c,X,y,jt,100+sub,OUT/'cache'/f'{prefix}_{id}_meta{j}_sub{sub}.pkl')
                positions={v:i for i,v in enumerate(subtr)};idx=[positions[v] for v in jv];prob[idx]=b.predict(model,X[jv])
            Pt.append(prob)
            model=b.fit(c,X,y,subtr,42+j,b.OUT/'cache'/f'{prefix}_{id}_inner{j}.pkl');Pv.append(b.predict(model,X[tr[iv]]))
        blocks.append(dict(train_positions=it,valid_positions=iv,trainP=np.stack(Pt,1),validP=np.stack(Pv,1),sub_splits=splits))
    return blocks

def ranking(X,y,tr,prefix):
    refs=b.refs(X,y,tr,prefix);scores=[b.inner(c,X,y,tr,prefix) for c in b.configs()]
    # The preliminary stacks used precomputed OOF features and are deliberately excluded.
    rows=[s for s in b.ranking(refs,scores,y[tr]) if s['operation']!='stack' and s['id'] not in ['SelectionF1','SelectionAUC']]
    lookup={s['id']:s for s in rows}
    def add(id,members,weights):
        P=np.stack([lookup[v]['probability'] for v in members],1);prob=P@np.array(weights);t,f=threshold(y[tr],prob)
        row=dict(id=id,members=members,weights=weights,operation='mean',probability=prob.tolist(),threshold=t,inner_F1=f,inner_AUC=metric(y[tr],prob,prob>=t)['AUC']);rows.append(row);lookup[id]=row;return row
    add('FixedLocalMean3',STACK_IDS,[1/3]*3)
    grid6=[c['id'] for c in b.configs() if c['mode']=='log' and c['kernel']=='local' and c['params']['k'] in [10,20,40] and c['params']['gamma'] in [1.,2.] and c['params']['C']==2. and c['params']['weight']==1.]
    add('FixedLocalMean6',grid6,[1/len(grid6)]*len(grid6))
    grid36=[c['id'] for c in b.configs()[:36]];add('FixedLocalMean36',grid36,[1/36]*36)
    for base in refs:
        for w in [.25,.5,.75]:add('Fixed3Blend'+base['id']+'_'+str(w),[base['id'],'FixedLocalMean3'],[1-w,w])
    targets=[s for s in rows if s['id'] in grid36+['FixedLocalMean3','FixedLocalMean6','FixedLocalMean36']]
    for s in targets:
        t=b.b.stable_threshold(y[tr],np.array(s['probability']),seed=62026)
        rows.append(dict(s,id=s['id']+'_Stable',threshold=t,inner_F1=metric(y[tr],np.array(s['probability']),np.array(s['probability'])>=t)['F1']))
    blocks=stack_matrices(X,y,tr,prefix)
    for mode in ['raw','logit']:
        for C in [.05,.5,5.]:
            for balanced in [False,True]:
                prob=np.zeros(len(tr))
                for block in blocks:
                    it=block['train_positions'];iv=block['valid_positions'];scaler,model=meta_fit(block['trainP'],y[tr[it]],C,balanced,mode);prob[iv]=meta_predict(scaler,model,block['validP'],mode)
                t,f=threshold(y[tr],prob)
                rows.append(dict(id=f'NestedStack_{mode}_C{C}_balanced{balanced}',members=STACK_IDS,weights=[],operation='stack',probability=prob.tolist(),threshold=t,inner_F1=f,inner_AUC=metric(y[tr],prob,prob>=t)['AUC'],meta_C=C,meta_balanced=balanced,meta_transform=mode))
    stackchosen=max([s for s in rows if s['id'].startswith('NestedStack')],key=lambda s:(s['inner_F1'],s['inner_AUC']))
    rows.append(dict(stackchosen,id='NestedStackSelection',choice=stackchosen['id']))
    chosen=max(rows,key=lambda s:(s['inner_F1'],s['inner_AUC']));auc=max(rows,key=lambda s:(s['inner_AUC'],s['inner_F1']))
    rows += [dict(chosen,id='SelectionF1',choice=chosen['id']),dict(auc,id='SelectionAUC',choice=auc['id'])]
    baseconfigs=[s for s in rows if s['id'] in grid36]
    chosen=max(baseconfigs,key=lambda s:(s['inner_AUC'],s['inner_F1']));rows.append(dict(chosen,id='LogGridAUCSelection',choice=chosen['id']))
    return rows,blocks

def outer_probability(row,lookup,values,ytr):
    if row['id'] in values:return values[row['id']]
    P=np.stack([values[id] if id in values else outer_probability(lookup[id],lookup,values,ytr) for id in row['members']],1)
    if row['operation']=='stack':
        trainP=np.stack([lookup[id]['probability'] for id in row['members']],1);scaler,model=meta_fit(trainP,ytr,row['meta_C'],row['meta_balanced'],row['meta_transform']);return meta_predict(scaler,model,P,row['meta_transform'])
    return P@np.array(row['weights'])

def deploy(row,rows,X,y,path):
    lookup={s['id']:s for s in rows};refs=b.reference_parts();configs={c['id']:c for c in b.configs()};tr=np.arange(len(y))
    def part(id):
        if id in refs:return refs[id]
        if id in configs:return dict(kind='local',saved=b.fit(configs[id],X,y,tr,42,b.OUT/'cache'/f'final_{id}.pkl'))
        return dict(kind='nested',saved=node(lookup[id]))
    def node(row):
        s=dict(id=row['id'],feature_names=b.b.FEATURES,threshold=row['threshold'],members=row['members'],weights=row['weights'],operation=row['operation'],parts=[part(id) for id in row['members']])
        if row['operation']=='stack':
            P=np.stack([lookup[id]['probability'] for id in row['members']],1);scaler,model=meta_fit(P,y,row['meta_C'],row['meta_balanced'],row['meta_transform']);s.update(meta_scaler=scaler,meta_model=model,meta_transform=row['meta_transform'])
        return s
    s=node(row)
    with path.open('wb') as f:pickle.dump(s,f,pickle.HIGHEST_PROTOCOL)
    return dict(id=row['id'],choice=row.get('choice',row['id']),threshold=row['threshold'],members=row['members'],weights=row['weights'],operation=row['operation'],model=path.name)

def main():
    OUT.mkdir(parents=True,exist_ok=True);(OUT/'cache').mkdir(exist_ok=True);df=pd.read_excel(ROOT/'data.xlsx');X=df[b.b.FEATURES].to_numpy(float);y=(df.MA>300).to_numpy(int);repeats=[];folds=[];start=time.time()
    for rep,seed in enumerate([17,29],1):
        art=np.load(b.OUT/f'candidate_oof_repeat{rep}.npz');allp={};allpred={}
        for j,(tr,te) in enumerate(StratifiedKFold(5,shuffle=True,random_state=seed).split(X,y),1):
            prefix=f'rep{rep}_outer{j}';rows,blocks=ranking(X,y,tr,prefix);lookup={s['id']:s for s in rows};top=lookup['SelectionF1'];values={id:art[id][0,te] for id in [c['id'] for c in b.configs()]+['PreviousWorkflow','LocalReference','DiverseReference','AUCReference']}
            for s in rows:
                p=outer_probability(s,lookup,values,y[tr]);allp.setdefault(s['id'],np.zeros(len(y)))[te]=p;allpred.setdefault(s['id'],np.zeros(len(y),int))[te]=p>=s['threshold']
            fold=dict(repeat=rep,fold=j,train_indices=tr.tolist(),test_indices=te.tolist(),selected=top['choice'],threshold=top['threshold'],**metric(y[te],allp[top['id']][te],allpred[top['id']][te]));folds.append(fold)
            print(prefix,top['choice'],round(fold['F1'],4),'seconds',round(time.time()-start,1),flush=True)
        repeats.append(dict(repeat=rep,selection_workflow=metric(y,allp['SelectionF1'],allpred['SelectionF1']),selected_probability=allp['SelectionF1'].tolist(),selected_prediction=allpred['SelectionF1'].tolist(),candidate_comparison=[dict(id=id,**metric(y,allp[id],allpred[id])) for id in allp]));np.savez_compressed(OUT/f'candidate_oof_repeat{rep}.npz',**{id:np.stack([allp[id],allpred[id]]) for id in allp});print('REPEAT',rep,repeats[-1]['selection_workflow'],flush=True)
    rows,blocks=ranking(X,y,np.arange(len(y)),'final');lookup={s['id']:s for s in rows};deployments={}
    choices=[('SelectionF1','selection_f1_model.pkl'),('SelectionAUC','selection_auc_model.pkl'),('LogGridAUCSelection','log_grid_auc_model.pkl'),(STACK_IDS[2],'candidate_local_k40_model.pkl'),(STACK_IDS[1],'candidate_local_C05_model.pkl'),('FixedLocalMean3','candidate_mean3_model.pkl'),('Fixed3BlendDiverseReference_0.75','candidate_blend0707_model.pkl'),('NestedStack_raw_C0.5_balancedTrue','candidate_stack0706_model.pkl'),('NestedStackSelection','nested_stack_selection_model.pkl')]
    for id,name in choices:deployments[id]=deploy(lookup[id],rows,X,y,OUT/name)
    manifest=dict(source_sha256=hashlib.sha256((ROOT/'data.xlsx').read_bytes()).hexdigest(),outer_seeds=[17,29],inner_seed=123,subinner_seed=919,subinner_folds=3,stack_members=STACK_IDS,features=b.b.FEATURES,protocol='Exploratory reuse; nested meta validation fits base OOF on inner training only, excluding inner validation labels; preliminary OOF-only stacks excluded; new fixed bases selected after preliminary outer review')
    result=dict(manifest=manifest,repeats=repeats,folds=folds,selection_mean={k:float(np.mean([r['selection_workflow'][k] for r in repeats])) for k in ['F1','AUC','precision','recall','accuracy','FP','FN']},deployments=deployments,final_ranking=[{k:v for k,v in s.items() if k not in ['probability','selection_indices','meta_splits']} for s in sorted(rows,key=lambda s:(s['inner_F1'],s['inner_AUC']),reverse=True)])
    (OUT/'results.json').write_text(json.dumps(result,indent=2),encoding='utf-8');print('COMPLETE',result['selection_mean'],deployments,flush=True)

if __name__=='__main__':
    with threadpool_limits(limits=1):main()
