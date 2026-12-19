"""Pure NumPy P4 metrics prepared before intervention effects are available.
X has axes color, scene, panel, SAE, rule. IDs omit the scene axis.
No files, model, cloud client, or real experimental data are read here.
"""
import itertools
import numpy as np
METHODS=list('ABCDE')


def require(ok,message):
    if not ok:raise ValueError(message)


def validate(X,ids):
    X=np.asarray(X,dtype=np.float64)
    ids=np.asarray(ids)
    require(X.ndim==5 and X.shape[0]==6 and X.shape[2]==4 and X.shape[4]==5,'Expected six colors, four panels and five rules')
    require(ids.shape==(6,4,X.shape[3],5),'ID axes do not match effects')
    require(ids.dtype.kind in 'iu' and np.all(ids>=0),'Missing or invalid feature IDs')
    require(np.isfinite(X).all() and X.shape[1]>0,'Nonfinite or empty effects')
    # Shared physical candidates must give exactly the same stored effect vector.
    for color in range(6):
        for seed in range(X.shape[3]):
            seen={}
            for panel in range(4):
                for rule in range(5):
                    feature=int(ids[color,panel,seed,rule])
                    vector=X[color,:,panel,seed,rule]
                    if feature in seen:require(np.array_equal(seen[feature],vector),'Same feature ID has inconsistent effects')
                    else:seen[feature]=vector
    return X,ids


def cohort_indices(X,cohort):
    cohort=list(cohort)
    require(len(cohort)>=1 and len(set(cohort))==len(cohort),'Empty or repeated SAE cohort')
    require(all(isinstance(i,int) and 0<=i<X.shape[3] for i in cohort),'Invalid SAE cohort')
    return cohort


def panel_pair_gaps(X):
    return np.stack([np.abs(X[:,:,a,:,:]-X[:,:,b,:,:]) for a,b in itertools.combinations(range(4),2)],axis=2)


def panel_gap_per_scene(X,ids,cohort):
    X,ids=validate(X,ids)
    cohort=cohort_indices(X,cohort)
    gaps=panel_pair_gaps(X)
    return np.take(gaps,cohort,axis=3).mean(axis=(2,3))


def sae_gap_per_scene(X,ids,cohort):
    X,ids=validate(X,ids)
    cohort=cohort_indices(X,cohort)
    require(len(cohort)>=2,'SAE gap needs at least two SAEs')
    gaps=np.stack([np.abs(X[:,:,:,a,:]-X[:,:,:,b,:]) for a,b in itertools.combinations(cohort,2)],axis=3)
    return gaps.mean(axis=(2,3))


def id_gap_decomposition(X,ids,cohort):
    X,ids=validate(X,ids)
    cohort=cohort_indices(X,cohort)
    gaps=np.take(panel_pair_gaps(X),cohort,axis=3).mean(axis=1)
    changes=np.stack([ids[:,a,:,:]!=ids[:,b,:,:] for a,b in itertools.combinations(range(4),2)],axis=1)
    changes=np.take(changes,cohort,axis=2)
    require(np.all(gaps[~changes]==0),'Same-ID comparison is nonzero')
    changed=changes.sum(axis=(0,1,2))
    total=int(np.prod(changes.shape[:3]))
    fraction=changed/total
    conditional=[]
    W=gaps.mean(axis=(0,1,2))
    for rule in range(5):
        if changed[rule]==0:
            conditional.append(None)
            require(W[rule]==0,'No ID changes but nonzero gap')
        else:
            value=float((gaps[:,:,:,rule]*changes[:,:,:,rule]).sum()/changed[rule])
            conditional.append(value)
            require(abs(W[rule]-fraction[rule]*value)<1e-12,'Gap decomposition fails')
    return {'W':W.tolist(),'different_ID_fraction':fraction.tolist(),
            'conditional_gap_when_ID_changes':conditional,'changed_comparisons':changed.tolist(),
            'comparisons_per_rule':total,'averaging':'scene means within color, then equal color/SAE/panel-pair weights'}


def scene_indices(n):
    require(isinstance(n,int) and n>0,'Invalid per-color scene count')
    return np.random.Generator(np.random.PCG64(2026121804)).integers(n,size=(10000,6,n),dtype=np.int64)


def paired_scene_summary(values,indices):
    values=np.asarray(values,dtype=np.float64)
    require(values.ndim==3 and values.shape[0]==6 and values.shape[2]==5,'Expected color by scene by rule')
    require(indices.shape==(10000,6,values.shape[1]) and indices.dtype==np.int64,'Bootstrap index shape/type')
    require(np.isfinite(values).all() and np.all(indices>=0) and np.all(indices<values.shape[1]),'Invalid values or indices')
    sampled=values[np.arange(6)[None,:,None],indices].mean(axis=(1,2))
    point=values.mean(axis=(0,1))
    interval=np.percentile(sampled,[1.25,98.75],axis=0,method='linear')
    delta=sampled[:,2]-sampled[:,0]
    return {'rule_points':point.tolist(),'rule_ci97_5':interval.tolist(),
            'C_minus_A':{'point':float(point[2]-point[0]),'ci97_5':np.percentile(delta,[1.25,98.75],method='linear').tolist()}}


def masked_color_balanced_point(values,mask):
    """Descriptive point after deleting the one amended group, retaining six color weights."""
    values=np.asarray(values,dtype=np.float64)
    mask=np.asarray(mask,dtype=bool)
    require(values.ndim==3 and values.shape[0]==6 and values.shape[2]==5,'Expected color by scene by rule')
    require(mask.shape==values.shape[:2] and np.all(mask.sum(axis=1)>0),'Empty color or wrong mask')
    require(np.isfinite(values).all(),'Nonfinite effect')
    points=np.stack([values[c,mask[c]].mean(axis=0) for c in range(6)]).mean(axis=0)
    return {'rule_points':points.tolist(),'C_minus_A':float(points[2]-points[0]),'color_denominators':mask.sum(axis=1).tolist()}
