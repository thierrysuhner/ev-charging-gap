#!/usr/bin/env python3
"""Read-only critical evaluation for EV Charging Network, written for B-v2.2 (2026-12-03), runs on the model in predict_v2.py.
Place in scripts/ and run: python scripts/critical_evaluation.py
Outputs only to evaluation/critical_evaluation/<timestamp>/ (or --output).
Uses deployed app snapshot and optional local pipeline files; no downloads or production writes.
Missing B-v2.3 road/job features can be rebuilt in memory from the app bundle.
Missing or mismatched spatial OOF predictions can be refitted for evaluation only.
Extended for B-v2.3: app thresholds, historical proxies, exact break-even, funding, competition and coverage planning.
"""
from __future__ import annotations
import argparse
import ast
import hashlib
import json
import sys
import traceback
from datetime import datetime, timezone
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import spearmanr, ks_2samp
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent if HERE.name == 'scripts' else HERE
CHARGERS = {'ac_22':'AC','dc_50':'DC','dc_150':'HPC','dc_350':'HPC'}
MIN_CHANCE = None  # loaded from current backend before running any checks
CHANCE_OPTIONS = ()
COVERAGE = .80
SEED = 42

class Unavailable(Exception): pass
def app_model() -> tuple[str, str]:
    """Version and out-of-fold column of the app's model (predict_v2), e.g. ('B-v2.3', 'gbm_app_w_hs')."""
    import model_v2 as mv, predict_v2 as pv
    return pv.MODEL_VERSION, (f'{pv.MODEL}_w_{mv.WEIGHTING}' if mv.WEIGHTING else pv.MODEL)

def app_thresholds(root):
    """Read literal production constants without starting the backend or loading local overrides."""
    tree=ast.parse((root/'app'/'backend'/'main.py').read_text(encoding='utf-8'))
    values={}
    for node in tree.body:
        if isinstance(node,ast.Assign):
            for target in node.targets:
                if isinstance(target,ast.Name) and target.id in {'DEFAULT_MIN_CHANCE','MIN_CHANCE_OPTIONS'}:
                    values[target.id]=ast.literal_eval(node.value)
    threshold=float(values['DEFAULT_MIN_CHANCE']); options=tuple(map(float,values['MIN_CHANCE_OPTIONS']))
    if not 0<threshold<=1 or threshold not in options or not all(0<t<=1 for t in options):
        raise ValueError('Invalid production chance thresholds')
    return threshold,options

def exact_break_even(bc,ch,price,opts):
    """Smallest feasible occupancy in [0,1] giving NPV >= 0; inf if impossible.
    Under current cost model NPV is monotone for positive contribution margin.
    Negative margin cannot make an initially negative NPV positive.
    """
    price=np.atleast_1d(np.asarray(price,float))
    def npv(x,pr): return np.asarray(bc.evaluate(x,ch,energy_price_chf_kwh=pr,**opts)['npv_chf'],float)
    zero=npv(np.zeros(len(price)),price); one=npv(np.ones(len(price)),price)
    if not np.isfinite(zero).all() or not np.isfinite(one).all(): raise ValueError('Nonfinite endpoint NPV')
    result=np.full(len(price),np.inf); result[zero>=0]=0.
    feasible=(zero<0)&(one>=0)
    lo=np.zeros(int(feasible.sum())); hi=np.ones_like(lo); pr=price[feasible]
    if len(lo):
        for _ in range(38):
            mid=(lo+hi)/2; ok=npv(mid,pr)>=0; hi=np.where(ok,mid,hi); lo=np.where(ok,lo,mid)
        result[feasible]=hi
    return result

def read(path):
    if not path.exists(): raise Unavailable(f'Missing {path}')
    return pd.read_parquet(path)

def require(df, cols):
    missing = set(cols) - set(df.columns)
    if missing: raise Unavailable(f'Missing columns: {sorted(missing)}')

def valid_errors(df):
    require(df, ['ladeart','pred_occupancy','y'])
    d = df.copy()
    mask = d.y.between(0,1) & d.pred_occupancy.between(0,1) & d.ladeart.isin(CHARGERS.values())
    return d.loc[mask].reset_index(drop=True)

def measures(y,p):
    y,p = np.asarray(y,float),np.asarray(p,float)
    ok = np.isfinite(y)&np.isfinite(p); y,p=y[ok],p[ok]
    if not len(y): return {'n':0}
    e=p-y; ss=np.sum((y-y.mean())**2)
    k=max(1,int(np.ceil(len(y)*.1))); top=np.argsort(-p,kind='stable')[:k]
    return {'n':len(y),'actual_mean_pct':100*y.mean(),'pred_mean_pct':100*p.mean(),
            'bias_pp':100*e.mean(),'MAE_pp':100*np.abs(e).mean(),'RMSE_pp':100*np.sqrt(np.mean(e**2)),
            'R2':1-np.sum(e**2)/ss if ss>0 else np.nan,
            'Spearman':spearmanr(y,p).statistic if len(np.unique(y))>1 and len(np.unique(p))>1 else np.nan,
            'top10_lift':y[top].mean()/y.mean() if y.mean()>0 and np.ptp(p)>0 else np.nan}

def classification(actual,recommended):
    a=np.asarray(actual,bool); r=np.asarray(recommended,bool)
    tp=int((a&r).sum()); fp=int((~a&r).sum()); fn=int((a&~r).sum()); tn=int((~a&~r).sum())
    return {'n':len(a),'TP':tp,'FP':fp,'FN':fn,'TN':tn,'precision':tp/(tp+fp) if tp+fp else np.nan,
            'recall':tp/(tp+fn) if tp+fn else np.nan,'base_rate':a.mean() if len(a) else np.nan,
            'recommended_share':r.mean() if len(a) else np.nan}

def shift_stats(a,b):
    a=pd.to_numeric(a,errors='coerce'); b=pd.to_numeric(b,errors='coerce')
    a=a[np.isfinite(a)]; b=b[np.isfinite(b)]
    if len(a)<2 or len(b)<2: return None
    s=np.sqrt((a.var()+b.var())/2)
    return {'n_train':len(a),'n_application':len(b),'median_train':a.median(),'median_application':b.median(),
            'SMD_application_minus_train':(b.mean()-a.mean())/s if s>0 else np.nan,
            'KS_distance':ks_2samp(a,b).statistic,'application_outside_train_p01_p99':((b<a.quantile(.01))|(b>a.quantile(.99))).mean()}

class Audit:
    def __init__(self,root,out,skip_refit=False):
        self.root=root; self.data=root/'data'; self.out=out; self.skip_refit=skip_refit
        out.mkdir(parents=True,exist_ok=False)
        self.entries=[]; self.artifacts=[]; self.errors=None; self.points=None; self.oof=None; self.holdout=None
        self.scenarios=None; self.base=None; self.meta={}; self.snapshot_ok=False
        self.log=[]
        self.reconstructed_points=[]; self.reconstructed_candidates=[]; self.oof_refitted=False
        self._feature_inputs={}
        self.financial_inputs=[]; self._plan_sites=None; self._coverage=None; self.competition_summary=None
    def note(self,stage,test,status,finding,limitation,implication):
        row=dict(stage=stage,test=test,status=status,finding=str(finding),remaining_limitation=limitation,business_implication=implication)
        self.entries.append(row); print(f'[{stage}] {status}: {test} — {finding}',flush=True)
    def table(self,name,rows):
        d=rows if isinstance(rows,pd.DataFrame) else pd.DataFrame(rows)
        d.to_csv(self.out/(name+'.csv'),index=False); self.artifacts.append(name+'.csv'); return d
    def plot(self,name,fig):
        fig.tight_layout(); fig.savefig(self.out/(name+'.png'),dpi=180,bbox_inches='tight'); plt.close(fig); self.artifacts.append(name+'.png')
    def run(self,stage,test,fn,limitation,implication):
        try: fn()
        except Unavailable as e: self.note(stage,test,'NOT EVALUATED',e,limitation,implication)
        except Exception as e:
            self.log.append(f'{stage} / {test}\n'+traceback.format_exc())
            self.note(stage,test,'ERROR',f'{type(e).__name__}: {e}',limitation,implication)
    def load_snapshot(self):
        a=self.data/'app'; self.meta=json.loads((a/'meta.json').read_text(encoding='utf-8'))
        if self.meta.get('source')!='real': raise Unavailable('App snapshot is not marked real; refusing mock data')
        self.cells=read(a/'cells.parquet'); self.pred=read(a/'predictions.parquet')
        require(self.cells,['cell_id','bfs_nummer','kanton','pop','cp_total','cp_total_3x3'])
        require(self.pred,['cell_id','charger','pred_occupancy','pred_low','pred_high','model_version'])
        if self.cells.cell_id.duplicated().any() or self.pred.duplicated(['cell_id','charger']).any(): raise ValueError('Duplicate snapshot keys')
        versions=sorted(self.pred.model_version.astype(str).unique())
        expected_version=app_model()[0]
        if versions!=[expected_version]: raise Unavailable(f'Expected {expected_version} (predict_v2.py); found {versions}. Recheck evaluation compatibility.')
        self.snapshot_ok=True
        missing=(set(self.cells.cell_id)-set(self.pred.cell_id)); orphan=(set(self.pred.cell_id)-set(self.cells.cell_id))
        expected=len(self.cells)*len(CHARGERS); bad=~self.pred.pred_occupancy.between(0,1)
        bad_band=~(self.pred.pred_low.between(0,1)&self.pred.pred_high.between(0,1)&(self.pred.pred_low<=self.pred.pred_occupancy)&(self.pred.pred_occupancy<=self.pred.pred_high))
        invalid_types=~self.pred.charger.isin(CHARGERS)
        incomplete=int((self.pred.groupby('cell_id').charger.nunique()!=len(CHARGERS)).sum())
        checks=[('duplicate_cell_keys',0),('duplicate_prediction_keys',0),('cells_without_predictions',len(missing)),('orphan_prediction_cells',len(orphan)),('missing_or_extra_prediction_rows',abs(expected-len(self.pred))),('invalid_charger_rows',int(invalid_types.sum())),('incomplete_charger_sets',incomplete),('invalid_point_prediction',int(bad.sum())),('invalid_prediction_band',int(bad_band.sum()))]
        self.table('01_snapshot_checks',[{'check':k,'violations':v} for k,v in checks]); self.table('01_cell_missingness',[{'feature':c,'missing_share':self.cells[c].isna().mean()} for c in self.cells])
        self.note('01','Snapshot integrity','ISSUE' if any(v for _,v in checks) else 'EVALUATED',f'{len(self.cells):,} cells; {len(self.pred):,} predictions; {sum(v for _,v in checks)} flagged checks/rows (not disjoint).','Schema/range checks do not establish source correctness or historical feature availability.','Invalid or missing predictions should not be used to recommend investments.')
        if missing or orphan or len(self.pred)!=expected or invalid_types.any() or incomplete or bad.any(): self.snapshot_ok=False
    def load_errors(self):
        self.errors=valid_errors(read(self.data/'app'/'prediction_errors.parquet'))
        if self.errors.empty: raise Unavailable('No valid exported OOF errors')
        self.note('02','OOF evidence provenance','PARTIAL',f'{len(self.errors):,} valid exported site-fold OOF rows; three columns (type, prediction, observed).','Export has no site IDs, fold IDs, timestamps or interval bounds; model metadata and export cannot independently prove matching training runs.','Useful for pooled predictive errors, not independent geographic or financial validation.')
    def complete_features(self, frame):
        """Recompute only absent road/job columns using the exact production feature functions.
        Never fill unknown features with zero, or substitute another model's predictions.
        Existing columns and raw files are left unchanged.
        """
        import predict_v2 as pv
        from site_features import ROAD_COLUMNS, JOB_COLUMNS, road_features, job_features
        missing=set(pv.FEATURES)-set(frame.columns)
        if not missing: return frame, []
        recoverable=set(ROAD_COLUMNS)|set(JOB_COLUMNS)
        if missing-recoverable:
            raise Unavailable(f'Unrecoverable model columns: {sorted(missing-recoverable)}')
        require(frame,['E','N'])
        if not np.isfinite(frame[['E','N']].to_numpy(float)).all():
            raise Unavailable('Missing/nonfinite LV95 coordinates; cannot reconstruct features')
        bundle=self.data/'app'/'live'
        meta=json.loads((bundle/'model.json').read_text(encoding='utf-8'))
        if meta.get('model_version')!=app_model()[0] or list(meta.get('features',[]))!=list(pv.FEATURES):
            raise Unavailable('Live feature bundle does not match current model version/features')
        result=frame.copy()
        for filename, cols, fn in [('roads.parquet',ROAD_COLUMNS,road_features),('jobs.parquet',JOB_COLUMNS,job_features)]:
            needed=[c for c in cols if c in missing]
            if not needed: continue
            if filename not in self._feature_inputs:
                self._feature_inputs[filename]=read(bundle/filename)
            inputs=self._feature_inputs[filename]
            if inputs.empty: raise Unavailable(f'Empty {filename}; cannot reconstruct {needed}')
            required=['kind','E','N','dwv'] if filename=='roads.parquet' else ['E','N','jobs','retail_jobs']
            require(inputs,required)
            if filename=='roads.parquet' and not {'motorway','ramp','traffic'}<=set(inputs.kind.astype(str)):
                raise Unavailable('Incomplete road data in live bundle')
            reconstructed=fn(result[['E','N']],inputs)
            require(reconstructed,needed)
            if not reconstructed[needed].index.equals(result.index):
                raise Unavailable('Reconstructed feature index does not match input rows')
            for col in needed: result[col]=reconstructed[col]
        require(result,pv.FEATURES)
        return result,sorted(missing)
    def evaluation_points(self):
        if self.points is None: raise Unavailable('Missing full training table')
        self.points, cols=self.complete_features(self.points)
        if cols: self.reconstructed_points=cols
        return self.points
    def data_quality(self):
        self.points=read(self.data/'points'/'points.parquet'); require(self.points,['use_for_training','occupied_share_12m','evse_id','site_id','ladeart'])
        p=self.points; t=p.loc[p.use_for_training.eq(True)&p.occupied_share_12m.between(0,1)].copy()
        rows=[]
        for lad,g in p.groupby('ladeart',dropna=False,observed=True):
            tt=t[t.ladeart.eq(lad)]; rows.append({'ladeart':lad,'all_points':len(g),'eligible_points':len(tt),'eligible_share':len(tt)/len(g),'eligible_sites':tt.site_id.nunique(),'median_months':tt.months_12m.median() if 'months_12m' in tt else np.nan,'median_known_hours':tt.hours_known_12m.median() if 'hours_known_12m' in tt else np.nan})
        self.table('01_training_selection',rows)
        if 'exclude_reason' in p: self.table('01_exclusions',p.loc[~p.use_for_training.eq(True),'exclude_reason'].fillna('unspecified').value_counts().rename_axis('reason').reset_index(name='n'))
        self.note('01','Selection and measurement quality','ISSUE' if p.evse_id.duplicated().any() else 'EVALUATED',f'{len(t):,}/{len(p):,} eligible points; {t.site_id.nunique():,} sites; {p.evse_id.duplicated().sum()} duplicate EVSE IDs.','Availability of known-status hours and selection of existing sites can introduce non-random selection; excluded sites lack usable ground truth.','Screening conclusions may favour mature, well-reported stations.')
    def shift(self):
        if self.points is None: raise Unavailable('Full training table absent: data/points/points.parquet')
        c=read(self.data/'candidates'/'candidates.parquet'); require(c,['charger','cell_id'])
        import model_v2 as mv, predict_v2 as pv
        # Preserve the original shift check, extending it to the six new app features when available.
        missing=[]
        try:
            self.evaluation_points()
            c, self.reconstructed_candidates=self.complete_features(c)
        except Unavailable as e:
            missing.append(str(e))
        t=self.points.loc[self.points.use_for_training.eq(True)&self.points.occupied_share_12m.between(0,1)]
        features=list(dict.fromkeys(mv.ENV+[f for f in pv.FEATURES if f in getattr(mv,'ROAD',[]) + getattr(mv,'JOBS',[])]))
        absent=[f for f in features if f not in t or f not in c]
        rows=[]
        for ch,lad in CHARGERS.items():
            train=t[t.ladeart.eq(lad)]; cand=c[c.charger.eq(ch)].drop_duplicates('cell_id')
            for f in features:
                if f in train and f in cand:
                    s=shift_stats(train[f],cand[f])
                    if s: rows.append({'charger':ch,'feature':f,**s})
        if not rows: raise Unavailable('No comparable numeric features')
        d=self.table('01_distribution_shift',rows); d=d.sort_values('KS_distance',ascending=False)
        fig,ax=plt.subplots(figsize=(9,6)); q=d.head(12).iloc[::-1]; ax.barh(q.charger+' / '+q.feature,q.KS_distance); ax.set(xlabel='KS distance (0–1)',title='Largest train-to-candidate feature shifts'); self.plot('01_distribution_shift',fig)
        r=d.iloc[0]; limitation='Univariate shift is not an error estimate; training unit is EVSE, application unit cell/type. Current features may differ from historical conditions.'
        if self.reconstructed_points or self.reconstructed_candidates:
            limitation+=' Missing road/job features were reconstructed in memory using the current live bundle; older local tables are not version-hash verified.'
        if absent or missing: limitation+=f' Missing features: {absent}; reconstruction limitations: {missing}.'
        self.note('01','Distribution shift','PARTIAL' if absent or missing else 'EVALUATED',f'Largest KS distance: {r.feature}, {r.charger} = {r.KS_distance:.3f}.',limitation,'High-shift candidates require additional site-level diligence.')
    def proxy_shift(self):
        if not self.snapshot_ok: raise Unavailable('Valid app snapshot required')
        rows=[]; a=self.cells[self.cells.cp_total.gt(0)]; b=self.cells[self.cells.cp_total.eq(0)]
        for f in ['pop','ev_bev','ev_phev','car_km_weekday','parking_public','parking_customers','cp_total_3x3']:
            if f in a:
                s=shift_stats(a[f],b[f]);
                if s: rows.append({'feature':f,**s})
        self.table('01_cell_coverage_proxy',rows)
        self.note('01','Infrastructure coverage proxy','PARTIAL',f'{len(a):,} cells with existing points vs {len(b):,} without.','These are infrastructure groups, not actual training vs candidate feature distributions.','Shows whether underserved areas differ systematically from served areas.')
    def error_analysis(self):
        if self.errors is None: raise Unavailable('No valid exported OOF errors')
        e=self.errors; rows=[{'segment':'All',**measures(e.y,e.pred_occupancy)}]
        for lad,g in e.groupby('ladeart'): rows.append({'segment':lad,**measures(g.y,g.pred_occupancy)})
        d=self.table('02_point_metrics',rows)
        q=e.assign(actual_bin=pd.cut(e.y,[-.00001,.05,.10,.20,.40,1],include_lowest=True))
        self.table('02_error_by_actual_occupancy',[{'ladeart':lad,'actual_bin':str(b),**measures(g.y,g.pred_occupancy)} for (lad,b),g in q.groupby(['ladeart','actual_bin'],observed=True)])
        fig,axs=plt.subplots(1,3,figsize=(12,4),sharex=True,sharey=True)
        for ax,lad in zip(axs,['AC','DC','HPC']):
            g=e[e.ladeart.eq(lad)]; ax.scatter(100*g.y,100*g.pred_occupancy,s=4,alpha=.18); ax.plot([0,100],[0,100],'--',color='gray'); ax.set(title=lad,xlabel='Observed occupancy (%)',xlim=(0,100),ylim=(0,100))
        axs[0].set_ylabel('Predicted occupancy (%)'); self.plot('02_actual_vs_predicted',fig)
        fig,ax=plt.subplots(figsize=(8,4)); g=d[d.segment!='All']; ax.bar(g.segment,g.MAE_pp); ax.set(ylabel='MAE (percentage points)',title='Out-of-fold error by charger class'); self.plot('02_mae_by_type',fig)
        all_=d.iloc[0]; self.note('02','Point accuracy and failure modes','EVALUATED',f"Pooled MAE {all_.MAE_pp:.2f} pp; RMSE {all_.RMSE_pp:.2f} pp; R² {all_.R2:.3f}; Spearman {all_.Spearman:.3f}.",'Pooled OOF metrics differ from fold-averaged metrics; same-period existing locations only; actual-occupancy bins mechanically reveal regression to the mean and are descriptive.','Use rankings and segment errors, not an assumption of precise individual occupancy.')
    @staticmethod
    def error_pairs_match(a,b,tolerance=1e-7):
        """Compare paired observed/predicted values, order independent. Not an ID/hash proof."""
        cols=['ladeart','y','pred_occupancy']
        if a is None or b is None or len(a)!=len(b): return False
        a=a[cols].assign(ladeart=a.ladeart.astype(str)).sort_values(cols).reset_index(drop=True)
        b=b[cols].assign(ladeart=b.ladeart.astype(str)).sort_values(cols).reset_index(drop=True)
        return bool(a.ladeart.equals(b.ladeart) and np.allclose(a[cols[1:]],b[cols[1:]],rtol=0,atol=tolerance))
    def spatial(self):
        import model_v2 as mv
        col=app_model()[1]
        models=list(dict.fromkeys(['mean','mean_by_type','neighbour_rule','gbm_env','gbm_env_w_hs',col]))
        fields=['scheme','fold','evse_id','site_id','y','ladeart',col]
        reason=''
        try:
            o=read(self.data/'model'/'v2_oof.parquet'); require(o,fields)
            if set(o.scheme)!=set(mv.SCHEMES): raise Unavailable('Local OOF lacks current CV schemes')
            if o.duplicated(['scheme','evse_id']).any() or not o[col].between(0,1).all():
                raise Unavailable('Local OOF has duplicate keys or invalid app predictions')
            if not self.error_pairs_match(o[o.scheme.eq('site')].rename(columns={col:'pred_occupancy'}),self.errors):
                raise Unavailable('Local site-fold OOF pairs do not match deployed error export')
        except Unavailable as e:
            reason=str(e)
            if self.skip_refit: raise Unavailable(reason+'; refit disabled by --skip-refit')
            p,ref=mv.prepare(self.evaluation_points()); p=p.reset_index(drop=True)
            require(p,['evse_id','site_id','hours_known_12m',mv.TARGET,*[v[0] for v in mv.SCHEMES.values()]])
            from threadpoolctl import threadpool_limits
            parts=[]
            print('Rebuilding spatial OOF for evaluation only: '+reason,flush=True)
            with threadpool_limits(limits=4):
                for scheme in mv.SCHEMES:
                    fold_oof,_=mv.cross_validate(p,ref,scheme,models=models,importance=False)
                    parts.append(fold_oof)
            o=pd.concat(parts,ignore_index=True)
            require(o,fields)
            if o.duplicated(['scheme','evse_id']).any() or not o[col].between(0,1).all():
                raise Unavailable('Reconstructed OOF has duplicate keys or invalid app predictions')
            self.oof_refitted=True
            self.table('02_reconstructed_oof',o)
        self.oof=o.assign(app_model=o[col]); rows=[]
        models=[m for m in models if m in o]
        pairs_match=self.error_pairs_match(o[o.scheme.eq('site')].rename(columns={col:'pred_occupancy'}),self.errors)
        self.table('02_spatial_provenance',[{'model_version':app_model()[0],'model_column':col,'refitted':self.oof_refitted,'refit_reason':reason,'site_fold_pairs_match_export':pairs_match,'reconstructed_features':','.join(self.reconstructed_points)}])
        for (scheme,fold),g in o.groupby(['scheme','fold']):
            for name in models:
                for lad,gg in [('All',g),*list(g.groupby('ladeart'))]:
                    if len(gg)>=30: rows.append({'scheme':scheme,'fold':fold,'model':name,'segment':lad,**measures(gg.y,gg[name])})
        if not rows: raise Unavailable('No usable spatial folds')
        d=self.table('02_spatial_fold_metrics',rows); s=d.groupby(['scheme','model','segment'],as_index=False).agg(folds=('fold','nunique'),MAE_pp=('MAE_pp','mean'),Spearman=('Spearman','mean'),Spearman_sd=('Spearman','std'),R2=('R2','mean'),top10_lift=('top10_lift','mean')); self.table('02_spatial_summary',s)
        q=s[(s.segment=='All')&(s.model==col)]; fig,ax=plt.subplots(figsize=(8,4)); ax.bar(q.scheme,q.Spearman,yerr=q.Spearman_sd.fillna(0)); ax.set(ylabel='Mean fold Spearman',title='Generalisation across spatial holdouts'); self.plot('02_spatial_generalisation',fig)
        # Fold grouping check: site IDs can cross block boundaries; disclose counts.
        leak=[]
        for scheme,g in o.groupby('scheme'):
            leak.append({'scheme':scheme,'site_ids_in_multiple_folds':int((g.groupby('site_id').fold.nunique()>1).sum()),'duplicate_evse_ids':int(g.evse_id.duplicated().sum())})
        self.table('02_fold_integrity',leak)
        source='Evaluation-only refit on local points using current model functions' if self.oof_refitted else 'Local OOF file'
        self.note('02','Spatial validation and baselines','EVALUATED' if pairs_match else 'PARTIAL', '; '.join(f'{r.scheme}: Spearman {r.Spearman:.3f}' for r in q.itertuples())+f'; site-fold pairs match app error export: {pairs_match}.',f'{source}; no guaranteed model-run hash. Refit features: {self.reconstructed_points}. Nonmatching pairs mean this is evidence for the current model specification, not verified deployed-model OOF. Fold grouping check does not audit all feature-generation code. Spatial blocks may share nearby conditions.','Compare weighted model with simple baselines and inspect regional performance degradation.')
        if self.points is not None:
            cols=[c for c in ['evse_id','pop','cp_other_3x3','operator','months_12m','max_power_kw'] if c in self.points]
            a=o[o.scheme.eq('site')].merge(self.points[cols].drop_duplicates('evse_id'),on='evse_id',how='left',validate='many_to_one')
            slices=[]
            for f in ['pop','cp_other_3x3','months_12m','nb_dist_knn_km']:
                if f not in a: continue
                cuts={'pop':[-np.inf,100,1000,5000,np.inf],'cp_other_3x3':[-np.inf,0,2,10,np.inf],'months_12m':[-np.inf,8,11,np.inf],'nb_dist_knn_km':[-np.inf,1,3,5,np.inf]}[f]
                for (lad,b),g in a.assign(bin=pd.cut(a[f],cuts)).groupby(['ladeart','bin'],observed=True):
                    if len(g)>=30: slices.append({'feature':f,'ladeart':lad,'bin':str(b),**measures(g.y,g[col])})
            self.table('02_error_slices',slices)
    def temporal(self):
        if self.points is None or self.oof is None: raise Unavailable('Requires full points and v2_oof tables with EVSE IDs')
        f=self.data/'bfe_live'/'point_day.csv'
        if not f.exists(): raise Unavailable('Missing post-training live observations')
        x=pd.read_csv(f,usecols=['evse_id','date','n_known','n_occupied']); x=x[x.date.astype(str)>'2026-10-31']; x=x[x.n_known>0]
        agg=x.groupby('evse_id').agg(known=('n_known','sum'),occupied=('n_occupied','sum'),days=('date','nunique')).reset_index(); agg=agg[(agg.days>=7)&(agg.known>=500)]; agg['november']=agg.occupied/agg.known
        o=self.oof[self.oof.scheme.eq('site')].merge(agg,on='evse_id',validate='one_to_one'); rows=[]
        for lad,g in [('All',o),*list(o.groupby('ladeart'))]:
            if len(g): rows.append({'segment':lad,'comparison':'annual OOF vs later short-window occupancy',**measures(g.november,g.app_model)})
        if not rows: raise Unavailable('No eligible matched EVSE IDs')
        self.table('02_temporal_proxy',rows); self.note('02','Later-period robustness proxy','PARTIAL',f'{len(o):,} matched points; {x.date.min()} to {x.date.max()}.',f'Short-window November occupancy is not annual occupancy; features and model selection may contain later information; no true as-of backtest. OOF source: {"evaluation-only refit on local points" if self.oof_refitted else "local OOF"}; not independently version-hash verified.','Seasonality and temporal drift can affect the investment estimate.')
    def band_snapshot(self):
        if not self.snapshot_ok: raise Unavailable('Valid app snapshot required')
        p=self.pred.assign(width_pp=100*(self.pred.pred_high-self.pred.pred_low)); d=self.table('03_deployed_band_width',p.groupby('charger').width_pp.agg(['count','mean','median','max']).reset_index()); self.note('03','Deployed interval width','PARTIAL', '; '.join(f'{r.charger}: mean {r.mean:.1f} pp' for r in d.itertuples()),'The published predictions have no observed outcomes; width is not coverage.','Large intervals should temper confidence in individual locations.')
    def independent_holdout(self):
        if self.skip_refit: raise Unavailable('Refit disabled by --skip-refit')
        if self.points is None: raise Unavailable('Missing data/points/points.parquet; exported errors have no bounds or groups')
        import model_v2 as mv, predict_v2 as pv
        from sklearn.model_selection import GroupShuffleSplit
        p,_=mv.prepare(self.evaluation_points()); p=p.reset_index(drop=True)
        require(p,['site_id','fold_block_10km',*pv.FEATURES,mv.TARGET,'hours_known_12m'])
        # Assign an entire physical site to one block to prevent a site spanning two sets.
        groups=p.groupby('site_id')['fold_block_10km'].transform('first')
        if groups.isna().any() or p.site_id.isna().any(): raise Unavailable('Missing holdout grouping IDs')
        tr,rest=next(GroupShuffleSplit(n_splits=1,test_size=.4,random_state=SEED).split(p,groups=groups))
        ca,te=next(GroupShuffleSplit(n_splits=1,test_size=.5,random_state=SEED+1).split(p.iloc[rest],groups=groups.iloc[rest])); ca,te=rest[ca],rest[te]
        train,cal,test=p.iloc[tr],p.iloc[ca],p.iloc[te]
        for a,b in [(train,cal),(train,test),(cal,test)]:
            assert not(set(a.site_id)&set(b.site_id))
        print('Training evaluation-only point and quantile estimators by charger group...',flush=True)
        from threadpoolctl import threadpool_limits
        with threadpool_limits(limits=4):
            models=pv.fit_models(train)
            c=pv.predict(models,cal).assign(y=cal[mv.TARGET].to_numpy(),ladeart=cal.ladeart.astype(str).to_numpy())
            if not set(test.ladeart.astype(str)).issubset(set(c.ladeart)): raise Unavailable('A test charger class is missing in calibration split')
            offsets=pv.conformal_offsets(c)
            raw=pv.predict(models,test); pred=pv.predict(models,test,offsets)
        self.holdout=(c,pred.assign(y=test[mv.TARGET].to_numpy(),ladeart=test.ladeart.astype(str).to_numpy(),site_id=test.site_id.to_numpy(),cell_id=test.cell_id.to_numpy()))
        self.table('03_split_sizes',[{'split':name,'points':len(x),'sites':x.site_id.nunique(),'assigned_blocks':groups.iloc[idx].nunique()} for name,x,idx in [('train',train,tr),('calibration',cal,ca),('test',test,te)]])
        rows=[]
        for band,pp in [('raw',raw),('calibrated',pred)]:
            z=pp.assign(y=test[mv.TARGET].to_numpy(),ladeart=test.ladeart.astype(str).to_numpy())
            for lad,g in [('All',z),*list(z.groupby('ladeart'))]:
                y,l,h=g.y,g.pred_low,g.pred_high; score=h-l+2/(1-COVERAGE)*(np.maximum(l-y,0)+np.maximum(y-h,0))
                rows.append({'band':band,'segment':lad,'n':len(g),'coverage':((y>=l)&(y<=h)).mean(),'mean_width_pp':100*(h-l).mean(),'below':(y<l).mean(),'above':(y>h).mean(),'interval_score_pp':100*score.mean()})
        d=self.table('03_holdout_coverage',rows); self.table('03_holdout_point_metrics',[{'segment':lad,**measures(g.y,g.pred_occupancy)} for lad,g in [('All',self.holdout[1]),*list(self.holdout[1].groupby('ladeart'))]])
        q=d[d.band.eq('calibrated')]; fig,ax=plt.subplots(figsize=(8,4)); ax.bar(q.segment,100*q.coverage); ax.axhline(80,linestyle='--',color='gray',label='Nominal 80%'); ax.set(ylabel='Observed coverage (%)',ylim=(0,100),title='Separate geographic calibration and test'); ax.legend(); self.plot('03_holdout_coverage',fig)
        r=q[q.segment.eq('All')].iloc[0]; self.note('03','Geographic train/calibration/test','EVALUATED',f'Coverage {r.coverage:.1%}; width {r.mean_width_pp:.1f} pp (nominal 80%).',f'Re-fitted evaluation model, not the deployed full-fit model; development already saw the dataset; site-block split is approximate and not a prospective greenfield test. Reconstructed features: {self.reconstructed_points}; local training table is not version-hash verified.','Coverage and width quantify risk of under- or over-confidence on held-out regions.')
    def financial(self):
        if not self.snapshot_ok: raise Unavailable('Valid app snapshot required')
        if self.errors is None: raise Unavailable('Exported OOF errors needed for current gap definition')
        import business_case as bc, energy, gaps
        a=self.data/'app'; tariffs=read(a/'energy_prices.parquet'); self.prices=energy.cell_prices(self.cells,tariffs,bc.ELCOM_CATEGORY,path='data/app/energy_prices.parquet')
        self.chance=gaps.chance_model(self.errors); self.bc=bc
        self.table('04_elcom_coverage',[{'charger':ch,'tariff_year':self.prices.year,'median_CHF_kWh':np.median(self.prices.price[ch]),'municipality_share':(self.prices.source[ch]==0).mean(),'canton_fallback_share':(self.prices.source[ch]==1).mean(),'swiss_fallback_share':(self.prices.source[ch]==2).mean()} for ch in CHARGERS])
        # Illustrative controlled stresses, not calibrated probabilities. Base uses repository defaults.
        scenarios={'Base':{},'Zero growth':{'occupancy_growth':0},'Energy +20%':{'energy_multiplier':1.2},'CAPEX +20%':{'capex_multiplier':1.2},'Demand -20%':{'occupancy_multiplier':.8},'Combined downside':{'occupancy_growth':0,'energy_multiplier':1.2,'capex_multiplier':1.2,'occupancy_multiplier':.8,'discount_rate':.08}}
        rows=[]; sites=[]; audits=[]; top_sets={}; base_sets={}; base_npvs={}
        for ch in CHARGERS:
            p=self.cells[['cell_id','kanton','pop']].merge(self.pred[self.pred.charger.eq(ch)],on='cell_id',validate='one_to_one',sort=False)
            occ=p.pred_occupancy.to_numpy(float); price=self.prices.price[ch]; assert len(p)==len(price)
            for name,cfg in scenarios.items():
                opts={k:v for k,v in cfg.items() if not k.endswith('_multiplier')}
                if 'capex_multiplier' in cfg: opts['capex_chf']=float(bc.DEFAULTS[ch]['capex_chf'])*cfg['capex_multiplier']
                o=(occ*cfg.get('occupancy_multiplier',1)).clip(0,1); pr=price*cfg.get('energy_multiplier',1)
                r=bc.evaluate(o,ch,energy_price_chf_kwh=pr,**opts); n=np.asarray(r['npv_chf']); be=np.asarray(r['break_even_occupancy']); chance=self.chance.chance(ch,o,be); gap=chance>=MIN_CHANCE-1e-9
                # The empirical ratio bins are applied to stressed demand too; this assumes transportability.
                ids=set(p.loc[gap,'cell_id']); ranked=p.assign(npv=n,chance=chance,gap=gap).loc[gap].sort_values(['npv','cell_id'],ascending=[False,True]); top=set(ranked.head(50).cell_id)
                if name=='Base': base_sets[ch]=ids; top_sets[ch]=top; base_npvs[ch]=n
                base=base_sets[ch]; union=top_sets[ch]|top
                rows.append({'charger':ch,'scenario':name,'scenario_overrides':json.dumps(cfg),'gap_cells':len(ids),'positive_point_NPV_cells':int((n>0).sum()),'base_gap_retention':len(base&ids)/len(base) if base else np.nan,'top50_jaccard':len(top_sets[ch]&top)/len(union) if union else np.nan,'median_npv_chf':np.median(n),'top50_gap_npv_sum_chf':ranked.head(50).npv.sum()})
                sites.append(pd.DataFrame({'cell_id':p.cell_id,'charger':ch,'scenario':name,'npv_chf':n,'break_even_chance':chance,'gap':gap}))
                self.financial_inputs.append((ch,name,p.cell_id.to_numpy(),o,pr,opts,n,be,chance,gap))
                # Verify analytical break-even against full NPV, including occupancy ceiling.
                feasible=np.isfinite(be)&(be>=0)&(be<=1); resid=np.full(len(be),np.nan)
                if feasible.any(): resid[feasible]=bc.evaluate(be[feasible],ch,energy_price_chf_kwh=pr[feasible],**opts)['npv_chf']
                audits.append({'charger':ch,'scenario':name,'finite_BE_in_0_1':int(feasible.sum()),'BE_residual_abs_gt_1CHF':int((np.abs(resid)>1).sum()),'max_abs_BE_residual_CHF':np.nanmax(np.abs(resid)) if feasible.any() else np.nan,'rounding_threshold_mismatches':int(((np.round(chance,3)>=MIN_CHANCE)!=gap).sum()),'gap_negative_point_NPV':int((gap&(n<0)).sum()),'point_NPV_positive_not_gap':int(((n>0)&~gap).sum())})
        self.scenarios=self.table('04_network_scenarios',rows); self.sites=pd.concat(sites,ignore_index=True); self.base=self.sites[self.sites.scenario.eq('Base')].copy(); a=self.table('04_break_even_and_api_audit',audits)
        self.table('04_cell_scenario_results',self.sites)
        self.table('04_default_financial_assumptions',[{'charger':ch,'parameter':key,'value':float(value),'source':getattr(value,'source','')} for ch in CHARGERS for key,value in bc.DEFAULTS[ch].items()])
        fig,ax=plt.subplots(figsize=(10,5)); self.scenarios.pivot(index='scenario',columns='charger',values='gap_cells').reindex(scenarios).plot.bar(ax=ax); ax.set(ylabel=f'Cells meeting {MIN_CHANCE:.0%} break-even chance',title='Network stress testing (distance filter off)'); ax.tick_params(axis='x',rotation=25); self.plot('04_gap_sensitivity',fig)
        self.note('04','Financial scenario and tariff robustness','EVALUATED',f'{len(scenarios)} scenarios × {len(CHARGERS)} charger types; app default chance {MIN_CHANCE:.0%}; modelled NPV, gap retention and top-50 overlap computed.','Scenario multipliers are deliberately illustrative; demand-shock ratio-bin transportability, tariff proxy and future financial inputs are unverified; no operator cashflows.','Prefer recommendations stable under explicit downside assumptions; scenario shares are not probabilities.')
        base_a=a[a.scenario.eq('Base')]; mm=int(base_a.rounding_threshold_mismatches.sum()); bad=int(a.BE_residual_abs_gt_1CHF.sum())
        self.note('04','Break-even and API consistency','ISSUE' if mm or bad else 'EVALUATED',f'{mm} base classifications differ after rounding chance to 3 decimals; {bad} feasible scenario break-even values have absolute NPV residual > CHF 1.','Tests snapshot calculations, not live HTTP response; local full data may differ. Analytic break-even ignores occupancy ceiling.','Near-threshold labels and break-even probabilities may be misleading; use unrounded comparisons and exact roots if affected.')
    def distance_sensitivity(self):
        if self.base is None: raise Unavailable('Base gap results unavailable')
        import gaps
        pts=read(self.data/'app'/'charging_points.parquet')
        require(pts,['lat','lon','dc','max_power_kw']); require(self.cells,['lat','lon'])
        # Use the exact deployed distance routine (same-type, straight-line approximation).
        dist=gaps.nearest_km(self.cells,pts); rows=[]
        for ch in CHARGERS:
            g=self.base[self.base.charger.eq(ch)].set_index('cell_id').reindex(self.cells.cell_id)
            for threshold in [0,.5,1,3,5]:
                for chance_threshold in CHANCE_OPTIONS:
                    mask=g.break_even_chance.to_numpy()>=chance_threshold-1e-9
                    if threshold>0: mask &= np.isfinite(dist[ch]) & (dist[ch]>=threshold)
                    rows.append({'charger':ch,'minimum_same_kind_distance_km':threshold,'minimum_break_even_chance':chance_threshold,'gap_cells':int(mask.sum()),'positive_point_NPV_gap_cells':int((mask&(g.npv_chf.to_numpy()>0)).sum())})
        self.table('04_gap_rule_sensitivity',rows)
        self.note('04','Gap rule and distance sensitivity','EVALUATED','All four charger types evaluated at four chance and five distance thresholds.','Nearest-point distances are straight-line approximations; thresholds express screening preferences rather than demonstrated unmet demand.','Quantifies how gap counts depend on the user-selected thresholds.')
    def monte_carlo(self):
        if self.base is None: raise Unavailable('Base gap results unavailable')
        import business_case as bc
        rows=[]
        for ch in CHARGERS:
            base=self.base[self.base.charger.eq(ch)].merge(self.pred[self.pred.charger.eq(ch)][['cell_id','pred_occupancy']],on='cell_id',validate='one_to_one')
            # Inspect top five base gaps and five near the chance threshold, not a representative network sample.
            g=base[base.gap].sort_values(['npv_chf','cell_id'],ascending=[False,True]); chosen=pd.concat([g.head(5).assign(sample='top NPV gaps'),base.assign(delta=(base.break_even_chance-MIN_CHANCE).abs()).sort_values(['delta','cell_id']).head(5).assign(sample='near threshold')]).drop_duplicates('cell_id')
            tariff=dict(zip(self.cells.cell_id,self.prices.price[ch]))
            for r in chosen.itertuples():
                kw=dict(occupancy=r.pred_occupancy,charger=ch,energy_price_chf_kwh=tariff[r.cell_id],occupancy_ratios=self.chance.ratios_for(ch,r.pred_occupancy),n_draws=3000,seed=SEED)
                res=bc.crash_test(**kw); repeat=bc.crash_test(**kw)
                rows.append({'cell_id':r.cell_id,'charger':ch,'sample':r.sample,'base_npv_chf':r.npv_chf,'occupancy_only_break_even_chance':r.break_even_chance,'monte_carlo_positive_NPV_share':res['chance'],'npv_p10':res['npv_p10'],'npv_p50':res['npv_p50'],'npv_p90':res['npv_p90'],'draws':res['n_draws'],'uses_model_error':res['model_error'],'same_seed_identical':res==repeat})
        if not rows: raise Unavailable('No candidate sites for Monte Carlo evaluation')
        d=self.table('04_existing_crash_test',rows)
        self.note('04','Existing Monte Carlo crash test','EVALUATED',f"{len(d)} deliberately selected cell/type examples; 3,000 draws each; reproducible same-seed runs: {int(d.same_seed_identical.sum())}/{len(d)}.",'The repository assumes independent triangular parameter draws and empirical occupancy ratios; selected sites are not representative, and simulated probabilities are not validated real-world frequencies.','Compare occupancy-only chance with broader financial stress; review parameter ranges and correlations before relying on results.')
    def decisions(self):
        if self.errors is None: raise Unavailable('No valid OOF errors')
        import business_case as bc, gaps
        # Separate calibration and test errors. If grouped holdout is available, use it.
        if self.holdout is not None:
            cal,test=self.holdout; label='geographic split; disjoint model training, chance calibration and test'; status='EVALUATED'
        else:
            # Row split is exploratory only: exported rows omit site IDs; no independent geography claim.
            e=self.errors.sample(frac=1,random_state=SEED).reset_index(drop=True); cut=len(e)//2; cal,test=e.iloc[:cut],e.iloc[cut:]; label='exploratory split of site-OOF error rows, not group-independent'; status='PARTIAL'
        model=gaps.chance_model(cal); rows=[]; reliability=[]; thresholds=CHANCE_OPTIONS; price_mode='uniform charger defaults (comparison isolates occupancy)'
        for ch,lad in CHARGERS.items():
            g=test[test.ladeart.eq(lad)].copy()
            if not len(g): continue
            y,p=g.y.to_numpy(float),g.pred_occupancy.to_numpy(float)
            real=bc.evaluate(y,ch); pred=bc.evaluate(p,ch); actual=np.asarray(real['npv_chf'])>=0; n=np.asarray(pred['npv_chf']); chance=model.chance(ch,p,np.asarray(pred['break_even_occupancy']))
            for t in thresholds:
                rows.append({'charger_scenario':ch,'validation':label,'electricity':price_mode,'rule':f'chance >= {t:g}',**classification(actual,chance>=t-1e-9),'NPV_MAE_CHF':np.mean(np.abs(n-np.asarray(real['npv_chf']))),'Brier_score':np.mean((chance-actual)**2)})
            rows.append({'charger_scenario':ch,'validation':label,'electricity':price_mode,'rule':'point NPV >= 0',**classification(actual,n>=0),'NPV_MAE_CHF':np.mean(np.abs(n-np.asarray(real['npv_chf'])))})
            for b in range(5):
                lo=b/5; hi=(b+1)/5; mask=(chance>=lo)&((chance<hi) if b<4 else (chance<=hi))
                if mask.any(): reliability.append({'charger_scenario':ch,'bin':f'{lo:.1f}-{hi:.1f}','n':int(mask.sum()),'mean_predicted_chance':chance[mask].mean(),'observed_proxy_break_even_share':actual[mask].mean()})
            # Top-K with predicted NPV (deterministic ties, one point per row, not site portfolio).
            k=min(50,len(g)); top=np.argsort(-n,kind='stable')[:k]; oracle=np.argsort(-np.asarray(real['npv_chf']),kind='stable')[:k]
            rows[-1].update({'top_k':k,'top_k_proxy_viable_share':actual[top].mean(),'top_k_proxy_regret_CHF':np.asarray(real['npv_chf'])[oracle].sum()-np.asarray(real['npv_chf'])[top].sum()})
        d=self.table('05_decision_metrics',rows); q=self.table('05_chance_reliability',reliability)
        fig,ax=plt.subplots(figsize=(7,6)); ax.plot([0,1],[0,1],'--',color='gray',label='Perfect calibration')
        for ch,g in q.groupby('charger_scenario'): ax.plot(g.mean_predicted_chance,g.observed_proxy_break_even_share,'o-',label=ch)
        ax.set(xlabel='Mean estimated break-even chance',ylabel='Share breaking even (occupancy-based proxy)',xlim=(0,1),ylim=(0,1),title='Break-even chance reliability'); ax.legend(); self.plot('05_chance_reliability',fig)
        base=d[d.rule.eq(f'chance >= {MIN_CHANCE:g}')]; self.note('05','Decision-level and break-even chance evaluation',status,'; '.join(f'{r.charger_scenario}: precision {r.precision:.1%}, recall {r.recall:.1%}' for r in base.itertuples()),f'{label}. Actual labels are modelled cashflows using measured occupancy, not realised profitability. Uniform tariffs isolate occupancy effects; HPC points are evaluated as both hypothetical 150 and 350 kW scenarios, not exact equipment matches. No distance filter tested here.','Quantifies potential false investments and missed opportunities under a controlled financial model; not a prospective probability of actual profit.')
    def stability(self):
        if self.scenarios is None: raise Unavailable('Network scenarios unavailable')
        s=self.sites; q=s.groupby(['cell_id','charger'],as_index=False).agg(scenarios_meeting_gap=('gap','sum'),scenarios=('scenario','nunique'),worst_case_npv_chf=('npv_chf','min')); q['scenario_gap_share']=q.scenarios_meeting_gap/q.scenarios; q=q.merge(self.base[['cell_id','charger','gap','npv_chf']],on=['cell_id','charger'],validate='one_to_one').rename(columns={'gap':'base_gap','npv_chf':'base_npv_chf'})
        self.table('05_site_robustness',q); a=q[q.base_gap]; counts=a.groupby('charger').agg(base_gaps=('cell_id','size'),all_scenarios=('scenario_gap_share',lambda x:(x==1).sum()),positive_worst_case=('worst_case_npv_chf',lambda x:(x>0).sum())).reset_index(); self.table('05_robustness_summary',counts)
        if not counts.empty:
            fig,ax=plt.subplots(figsize=(8,4)); counts.set_index('charger')[['base_gaps','all_scenarios']].plot.bar(ax=ax); ax.set(ylabel='Cells',title='Base gaps surviving every stress scenario'); ax.tick_params(axis='x',rotation=0); self.plot('05_robustness',fig)
        self.note('05','Investment ranking and scenario stability','EVALUATED',f'{len(a):,} base cell/type gaps; {int((a.scenario_gap_share==1).sum()):,} meet gap rule in every scenario.','Scenario count is not a probability; charger types and cells may overlap; independent per-point NPV ignores portfolio cannibalisation and grid/land feasibility.','Prioritise robust candidates for due diligence, not automatic investment.')
    def live_version(self):
        import sklearn
        f=self.data/'app'/'live'/'model.json'
        if not f.exists(): raise Unavailable('Live metadata absent')
        m=json.loads(f.read_text()); same=m['sklearn']==sklearn.__version__
        self.note('02','Live model version compatibility','EVALUATED' if same else 'ISSUE',f"Bundle sklearn {m['sklearn']}; installed {sklearn.__version__}; version match={same}.",'This metadata check alone is not a live prediction smoke test; see the separate live snapshot consistency check.','Custom-site inference may be unavailable while snapshot evaluation still works.')
    def local_source_consistency(self):
        if not self.snapshot_ok: raise Unavailable('Valid app snapshot required')
        from schema import check
        from config import CELL_COLUMNS, CELL_KEY_COLUMNS, PRED_COLUMNS, PRED_KEY_COLUMNS
        rows=[]
        for label,relative,snapshot,columns,keys in [
            ('cells','cells/cells.parquet',self.cells,CELL_COLUMNS,CELL_KEY_COLUMNS),
            ('predictions','model/predictions.parquet',self.pred,PRED_COLUMNS,PRED_KEY_COLUMNS)]:
            path=self.data/relative
            if not path.exists():
                rows.append({'component':label,'preferred_local_file':relative,'usable_local':False,'matches_snapshot':True,'detail':'No local override; app snapshot used'})
                continue
            try:
                local,report=check(read(path),columns,keys,relative)
                deployed,_=check(snapshot,columns,keys,'app snapshot')
            except Exception as e:
                rows.append({'component':label,'preferred_local_file':relative,'usable_local':False,'matches_snapshot':True,'detail':f'Unreadable local override; backend falls back: {e}'})
                continue
            if report['fatal']:
                rows.append({'component':label,'preferred_local_file':relative,'usable_local':False,'matches_snapshot':True,'detail':'Fatal schema failure; backend falls back'})
                continue
            a=local.sort_values(list(keys)).reset_index(drop=True)
            b=deployed.sort_values(list(keys)).reset_index(drop=True)
            # Same values in the backend's schema, independent of row order and dtype.
            try:
                pd.testing.assert_frame_equal(a,b,check_dtype=False,check_exact=False,rtol=0,atol=1e-7)
                same=True
            except AssertionError: same=False
            versions=sorted(local.model_version.astype(str).unique()) if label=='predictions' else []
            rows.append({'component':label,'preferred_local_file':relative,'usable_local':True,'matches_snapshot':same,'detail':f'Local rows {len(a)}; app rows {len(b)}; model versions {versions}'})
        import gaps
        err,path=gaps.read_errors(self.data)
        same=self.error_pairs_match(valid_errors(err),self.errors) if err is not None else False
        rows.append({'component':'break-even error calibration','preferred_local_file':str(path),'usable_local':err is not None,'matches_snapshot':same,'detail':'Backend prefers model/v2_band_oof.parquet over app/prediction_errors.parquet'})
        d=self.table('02_local_source_consistency',rows)
        mismatch=d.loc[~d.matches_snapshot,'component'].tolist()
        self.note('02','Local backend data source consistency','ISSUE' if mismatch else 'EVALUATED',f'Local overrides differing from app snapshot: {mismatch or "none"}.','Checks backend file precedence and schema-normalised values; does not alter source files or certify a remote deployment.','Run the app with one coherent data bundle; old full exports can override newer deployed files.')
    def live_snapshot_consistency(self):
        if not self.snapshot_ok: raise Unavailable('Valid app snapshot required')
        import sklearn
        from live_model import LiveModel
        from threadpoolctl import threadpool_limits
        folder=self.data/'app'/'live'
        meta=json.loads((folder/'model.json').read_text(encoding='utf-8')) if (folder/'model.json').exists() else {}
        if meta.get('sklearn')!=sklearn.__version__ or meta.get('model_version')!=app_model()[0]:
            raise Unavailable('Live bundle version or scikit-learn mismatch')
        # Trusted project bundle only. Load exactly the model the application loads.
        if not (folder/'model.joblib').exists(): raise Unavailable('Live model bundle missing')
        with threadpool_limits(limits=4):
            live=LiveModel.load(folder)
            require(self.cells,['cell_id','x_center','y_center','pop'])
            eligible=self.cells[self.cells['pop']>0]
            if eligible.empty: raise Unavailable('No inhabited cells for live comparison')
            selected=eligible.sample(min(40,len(eligible)),random_state=1).reset_index(drop=True)
            sites=live.cell_sites(selected[['cell_id','x_center','y_center']]).merge(pd.DataFrame({'charger':list(CHARGERS)}),how='cross')
            got=live.predict(sites[['E','N','charger']])
        cols=['pred_occupancy','pred_low','pred_high']
        actual=sites[['cell_id','charger','E','N']].copy().join(got[['cell_id',*cols]].rename(columns={'cell_id':'live_cell_id',**{c:c+'_live' for c in cols}}))
        m=actual.merge(self.pred[['cell_id','charger',*cols]],on=['cell_id','charger'],how='left',validate='one_to_one')
        for c in cols: m[c+'_abs_diff']=abs(m[c+'_live']-m[c])
        ok=m.live_cell_id.eq(m.cell_id)&m[[c+'_abs_diff' for c in cols]].le(1e-4+1e-9).all(axis=1)
        m['matches_snapshot']=ok
        self.table('02_live_snapshot_consistency',m)
        matched=int(m[cols].notna().all(axis=1).sum()); maxdiff=m['pred_occupancy_abs_diff'].max()
        self.note('02','Live prediction vs app snapshot','EVALUATED' if ok.all() else 'ISSUE',f'{int(ok.sum())}/{len(m)} combinations agree on cell, prediction and bounds; {matched}/{len(m)} map rows present; maximum point difference {100*maxdiff:.4f} pp.','Deterministic sample of up to 40 inhabited app cells at the canonical candidate locations; direct live bundle inference, not the HTTP API or a nationwide exhaustive test. The local-source consistency check separately detects stale overrides.','Use only a coherent map/live model for comparing candidate locations.')
    def provenance(self):
        if not self.snapshot_ok: raise Unavailable('Valid app snapshot required')
        files=['app/backend/main.py','app/backend/gaps.py','app/backend/coverage.py','app/backend/plan.py',
               'scripts/predict_v2.py','scripts/model_v2.py','scripts/business_case.py','scripts/backtest_new_sites.py',
               'scripts/competition_effect.py','scripts/critical_evaluation.py','data/app/meta.json','data/app/cells.parquet',
               'data/app/predictions.parquet','data/app/prediction_errors.parquet','data/app/energy_prices.parquet',
               'data/app/charging_points.parquet','data/app/coverage_hectares.parquet','data/app/live/model.json',
               'data/app/live/model.joblib','data/points/points.parquet','data/model/v2_oof.parquet',
               'data/model/v2_band_oof.parquet','data/bfe_history/point_month.parquet','data/bfe_history/months.csv',
               'data/bfe_locations/sites.parquet','data/bfe_locations/evse_locations.parquet','data/lv95/charging_points.csv']
        files+=['data/app/live/'+f.name for f in sorted((self.data/'app'/'live').glob('*.parquet'))]
        rows=[]
        for rel in files:
            f=self.root/rel; h=hashlib.sha256()
            if f.is_file():
                with f.open('rb') as stream:
                    for b in iter(lambda:stream.read(1024*1024),b''): h.update(b)
            rows.append({'file':rel,'exists':f.is_file(),'bytes':f.stat().st_size if f.is_file() else None,'sha256':h.hexdigest() if f.is_file() else None})
        self.table('01_input_provenance',rows)
        self.table('01_production_parameters',[{'model_version':app_model()[0],'oof_column':app_model()[1],'default_min_chance':MIN_CHANCE,'chance_options':json.dumps(CHANCE_OPTIONS),'seed':SEED}])
        self.note('01','Version provenance','PARTIAL',f'{sum(r["exists"] for r in rows)}/{len(rows)} listed inputs fingerprinted; production threshold {MIN_CHANCE:.0%}.','Fingerprints identify the inputs used for this run; no original training-run manifest or independently verified data lineage. Missing optional inputs are explicitly recorded.','Keep a reproducible evidence package; do not treat hashes as proof that training data generated the deployment.')

    def oof_comparison(self):
        if self.oof is None or self.errors is None: raise Unavailable('Need spatial and exported OOF')
        a=self.oof[self.oof.scheme.eq('site')].assign(pred_occupancy=lambda x:x.app_model)
        b=self.errors
        rows=[]
        for label,df in [('site-fold local or reconstructed',a),('deployed error export',b)]:
            for seg,g in [('All',df),*list(df.groupby('ladeart'))]:
                rows.append({'source':label,'segment':seg,**measures(g.y,g.pred_occupancy)})
        self.table('02_oof_source_comparison',rows)
        match=self.error_pairs_match(a,b)
        self.note('02','OOF source comparison','EVALUATED' if match else 'PARTIAL',f'Site-fold paired values match exported OOF: {match}. Segment-level metrics exported for both sources.','Matching values are not an identity proof; differing values cannot be resolved without original versioned OOF and feature tables. No arbitrary row matching or replacement of exported errors.','Keep deployed-error metrics distinct from evaluation-only refit results.')

    def historical(self):
        if self.skip_refit: raise Unavailable('Historical refit disabled by --skip-refit')
        if self.errors is None: raise Unavailable('Deployed error calibration unavailable')
        import backtest_new_sites as bt, gaps, sklearn
        from live_model import LiveModel
        from threadpoolctl import threadpool_limits
        paths=[self.data/'bfe_history'/x for x in ('point_month.parquet','months.csv')]+[self.data/'bfe_locations'/x for x in ('sites.parquet','evse_locations.parquet')]+[self.data/'lv95'/'charging_points.csv']
        missing=[str(p.relative_to(self.root)) for p in paths if not p.is_file()]
        if missing: raise Unavailable(f'Missing historical inputs: {missing}')
        folder=self.data/'app'/'live'; meta=json.loads((folder/'model.json').read_text(encoding='utf-8'))
        if meta.get('sklearn')!=sklearn.__version__ or meta.get('model_version')!=app_model()[0]: raise Unavailable('Live bundle incompatible')
        good=bt.clean_months(pd.read_csv(paths[1])); pm=read(paths[0]); evse=read(paths[3]); sites=read(paths[2])
        units=bt.test_units(pm,evse,sites,good).reset_index(drop=True)
        if units.empty: raise Unavailable('No eligible historical test units')
        train=bt.training_points(self.evaluation_points(),set(units.site_id),evse)
        if train.empty: raise Unavailable('No training points after excluding historical sites')
        live=LiveModel.load(folder)
        # Historical routine needs EVSE IDs, absent in live cp. Use the local identified network only if its
        # coordinate/type multiset matches the actual live network; otherwise expose the mismatch explicitly.
        cp=bt.charging_points()[['evse_id','E','N','dc']].reset_index(drop=True)
        def coords(d):
            return d[['E','N','dc']].assign(E=lambda x:x.E.round(3),N=lambda x:x.N.round(3),dc=lambda x:x.dc.astype(bool)).sort_values(['E','N','dc']).reset_index(drop=True)
        same=coords(cp).equals(coords(live.cp))
        # pandas dtype may differ; compare values independently of dtype
        if not same:
            try: pd.testing.assert_frame_equal(coords(cp),coords(live.cp),check_dtype=False,check_exact=False,rtol=0,atol=1e-3); same=True
            except AssertionError: pass
        opened=bt.opening_month(cp,evse,sites)
        print(f'Historical opening proxy: {len(units)} units; training without these sites: {len(train)}',flush=True)
        with threadpool_limits(limits=4):
            models=bt.fit_models(train)
            preds=[]
            for t0,g in units.groupby('open'):
                m=bt.as_of(live,models,cp,opened,t0)
                got=m.predict(g[['E','N','charger']])[['pred_occupancy']].copy(); got.index=g.index; preds.append(got)
        units=units.join(pd.concat(preds)); units['nb_rel']=bt.neighbour_rule(units,pm,evse,sites,good)
        level=bt.target_network(pm,evse); chance=gaps.chance_model(self.errors)
        import business_case as bc
        units['break_even']=[bc.break_even_occupancy(c) for c in units.charger]
        ramp=units.charger.map(lambda c:float(bc.DEFAULTS[c]['ramp_up_year1']))
        units['y1_today']=units.rel1*units.kind.map(level); units['on_track']=units.y1_today/ramp>=units.break_even
        units['chance']=np.nan
        for ch,g in units.groupby('charger'):
            units.loc[g.index,'chance']=chance.chance(ch,g.pred_occupancy.to_numpy(),g.break_even.to_numpy())
        units=units.dropna(subset=['pred_occupancy'])
        old=bt.MIN_CHANCE
        try:
            bt.MIN_CHANCE=MIN_CHANCE; summary=bt.metrics(units)
        finally: bt.MIN_CHANCE=old
        if summary.empty: raise Unavailable('Insufficient historical test units for metrics')
        self.table('02_historical_opening_units',units); self.table('02_historical_opening_summary',summary)
        self.table('02_historical_opening_provenance',[{'training_points':len(train),'test_units':len(units),'identified_network_matches_live':same,'unknown_opening_points':int((opened==np.iinfo(np.int64).min).sum()),'chance_calibration':'deployed export (may include test sites)','default_chance':MIN_CHANCE}])
        self.note('02','Retrospective new-site opening proxy','PARTIAL','; '.join(f'{r.kind}: n={r.units}, Spearman {r.spearman_model:.3f}, top20 lift {r.lift_top20:.2f}' for r in summary.itertuples())+f'; identified network matches live coordinates: {same}.','Uses repository backtest methodology: excludes held-out sites from model fit, removes later competition, but current non-competition features and other sites’ later targets remain; first-seen is an opening proxy. Deployed chance calibration may include test sites, so decision metrics are exploratory. If the identified network differs, historical reconstruction also differs from deployment.','Assess ranking of newly opened sites, not strictly prospective performance or independently calibrated profitability.')

    def regional_intervals(self):
        if self.holdout is None: raise Unavailable('No geographically held-out test set')
        d=self.holdout[1].merge(self.cells[['cell_id','kanton']],on='cell_id',how='left',validate='many_to_one')
        rows=[]
        for (kanton,lad),g in d.groupby(['kanton','ladeart'],dropna=False):
            y,l,h=g.y,g.pred_low,g.pred_high
            rows.append({'kanton':kanton,'ladeart':lad,'n':len(g),'sites':g.site_id.nunique(),'coverage':((y>=l)&(y<=h)).mean(),'width_pp':100*(h-l).mean(),'below':(y<l).mean(),'above':(y>h).mean(),'small_sample':len(g)<30})
        q=self.table('03_regional_interval_coverage',rows); valid=q[q.n>=30]
        self.note('03','Regional interval calibration','PARTIAL',f'{len(q)} canton/type groups; {len(valid)} with at least 30 observations; {int((valid.coverage<.8).sum())} of these below nominal 80%.','Descriptive subgroup coverage, not independent confidence intervals; spatial correlation, multiple comparisons and small samples. Uses refitted, not deployed bands.','Inspect regions and charger classes with undercoverage rather than relying on pooled calibration.')

    def exact_impact(self):
        if not self.financial_inputs: raise Unavailable('No financial scenarios')
        rows=[]; details=[]
        for ch,name,ids,o,price,opts,npv,be,chance,gap in self.financial_inputs:
            # Many cells share tariffs: solve once per unique price, then expand.
            unique,inv=np.unique(price,return_inverse=True)
            exact=exact_break_even(self.bc,ch,unique,opts)[inv]
            newchance=self.chance.chance(ch,o,exact); newgap=newchance>=MIN_CHANCE-1e-9
            # Same financial assumptions and NPV ranking; change only break-even root.
            oldtop=set(ids[gap][np.lexsort((ids[gap],-npv[gap]))[:50]]); newtop=set(ids[newgap][np.lexsort((ids[newgap],-npv[newgap]))[:50]])
            both=np.isfinite(be)&np.isfinite(exact); feasible=np.isfinite(exact)
            residual=np.full(len(o),np.nan)
            if feasible.any(): residual[feasible]=self.bc.evaluate(exact[feasible],ch,energy_price_chf_kwh=price[feasible],**opts)['npv_chf']
            # At occupancy zero a positive NPV is a valid minimum rather than a zero root.
            root=feasible&(exact>0); changed=gap!=newgap
            rows.append({'charger':ch,'scenario':name,'analytic_gap_count':int(gap.sum()),'exact_gap_count':int(newgap.sum()),'changed_classification':int(changed.sum()),'lost_gaps':int((gap&~newgap).sum()),'gained_gaps':int((~gap&newgap).sum()),'analytic_feasible_exact_impossible':int((np.isfinite(be)&(be<=1)&~feasible).sum()),'max_abs_root_diff_pp':100*np.max(abs(be[both]-exact[both])) if both.any() else np.nan,'max_exact_root_residual_chf':np.max(abs(residual[root])) if root.any() else np.nan,'max_chance_diff_pp':100*np.nanmax(abs(chance-newchance)),'top50_jaccard':len(oldtop&newtop)/len(oldtop|newtop) if oldtop|newtop else np.nan})
            keep=changed|(np.isfinite(be)&(be<=1)&~feasible)
            if keep.any(): details.append(pd.DataFrame({'charger':ch,'scenario':name,'cell_id':ids[keep],'analytic_BE':be[keep],'exact_BE':exact[keep],'analytic_chance':chance[keep],'exact_chance':newchance[keep],'analytic_gap':gap[keep],'exact_gap':newgap[keep]}))
        d=self.table('04_exact_break_even_impact',rows)
        self.table('04_exact_break_even_affected_cells',pd.concat(details,ignore_index=True) if details else pd.DataFrame(columns=['charger','scenario','cell_id','analytic_BE','exact_BE','analytic_chance','exact_chance','analytic_gap','exact_gap']))
        base=d[d.scenario.eq('Base')]; n=int(d.changed_classification.sum()); bad=bool((d.max_exact_root_residual_chf>1).any())
        self.note('04','Exact break-even decision impact','ISSUE' if n or bad else 'EVALUATED',f'{int(base.changed_classification.sum())} base and {n} total scenario classification changes; {int(d.analytic_feasible_exact_impossible.sum())} analytically feasible but numerically impossible cases.','Exact root is conditional on the same business-case assumptions, using monotonic NPV with current nonnegative costs and bounded occupancy. No production formulas changed. Chance model is empirical, not a validated probability of financial success.','Quantifies whether the analytic shortcut changes actual screening decisions; prioritise fixing consequential discrepancies.')

    def competition(self):
        import competition_effect as ce, plan
        h=self.data/'bfe_history'; l=self.data/'bfe_locations'
        paths=[h/'point_month.parquet',h/'months.csv',l/'evse_locations.parquet',l/'sites.parquet']
        missing=[str(p.relative_to(self.root)) for p in paths if not p.is_file()]
        if missing: raise Unavailable(f'Missing competition inputs: {missing}')
        good=ce.clean_months(pd.read_csv(paths[1])); pm=read(paths[0]); evse=read(paths[2]); sites=read(paths[3]); um=ce.unit_month(pm,evse,good); ev=ce.events(sites,evse,pm)
        checks={'main':{},'later_controls':{'controls':'later'},'placebo':{'shift':ce.WINDOW+1}}
        results=[]
        for name,kw in checks.items():
            print('Competition study: '+name,flush=True)
            d=ce.summarise({k:ce.study(um,ev,sites,k,**kw) for k in ('DC','AC')})
            if not d.empty: results.append(d.assign(check=name))
        if not results: raise Unavailable('No eligible historical competition groups')
        d=pd.concat(results,ignore_index=True); d['app_assumed_loss']=d.kind.map(plan.LOSS); self.competition_summary=self.table('04_competition_effect_recomputed',d)
        q=d[d.km_from.eq(0)&d.km_to.eq(plan.RADIUS_KM)]
        self.note('04','Historical competition estimates','PARTIAL','; '.join(f'{r.kind}/{r.check}: {r.effect:+.1%} (10–90% bootstrap {r.low:+.1%} to {r.high:+.1%})' for r in q.itertuples()) or 'No groups for app radius.','Reuses retrospective difference-in-differences-like design and placebo/later controls; event selection, local trends, correlated units and observational confounding remain. Bootstrap range is not causal proof.','Assess plausibility of fixed AC/DC loss parameters and stress-test joint deployments.')

    def plan_inputs(self):
        if self.base is None or not self.snapshot_ok: raise Unavailable('Financial snapshot unavailable')
        if self._plan_sites is None:
            import plan, sklearn
            from live_model import LiveModel
            folder=self.data/'app'/'live'; meta=json.loads((folder/'model.json').read_text(encoding='utf-8'))
            if meta.get('sklearn')!=sklearn.__version__ or meta.get('model_version')!=app_model()[0]: raise Unavailable('Live bundle incompatible; canonical candidate sites unverified')
            model=LiveModel.load(folder)
            sites=model.cell_sites(self.cells[['cell_id','x_center','y_center']])
            self._plan_sites=plan.Cells.from_sites(sites.E.to_numpy(),sites.N.to_numpy())
        return self._plan_sites

    def occ_price(self,ch):
        occ=self.pred[self.pred.charger.eq(ch)].set_index('cell_id').reindex(self.cells.cell_id).pred_occupancy.to_numpy(float)
        return occ,self.prices.price[ch]

    def funding_score(self,ch,share,price):
        import coverage
        bc=self.bc; gross=float(bc.evaluate(0.,ch)['capex_chf'])+float(bc.DEFAULTS[ch].get('grant_chf',0.)); allowed=share*gross
        def score(occ,idx):
            occ=np.asarray(occ,float); res=bc.evaluate(occ,ch,energy_price_chf_kwh=price[idx]); chance=self.chance.chance(ch,occ,res['break_even_occupancy'])
            reach=self.chance.reachable(ch,occ,MIN_CHANCE)
            # Production uses the raw reachable value; out-of-range values are an audit issue, not silently repaired.
            if np.any(~np.isfinite(reach)|(reach<0)|(reach>1)): raise Unavailable('Production reachable occupancy outside [0,1]; funding calculation cannot be evaluated without changing rule')
            npv_q=bc.evaluate(reach,ch,energy_price_chf_kwh=price[idx])['npv_chf']
            gap=np.where(chance>=MIN_CHANCE-1e-9,0.,np.maximum(0.,-npv_q))
            return coverage.stages(gap,allowed),gap,np.asarray(res['npv_chf']),chance
        return score,gross,allowed

    def funding_audit(self):
        if self.base is None: raise Unavailable('Financial snapshot unavailable')
        import coverage
        rows=[]; detail=[]
        for ch in coverage.SOLUTIONS:
            occ,price=self.occ_price(ch); idx=np.arange(len(occ)); reach=self.chance.reachable(ch,occ,MIN_CHANCE)
            valid=np.isfinite(reach)&(reach>=0)&(reach<=1)
            if not valid.all():
                rows.append({'charger':ch,'contribution_share':np.nan,'invalid_reachable':int((~valid).sum()),'n':len(occ)})
            if not valid.any(): continue
            i=idx[valid]; r=reach[valid]; o=occ[valid]
            gross=float(self.bc.evaluate(0.,ch)['capex_chf'])+float(self.bc.DEFAULTS[ch].get('grant_chf',0.))
            existing=float(self.bc.DEFAULTS[ch].get('grant_chf',0.)); net=gross-existing
            # A one-off grant is capped by gross CAPEX in evaluate(); OPEX losses cannot be covered by grant alone.
            npv_q=np.asarray(self.bc.evaluate(r,ch,energy_price_chf_kwh=price[i])['npv_chf']); exact_gap=np.maximum(0.,-npv_q)
            # Independent verification: NPV at quantile after allowed reduction in net CAPEX.
            after=npv_q+np.minimum(exact_gap,max(net,0.))
            for share in (0.,coverage.MAX_CONTRIBUTION/2,coverage.MAX_CONTRIBUTION):
                score,_,allowed=self.funding_score(ch,share,price); stage,gap,npv,chance=score(o,i)
                expected=np.where(exact_gap<=.5,0,np.where(exact_gap<=allowed+.5,1,2))
                mismatch=stage!=expected; impossible=after < -.5
                rows.append({'charger':ch,'contribution_share':share,'allowed_chf':allowed,'n':len(i),'invalid_reachable':0,'self':int((stage==0).sum()),'contribution':int((stage==1).sum()),'support':int((stage==2).sum()),'stage_mismatch_vs_exact_npv':int(mismatch.sum()),'grant_cannot_close_gap':int(impossible.sum()),'self_with_negative_quantile_npv':int(((stage==0)&(npv_q<-.5)).sum()),'contribution_sum_chf':float(gap[stage==1].sum())})
                if share==coverage.MAX_CONTRIBUTION:
                    detail.append(pd.DataFrame({'cell_id':self.cells.cell_id.iloc[i].to_numpy(),'charger':ch,'stage':stage,'app_gap_chf':gap,'quantile_npv_chf':npv_q,'exact_gap_chf':exact_gap,'after_max_capex_grant_npv_chf':after,'stage_mismatch':mismatch}))
        d=self.table('04_funding_stage_audit',rows)
        if detail: self.table('04_funding_stage_cells',pd.concat(detail,ignore_index=True))
        mism=int(d.get('stage_mismatch_vs_exact_npv',pd.Series(dtype=float)).sum()); invalid=int(d.invalid_reachable.sum()); impossible=int(d[d.contribution_share.eq(coverage.MAX_CONTRIBUTION)].get('grant_cannot_close_gap',pd.Series(dtype=float)).sum())
        self.note('04','Funding stages and grant adequacy','ISSUE' if mism or invalid else 'EVALUATED',f'{mism} stage discrepancies across tested contribution shares vs NPV-based classification; {invalid} invalid reachable occupancies; {impossible} cell/type combinations cannot close the quantile NPV deficit even with full remaining CAPEX grant.','Funding stages are a hypothetical one-off grant heuristic, not actual public programmes. Sum across overlapping candidates is not a funding budget. NPV quantile check uses same model and CHF 0.5 stage tolerance; empirical reachable/chance inverse may be approximate.','Distinguish self-financing projects, contribution requirements and continuing operating support.')

    def joint_plans(self):
        import plan
        cells=self.plan_inputs(); rows=[]; details=[]
        for ch in CHARGERS:
            occ,price=self.occ_price(ch); loss0=plan.LOSS[plan.kind(ch)]
            def score(o,idx):
                r=self.bc.evaluate(o,ch,energy_price_chf_kwh=price[idx]); return np.asarray(r['npv_chf']),self.chance.chance(ch,o,r['break_even_occupancy'])
            for loss,spacing in ((0.,0.),(loss0,0.),(min(2*loss0,1.),0.),(loss0,plan.RADIUS_KM+1e-6)):
                out=plan.plan(5,np.ones(len(occ),bool),occ,cells,score,loss,MIN_CHANCE,spacing)
                for method in ('picks','ranking_top'):
                    picks=out[method]; idx=[p['index'] for p in picks]; violations=0
                    for p in picks:
                        i=p['index']; neigh=sum(j!=i and cells.km(i)[j]<=plan.RADIUS_KM+1e-9 for j in idx)
                        expected=occ[i]*(1-loss)**neigh; check_npv,check_chance=score(np.array([expected]),np.array([i])); ok=np.isclose(expected,p['occupancy'],atol=1e-10) and np.isclose(check_npv[0],p['npv'],atol=.01) and np.isclose(check_chance[0],p['chance'],atol=1e-10)
                        violations+=not ok
                        details.append({'charger':ch,'loss':loss,'spacing_km':spacing,'method':method,'cell_id':self.cells.cell_id.iloc[i],**{k:v for k,v in p.items() if k!='index'},'independent_check':ok})
                    rows.append({'charger':ch,'loss':loss,'spacing_km':spacing,'method':method,'selected':len(idx),'duplicate_indices':len(idx)-len(set(idx)),'spacing_violations':sum(cells.km(i)[j]<spacing-1e-9 for k,i in enumerate(idx) for j in idx[k+1:]) if method=='picks' else 0,'recalculation_violations':violations,'final_below_chance':sum(p['chance']<MIN_CHANCE-1e-9 for p in picks),'npv_alone_sum':sum(p['npv_alone'] for p in picks),'npv_joint_sum':sum(p['npv'] for p in picks)})
        d=self.table('05_joint_plan_sensitivity',rows); self.table('05_joint_plan_sites',details)
        bad=int(d.recalculation_violations.sum()+d.duplicate_indices.sum()+d.spacing_violations.sum()); below=int(d[d.method.eq('picks')].final_below_chance.sum())
        self.note('05','Joint investment planning','ISSUE' if bad or below else 'EVALUATED',f'{len(d)} strategy/scenario combinations; {bad} recalculation/duplicate/spacing violations; {below} greedy picks below the minimum chance after the entire portfolio is built.','Five-site illustrative plans per charger type; greedy search not globally optimal. Loss is a heuristic derived from historical competition; scenarios not probability-weighted. Ranking comparator ignores spacing by design.','Compare joint vs standalone NPVs and check final viability, not only viability at selection time.')

    def coverage_inputs(self):
        if self._coverage is None:
            import coverage
            sites=self.plan_inputs(); pts=read(self.data/'app'/'charging_points.parquet')
            self._coverage=coverage.load(self.data,self.cells,pts,sites.E,sites.N,mock=False)
        if not self._coverage.available: raise Unavailable(self._coverage.reason)
        return self._coverage

    def coverage_audit(self):
        import coverage
        cov=self.coverage_inputs(); rows=[]; checks=[]; mapped=cov.cell>=0
        for measure,ev in cov.ev.items():
            checks.append({'check':measure+'_invalid_weights','violations':int((~np.isfinite(ev)|(ev<0)).sum())})
        checks.append({'check':'lower_bound_above_upper','violations':int((cov.ev['no_home_work']>cov.ev['no_home']+1e-8).sum())})
        for measure,ev in cov.ev.items():
            previous=np.inf
            for radius in sorted(coverage.RADII_M):
                w=cov.weights(measure,radius); total=float(ev[mapped].sum()); unserved=float(w.sum())
                checks.append({'check':f'{measure}_{radius}_monotonic_unserved','violations':int(unserved>previous+1e-6)})
                checks.append({'check':f'{measure}_{radius}_cell_total','violations':int(not np.isclose(cov.per_cell(w).sum(),unserved,rtol=1e-9,atol=1e-6))}); previous=unserved
                for ch in coverage.SOLUTIONS:
                    reach=coverage.reach_m(ch,radius); gain=cov.gains(measure,radius,reach)
                    # Independent direct distance sum at a deterministic sample of cells plus highest-gain candidate.
                    sample=np.unique(np.r_[np.random.default_rng(SEED).choice(cov.n_cells,min(20,cov.n_cells),replace=False),np.argmax(gain)])
                    errs=[]
                    for i in sample:
                        direct=w[np.hypot(cov.E-cov.site_E[i],cov.N-cov.site_N[i])<=reach].sum(); errs.append(abs(direct-gain[i]))
                    checks.append({'check':f'{measure}_{radius}_{ch}_gain','violations':int(np.sum(np.asarray(errs)>1e-5)+np.sum((gain< -1e-5)|(gain>unserved+1e-5)))})
                    rows.append({'measure':measure,'radius_m':radius,'charger':ch,'reach_m':reach,'mapped_ev_total':total,'unmapped_ev_weight':float(ev[~mapped].sum()),'potentially_unserved':unserved,'served_share':1-unserved/total if total else np.nan,'candidate_cells_with_min_gain':int((gain>=coverage.MIN_UNSERVED).sum()),'max_gain':float(np.max(gain)),'max_sample_gain_difference':max(errs)})
        d=self.table('05_coverage_sensitivity',rows); c=self.table('05_coverage_checks',checks); bad=int(c.violations.sum())
        fig,ax=plt.subplots(figsize=(8,4)); q=d[d.charger.eq(coverage.SOLUTIONS[0])]
        for measure,g in q.groupby('measure'): ax.plot(g.radius_m,g.potentially_unserved,'o-',label=measure)
        ax.set(xlabel='Walking radius (m)',ylabel='Estimated potentially unserved EVs',title='Coverage sensitivity to access definition'); ax.legend(); self.plot('05_coverage_radius_sensitivity',fig)
        self.note('05','Coverage product sensitivity','ISSUE' if bad else 'EVALUATED',f'{len(d)} measure/radius/technology cases; {bad} numerical or logical violations; mapped and excluded EV weights disclosed.','EVs are modelled hectare weights, not observed underserved drivers. Euclidean distance, public AC inventory and assumed hub reach do not measure travel access or demand; individual gains overlap.','Evaluate coverage separately from profitability and vary walking-distance and home/work-access assumptions.')

    def coverage_plans(self):
        import coverage,plan
        cov=self.coverage_inputs(); rows=[]; detail=[]; radius=coverage.DEFAULT_RADIUS_M; measure=coverage.DEFAULT_MEASURE
        w=cov.weights(measure,radius); before=float(w.sum())
        for ch in coverage.SOLUTIONS:
            occ,price=self.occ_price(ch); reach=coverage.reach_m(ch,radius); loss0=plan.LOSS[plan.kind(ch)]
            for share,loss in ((0.,loss0),(coverage.MAX_CONTRIBUTION/2,loss0),(coverage.MAX_CONTRIBUTION,loss0),(coverage.MAX_CONTRIBUTION,0.),(coverage.MAX_CONTRIBUTION,min(2*loss0,1.))):
                score,_,allowed=self.funding_score(ch,share,price)
                try: out=coverage.plan(cov,10,measure,radius,reach,np.ones(len(occ),bool),occ,score,loss)
                except Unavailable as e:
                    rows.append({'charger':ch,'contribution_share':share,'loss':loss,'error':str(e)}); continue
                picks=out['picks']; idx=[p['index'] for p in picks]; served=np.zeros(len(w),bool); bad=0
                for p in picks:
                    i=p['index']; inside=np.hypot(cov.E-cov.site_E[i],cov.N-cov.site_N[i])<=reach
                    expected_gain=float(w[inside&~served].sum()); served|=inside
                    near=sum(j!=i and np.hypot(cov.site_E[i]-cov.site_E[j],cov.site_N[i]-cov.site_N[j])/1000<=plan.RADIUS_KM+1e-9 for j in idx)
                    final_occ=occ[i]*(1-loss)**near; s,g,v,c=score(np.array([final_occ]),np.array([i])); ok=(abs(expected_gain-p['newly_served'])<=1e-5 and p['stage']==s[0] and np.isclose(g[0],p['gap'],atol=.01) and np.isclose(v[0],p['npv'],atol=.01) and np.isclose(c[0],p['chance'],atol=1e-10))
                    bad+=not ok; detail.append({'charger':ch,'contribution_share':share,'loss':loss,'cell_id':self.cells.cell_id.iloc[i],**{k:v for k,v in p.items() if k!='index'},'independent_gain':expected_gain,'independent_check':ok})
                union=float(w[served].sum()); reported=out['unserved_before']-out['unserved_after']; bad+=int(not np.isclose(union,reported,atol=1e-5,rtol=0))+len(idx)-len(set(idx))
                rows.append({'charger':ch,'contribution_share':share,'loss':loss,'allowed_chf':allowed,'sites':len(idx),'unserved_before':before,'unique_newly_served':union,'reported_newly_served':reported,'remaining_unserved':before-union,'self':sum(p['stage']==0 for p in picks),'contribution':sum(p['stage']==1 for p in picks),'support':sum(p['stage']==2 for p in picks),'contribution_chf':sum(p['gap'] for p in picks if p['stage']==1),'support_gap_chf':sum(p['gap'] for p in picks if p['stage']==2),'violations':bad})
        d=self.table('05_coverage_plan_sensitivity',rows); self.table('05_coverage_plan_sites',detail)
        errors=int(d['error'].notna().sum()) if 'error' in d else 0; bad=int(d.get('violations',pd.Series(dtype=float)).sum())
        self.note('05','Coverage portfolio and funding sensitivity','ISSUE' if bad else ('PARTIAL' if errors else 'EVALUATED'),f'{len(d)-errors}/{len(d)} plan cases completed; {bad} union/gain/final-financial recalculation violations.','Ten-site greedy plans at default walking radius and access measure; no global optimisation, actual grant programme or observed coverage impact. Unique hectare weights are not unique observed drivers.','Compare coverage delivered and funding required across technologies, grant allowances and competition assumptions.')

    def finish(self):
        self.note('02','Strict historical as-of validation','NOT EVALUATED','Historical opening proxies and present-day non-competition features do not reconstruct the original information set; training targets may postdate openings.','Cannot establish a strictly prospective historical backtest.','Treat historical results as a site-held-out retrospective proxy, not causal or prospective proof.')
        self.note('04','Realised financial ground truth','NOT EVALUATED','Operator realised cashflows, metered energy and costs not available.','No independent validation of NPV or long-term financial assumptions.','Use economic screening, not guaranteed return estimates.')
        self.note('05','Prospective impact and feasibility','NOT EVALUATED','No prospective deployments, causal comparison, or validated construction/grid constraints.','Counterfactual demand, cannibalisation, local feasibility and realised investment outcome remain unknown.','Shortlist sites for a pilot and engineering / commercial due diligence.')
        self.table('evaluation_coverage',self.entries)
        stage_names={'01':'Data & Features','02':'Predictive Model','03':'Prediction Uncertainty','04':'Business Case','05':'Management Decision'}
        questions={'01':'Are the input data valid and representative?','02':'How accurate and transferable are point predictions?','03':'Are uncertainty estimates calibrated and useful?','04':'Are economic results internally consistent and robust?','05':'Do predictions support robust investment screening?'}
        s=pd.DataFrame(self.entries); summary=pd.crosstab(s.stage,s.status).reindex(index=stage_names,columns=['EVALUATED','PARTIAL','ISSUE','NOT EVALUATED','ERROR'],fill_value=0)
        fig,ax=plt.subplots(figsize=(10,4.5)); summary.rename(index=stage_names).plot.barh(stacked=True,ax=ax,color=['#367c65','#d8a54a','#b75b50','#bfc5cd','#6a465f']); ax.invert_yaxis(); ax.set(xlabel='Number of evaluation checks (not a quality score)',title='Critical evaluation coverage across the decision pipeline'); ax.legend(loc='upper center',bbox_to_anchor=(.5,-.22),ncol=3,fontsize=8); self.plot('00_evaluation_coverage',fig)
        lines=['# Critical Evaluation — EV Charging Network','',f'Run: {datetime.now(timezone.utc).isoformat()}','',f'App metadata: `{json.dumps(self.meta)}`','', 'Scope: deployed app snapshot (model version in the app metadata above); optional local pipeline evidence. Method sources: scripts/model_v2.py, scripts/predict_v2.py, scripts/business_case.py, app/backend/gaps.py, app/backend/energy.py and docs/model_v2.md. The snapshot is deliberately selected instead of mixing potentially different local full exports. Optional OOF and training files are not version-hash verified; missing features and OOF may be reconstructed for evaluation only. Preserves the original five-stage cell/type tests and adds retrospective opening/competition checks, exact-root comparisons, coverage/funding and portfolio tests. New tests use the coherent app snapshot where possible, not the local HTTP server. Default chance threshold: ' + f'{MIN_CHANCE:.0%}' + '. Status EVALUATED means tested, not passed; PARTIAL means proxy or incomplete evidence; ISSUE means a detected inconsistency; NOT EVALUATED means evidence unavailable; ERROR means execution failed. No production files changed.','', '![Evaluation coverage](00_evaluation_coverage.png)','']
        for stage,name in stage_names.items():
            lines += [f'## Stage {stage} — {name}',questions[stage],'']
            for e in self.entries:
                if e['stage']!=stage: continue
                lines += [f"### {e['test']} — {e['status']}",f"**Finding:** {e['finding']}",f"**Remaining limitation:** {e['remaining_limitation']}",f"**Business implication:** {e['business_implication']}",'']
        lines += ['## Evidence files','']+[f'- [{x}]({x})' for x in self.artifacts]
        lines += ['','## Interpretation','This is a screening evaluation, not causal evidence of incremental demand, nor a validation of realised cashflows. Scenario shares and prediction coverage are not guarantees. For deployment: collect prospective measured occupancy and cashflows, verify historical information cutoffs, audit full geographic folds, and review land/grid capacity before investment.']
        (self.out/'REPORT.md').write_text('\n'.join(lines),encoding='utf-8'); (self.out/'errors.log').write_text('\n\n'.join(self.log),encoding='utf-8')
        print('\nREPORT:',self.out/'REPORT.md',flush=True)

def main():
    global MIN_CHANCE, CHANCE_OPTIONS
    ap=argparse.ArgumentParser(description=__doc__); ap.add_argument('--root',type=Path,default=ROOT); ap.add_argument('--output',type=Path); ap.add_argument('--skip-refit',action='store_true',help='Skip independent model/interval refit'); args=ap.parse_args(); root=args.root.resolve()
    if not (root/'scripts'/'business_case.py').is_file() or not (root/'app'/'backend'/'gaps.py').is_file(): ap.error('Place script in repository scripts/ or pass --root to the current repo')
    sys.path.insert(0,str(root/'scripts')); sys.path.insert(0,str(root/'app'/'backend'))
    out=args.output.resolve() if args.output else root/'evaluation'/'critical_evaluation'/datetime.now().strftime('%Y%m%d_%H%M%S_%f')
    MIN_CHANCE,CHANCE_OPTIONS=app_thresholds(root)
    audit=Audit(root,out,args.skip_refit)
    print(f'Production default break-even chance: {MIN_CHANCE:.0%}',flush=True)
    tasks=[('01','Snapshot integrity',audit.load_snapshot,'No valid real app snapshot verified.','Do not trust unverified snapshot.'),('01','Training selection',audit.data_quality,'Full training table missing or unreadable.','Selection bias not quantified.'),('01','Distribution shift',audit.shift,'Full training/candidate features unavailable.','Transfer risk remains unknown.'),('01','Infrastructure coverage proxy',audit.proxy_shift,'No valid cell data.','Cannot compare served/underserved cells.'),('02','OOF provenance',audit.load_errors,'No usable exported errors.','Accuracy cannot be established.'),('02','Point accuracy',audit.error_analysis,'OOF errors unavailable.','Model accuracy unverified.'),('02','Spatial validation',audit.spatial,'Full OOF fold data unavailable.','Cannot independently reproduce spatial metrics.'),('02','Later-period proxy',audit.temporal,'No linked later observations.','Temporal robustness unverified.'),('02','Live version',audit.live_version,'Metadata not verified.','Live availability unverified.'),('02','Local backend data source consistency',audit.local_source_consistency,'Source selection not verified.','Possible mixed model versions.'),('02','Live prediction vs app snapshot',audit.live_snapshot_consistency,'Live inference unavailable or not comparable.','Map/live consistency unverified.'),('03','Deployed interval width',audit.band_snapshot,'Missing prediction bounds.','Uncertainty width unverified.'),('03','Independent interval validation',audit.independent_holdout,'Separate train/calibration/test evidence unavailable.','Nominal coverage cannot be independently validated.'),('04','Network scenarios',audit.financial,'Current financial or error inputs unavailable.','Economic robustness unverified.'),('04','Gap rule and distance',audit.distance_sensitivity,'Charging point coordinates or base results unavailable.','Distance sensitivity unverified.'),('04','Existing Monte Carlo crash test',audit.monte_carlo,'Crash test inputs unavailable.','Multi-parameter simulated risk unverified.'),('05','Decision evaluation',audit.decisions,'Usable prediction errors absent.','Decision accuracy unverified.'),('05','Ranking stability',audit.stability,'Network scenario results unavailable.','Cannot assess ranking robustness.')]
    extra=[
        ('01','Version provenance',audit.provenance,'Inputs could not be fingerprinted.','Version consistency unverified.'),
        ('02','OOF comparison',audit.oof_comparison,'Reconstructed and exported OOF not both available.','Exact replication unverified.'),
        ('02','Historical opening proxy',audit.historical,'Historical inputs or refit unavailable.','New-site performance remains unverified.'),
        ('03','Regional interval calibration',audit.regional_intervals,'Independent holdout unavailable.','Regional risk unverified.'),
        ('04','Exact break-even impact',audit.exact_impact,'Financial scenario inputs unavailable.','Materiality of root approximation unknown.'),
        ('04','Historical competition estimates',audit.competition,'Historical event data unavailable.','Competition assumptions remain uncertain.'),
        ('04','Funding stages',audit.funding_audit,'Snapshot financial inputs unavailable.','Contribution requirements unverified.'),
        ('05','Joint investment planning',audit.joint_plans,'Planner inputs unavailable.','Portfolio risk unverified.'),
        ('05','Coverage sensitivity',audit.coverage_audit,'Coverage bundle unavailable.','Coverage opportunity unverified.'),
        ('05','Coverage planning',audit.coverage_plans,'Coverage and financial inputs unavailable.','Coverage plan reliability unverified.')]
    for stage in ('01','02','03','04','05'):
        for st,name,fn,lim,imp in tasks+extra:
            if st==stage: audit.run(st,name,fn,lim,imp)
    audit.finish()

if __name__=='__main__': main()
