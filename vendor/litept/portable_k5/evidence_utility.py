"""Source-balanced, one-epoch-lagged calibration for single-frame D.

The reference is a NEW, scene-balanced shadow estimator, not an exact deletion
from the original point-weighted EMA. It excludes direct mixed-cloud source
folds. Shared encoder/BatchNorm dependencies are NOT removed by this operation.
All learned decisions are train-only, detached and committed after optimizer
success. CE gain alone is insufficient: its sign must agree with the relative
feature-gradient alignment to the actual main segmentation loss.
"""
from __future__ import annotations
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
import torch.distributed as dist


def prototype_loss_gradient(h, prototypes, tau):
    """Unreduced CE and d(CE)/dh for fixed unit prototypes and normalized h.

    Caller supplies labels separately through pair_scores. No parameter/backbone
    gradient is evaluated here; this is an analytic local feature derivative.
    """
    norm = h.float().norm(dim=-1, keepdim=True)
    if (norm < 1e-8).any() or not torch.isfinite(norm).all():
        raise ValueError('Invalid query feature norm')
    z = h.float() / norm
    scores = torch.einsum('nd,ncd->nc', z, prototypes.float()) / tau
    return z, norm, scores


@torch.no_grad()
def paired_scores(h, labels, main_grad, global_proto, range_proto, tau=0.1):
    z, norm, sg = prototype_loss_gradient(h, global_proto, tau)
    _, _, sr = prototype_loss_gradient(h, range_proto, tau)
    targets = F.one_hot(labels.long(), sg.shape[1]).float()
    def grad(scores, proto):
        gz = torch.einsum('nc,ncd->nd', scores.softmax(-1) - targets, proto.float()) / tau
        return (gz - z * (z * gz).sum(-1, keepdim=True)) / norm
    gg, gr = grad(sg, global_proto), grad(sr, range_proto)
    gm = main_grad.detach().float()
    lengths = torch.stack((gm.norm(dim=-1), gg.norm(dim=-1), gr.norm(dim=-1)), -1)
    valid = (lengths > 1e-12).all(-1)
    alignment = F.cosine_similarity(gm, gr, dim=-1, eps=1e-12) - F.cosine_similarity(gm, gg, dim=-1, eps=1e-12)
    gain = F.cross_entropy(sg, labels, reduction='none') - F.cross_entropy(sr, labels, reduction='none')
    if not torch.isfinite(gain).all() or not torch.isfinite(alignment).all():
        raise FloatingPointError('Nonfinite utility measurement')
    return gain, alignment, valid


def gather_payload(payload):
    if not dist.is_available() or not dist.is_initialized():
        return [payload]
    rows = [None] * dist.get_world_size()
    dist.all_gather_object(rows, payload)
    return rows


class EvidenceUtility(nn.Module):
    def __init__(self, num_scenes=700, classes=16, channels=72, anchors=(10,20,30,50,70),
                 bandwidth=5., folds=5, fold_seed=16864359, min_scenes=10,
                 reference_min_scenes=2, risk_temperature=.2, max_logit_shift=1.5,
                 standard_error_multiplier=1., basis_support_floor=.05,
                 max_records=65536, q0=2/3, adaptive=True, gradient_check=True):
        super().__init__()
        if not 2 <= folds <= 8 or num_scenes < folds or classes < 2 or channels < 1:
            raise ValueError('Invalid calibration dimensions')
        if min_scenes < 2 or reference_min_scenes < 1 or risk_temperature <= 0 or max_logit_shift <= 0:
            raise ValueError('Invalid calibration thresholds')
        if not 0 < q0 < 1 or not 0 < basis_support_floor < 1 or max_records < 1 or standard_error_multiplier < 0:
            raise ValueError('Invalid calibration policy')
        self.S, self.C, self.D, self.K, self.F = num_scenes, classes, channels, len(anchors), folds
        self.min_scenes, self.reference_min_scenes = min_scenes, reference_min_scenes
        self.temperature, self.max_shift = risk_temperature, max_logit_shift
        self.se_multiplier, self.basis_floor, self.max_records = standard_error_multiplier, basis_support_floor, max_records
        self.adaptive, self.gradient_check, self.q0 = bool(adaptive), bool(gradient_check), float(q0)
        self.bandwidth = float(bandwidth)
        if not math.isfinite(self.bandwidth) or self.bandwidth <= 0 or len(anchors)<1 or any(not math.isfinite(a) for a in anchors):
            raise ValueError('Positive finite bandwidth and finite anchors required')
        self.register_buffer('anchors', torch.tensor(anchors, dtype=torch.float32))
        # Dedicated generator: source folds must not perturb model/augmentation RNG.
        order = np.random.default_rng(fold_seed).permutation(num_scenes)
        mapping = np.empty(num_scenes, np.int64); mapping[order] = np.arange(num_scenes) % folds
        self.register_buffer('scene_folds', torch.from_numpy(mapping))
        masks = 1 << folds
        self.register_buffer('reference_global', torch.zeros(masks, classes, channels))
        self.register_buffer('reference_conditional', torch.zeros(masks, classes, self.K, channels))
        self.register_buffer('reference_global_count', torch.zeros(masks, classes, dtype=torch.int64))
        self.register_buffer('reference_conditional_count', torch.zeros(masks, classes, self.K, dtype=torch.int64))
        for name in ('risk_mean','alignment_mean','risk_se','alignment_se'):
            self.register_buffer(name, torch.zeros(classes, self.K))
        self.register_buffer('source_scenes', torch.zeros(classes, self.K, dtype=torch.int64))
        self.register_buffer('q', torch.full((classes, self.K), self.q0))
        self.register_buffer('candidate_q', torch.full((classes, self.K), self.q0))
        self.register_buffer('reference_epoch', torch.tensor(0, dtype=torch.int64))
        self.register_buffer('calibration_epoch', torch.tensor(0, dtype=torch.int64))
        self.register_buffer('last_record_count', torch.tensor(0, dtype=torch.int64))
        self.register_buffer('last_valid_record_count', torch.tensor(0, dtype=torch.int64))
        self._records = {}

    def empty(self):
        return not self._records

    def basis(self, r):
        return torch.softmax(-.5 * ((r.float().reshape(-1,1) - self.anchors) / self.bandwidth).square(), -1)

    @torch.no_grad()
    def context_masks(self, scene, offset):
        scene = scene.long().reshape(-1)
        if scene.numel() and ((scene < 0).any() or (scene >= self.S).any()):
            raise ValueError('Calibration only accepts Train scene IDs')
        ends = offset.detach().cpu().long().tolist()
        if not ends or ends[-1] != len(scene) or any(b <= a for a,b in zip([0]+ends,ends)):
            raise ValueError('Invalid single-frame sample offsets')
        result = torch.empty_like(scene)
        start = 0
        for end in ends:
            owners = scene[start:end].unique()
            if len(owners) > 2:
                raise ValueError('Unexpected additional cloud mixing; context contract is at most two sources')
            mask = 0
            for fold in self.scene_folds[owners].unique().detach().cpu().tolist():
                mask |= 1 << fold
            result[start:end] = mask
            start = end
        return result

    @torch.no_grad()
    def weights(self, labels, ranges):
        if (labels < 0).any() or (labels >= self.C).any():
            raise ValueError('Invalid supervised query labels')
        if not self.adaptive:
            return ranges.new_full((len(labels),), self.q0, dtype=torch.float32)
        return (self.q[labels.long()] * self.basis(ranges)).sum(-1).detach()

    @torch.no_grad()
    def measure(self, h, labels, ranges, masks, main_grad, tau):
        n = len(labels)
        gain = h.new_zeros(n, dtype=torch.float32); alignment = gain.clone()
        valid = torch.zeros(n, dtype=torch.bool, device=h.device)
        if int(self.reference_epoch) == 0:
            return gain, alignment, valid
        gradient_finite=torch.isfinite(main_grad).all(-1)
        for mask in masks.unique().tolist():
            ids = torch.nonzero((masks == mask)&gradient_finite, as_tuple=False).flatten()
            if not len(ids): continue
            # Never drop competitors to make a held-source score look better.
            if not bool((self.reference_global_count[mask] >= self.reference_min_scenes).all()):
                continue
            gm = self.reference_global[mask]
            if (gm.norm(dim=-1) < 1e-6).any():
                continue
            gp = F.normalize(gm, dim=-1)
            cm = self.reference_conditional[mask]
            good = self.reference_conditional_count[mask] >= self.reference_min_scenes
            cm = torch.where(good[...,None], cm, gm[:,None,:])
            direction = gm[None] + torch.einsum('nk,ckd->ncd', self.basis(ranges[ids]), cm - gm[:,None,:])
            rp = F.normalize(direction, dim=-1, eps=1e-8)
            rp = torch.where((direction.norm(dim=-1) > 1e-6)[...,None], rp, gp[None])
            u,a,v = paired_scores(h[ids], labels[ids], main_grad[ids], gp.expand(len(ids),-1,-1), rp, tau)
            gain[ids], alignment[ids], valid[ids] = u,a,v
        return gain, alignment, valid

    def add_payloads(self, payloads, step):
        """Deduplicate globally within the successful update; refresh repeated IDs.

        A key is (original frame, original point, mixed-context fold mask).
        Later visits replace the old feature snapshot, not independent evidence.
        Different contexts of one UID share one unit of source weight below.
        """
        rows = [p for p in payloads if p is not None and len(p['label'])]
        if not rows:
            return
        expected={'z','label','range','scene','frame','point','mask','gain','alignment','valid'}
        for row in rows:
            if set(row)!=expected or any(not isinstance(v,np.ndarray) for v in row.values()):
                raise ValueError('Calibration payload schema changed')
            if any(not np.issubdtype(row[k].dtype,np.integer) for k in ('label','scene','frame','point','mask')):
                raise ValueError('Source identities must be integral')
        data = {k: np.concatenate([p[k] for p in rows], axis=0) for k in rows[0]}
        size = len(data['label'])
        if any(len(v) != size for v in data.values()) or data['z'].shape != (size,self.D):
            raise ValueError('Misaligned calibration payload')
        if any(not np.isfinite(v).all() for v in data.values()):
            raise FloatingPointError('Nonfinite calibration payload')
        keys = np.stack((data['frame'],data['point'],data['mask']),-1).astype(np.int64)
        unique, inv, counts = np.unique(keys,axis=0,return_inverse=True,return_counts=True)
        fold_map = self.scene_folds.detach().cpu().numpy()
        for i, key in enumerate(unique):
            ids = np.flatnonzero(inv == i); first = ids[0]
            y,s = int(data['label'][first]),int(data['scene'][first])
            r = float(data['range'][first]); mask = int(key[2])
            if not 0 <= y < self.C or not 0 <= s < self.S or min(int(key[0]),int(key[1])) < 0:
                raise ValueError('Invalid source identity/label')
            if not 0 < mask < (1 << self.F) or mask.bit_count()>2 or not mask & (1 << int(fold_map[s])):
                raise ValueError('Context mask does not include the original source')
            if r<0: raise ValueError('Physical range must be nonnegative')
            if np.any(data['label'][ids] != y) or np.any(data['scene'][ids] != s) or np.max(np.abs(data['range'][ids]-r)) > 1e-3:
                raise ValueError('Copies disagree on original physical metadata')
            good = ids[data['valid'][ids].astype(bool)]
            value = dict(scene=s,label=y,range=r,z=data['z'][ids].mean(0,dtype=np.float64),
                         u=float(data['gain'][good].mean()) if len(good) else 0.,
                         a=float(data['alignment'][good].mean()) if len(good) else 0.,
                         valid=bool(len(good)),step=int(step))
            old = self._records.get(tuple(key))
            if old and (old['scene'] != s or old['label'] != y or abs(old['range']-r)>1e-3):
                raise ValueError('Original source identity changed across visits')
            if len(self._records) >= self.max_records and tuple(key) not in self._records:
                raise RuntimeError('Calibration budget exceeded; do not silently change source sampling')
            self._records[tuple(key)] = value

    def _scene_statistics(self, excluded=0, utility=False):
        selected = [(key,v) for key,v in self._records.items() if not key[2] & excluded and (v['valid'] or not utility)]
        multiplicity = {}
        for key,_ in selected:
            multiplicity[key[:2]] = multiplicity.get(key[:2],0)+1
        groups = {}
        anchors = self.anchors.detach().cpu().numpy().astype(np.float64)
        for key,v in selected:
            alpha = -.5*((v['range']-anchors)/self.bandwidth)**2
            alpha = np.exp(alpha-alpha.max()); alpha /= alpha.sum()
            # Do not call infinitesimal Gaussian tails observed evidence.
            alpha = np.where(alpha >= self.basis_floor,alpha,0.)
            weight = 1./multiplicity[key[:2]]
            sy = (v['scene'],v['label'])
            if sy not in groups:
                groups[sy] = dict(g=np.zeros(self.D),gm=0.,r=np.zeros((self.K,self.D)),rm=np.zeros(self.K),u=np.zeros(self.K),a=np.zeros(self.K))
            g = groups[sy]
            g['g'] += weight*v['z']; g['gm'] += weight
            g['r'] += weight*alpha[:,None]*v['z']; g['rm'] += weight*alpha
            g['u'] += weight*alpha*v['u']; g['a'] += weight*alpha*v['a']
        return groups

    @torch.no_grad()
    def calibrate(self, completed_epoch):
        if completed_epoch != int(self.calibration_epoch)+1:
            raise ValueError('Calibration epochs must be committed consecutively')
        groups = self._scene_statistics(utility=True)
        values = [[[] for _ in range(self.K)] for _ in range(self.C)]
        for (_,c),v in groups.items():
            for k in range(self.K):
                if v['rm'][k] > 1e-8:
                    values[c][k].append((v['u'][k]/v['rm'][k],v['a'][k]/v['rm'][k]))
        q = np.full((self.C,self.K),self.q0,np.float64)
        mean = np.zeros((self.C,self.K,2)); se = mean.copy(); n = np.zeros((self.C,self.K),np.int64)
        for c in range(self.C):
            for k in range(self.K):
                rows = np.asarray(values[c][k],np.float64)
                n[c,k] = len(rows)
                if not len(rows): continue
                mean[c,k] = rows.mean(0)
                if len(rows)>1: se[c,k] = rows.std(0,ddof=1)/math.sqrt(len(rows))
                if len(rows)<self.min_scenes: continue
                effective = np.sign(mean[c,k])*np.maximum(np.abs(mean[c,k])-self.se_multiplier*se[c,k],0.)
                # Dispersion guard, not a claim of independent-sample confidence.
                if effective[0] == 0 or (self.gradient_check and effective[0]*effective[1] <= 0): continue
                reliability = len(rows)/(len(rows)+self.min_scenes)
                shift = np.clip(reliability*effective[0]/self.temperature,-self.max_shift,self.max_shift)
                q[c,k] = 1./(1.+math.exp(-(math.log(self.q0/(1-self.q0))+shift)))
        for name,value in [('risk_mean',mean[...,0]),('alignment_mean',mean[...,1]),('risk_se',se[...,0]),('alignment_se',se[...,1]),('source_scenes',n),('candidate_q',q),('q',q if self.adaptive else np.full_like(q,self.q0))]:
            getattr(self,name).copy_(torch.as_tensor(value,device=getattr(self,name).device,dtype=getattr(self,name).dtype))
        # Freeze fresh scene-balanced reference statistics for the NEXT epoch.
        self.reference_global.zero_(); self.reference_conditional.zero_()
        self.reference_global_count.zero_(); self.reference_conditional_count.zero_()
        for mask in range(1,1<<self.F):
            if mask.bit_count()>2: continue
            stats = self._scene_statistics(excluded=mask)
            gs=np.zeros((self.C,self.D)); gc=np.zeros(self.C,np.int64)
            rs=np.zeros((self.C,self.K,self.D)); rc=np.zeros((self.C,self.K),np.int64)
            for (_,c),v in stats.items():
                gs[c] += v['g']/v['gm']; gc[c]+=1
                good=v['rm']>1e-8
                rs[c,good] += v['r'][good]/v['rm'][good,None]; rc[c,good]+=1
            gs/=np.maximum(gc,1)[:,None]; rs/=np.maximum(rc,1)[...,None]
            for name,value in [('reference_global',gs),('reference_conditional',rs),('reference_global_count',gc),('reference_conditional_count',rc)]:
                target=getattr(self,name)[mask]; target.copy_(torch.as_tensor(value,device=target.device,dtype=target.dtype))
        self.last_record_count.fill_(len(self._records))
        self.last_valid_record_count.fill_(sum(v['valid'] for v in self._records.values()))
        self.reference_epoch.fill_(completed_epoch); self.calibration_epoch.fill_(completed_epoch)
        self._records.clear()
        if not all(torch.isfinite(t).all() for t in self.buffers()):
            raise FloatingPointError('Nonfinite calibration state')

    def diagnostics(self):
        return {name:getattr(self,name).detach().cpu().tolist() for name in
                ('q','candidate_q','risk_mean','alignment_mean','risk_se','alignment_se','source_scenes','reference_epoch','calibration_epoch','last_record_count','last_valid_record_count')}
