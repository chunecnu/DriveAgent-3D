"""Isolated single-frame D with train-source-calibrated auxiliary allocation."""
from contextlib import nullcontext
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
import torch.distributed as dist
from .d_memory import SeparatedMemory, SceneSNR, distributed_loss_mean
from .evidence_utility import EvidenceUtility, gather_payload


class EvidenceUtilityDSegmentor(nn.Module):
    trainer = None

    def __init__(self, num_classes=16, backbone_out_channels=72, backbone=None, criteria=None,
                 range_anchors=(10,20,30,50,70), range_bandwidth=5., memory_half_life=350.,
                 support_half_life=700., support_kappa=1000., lambda_global=.05, lambda_range=.10,
                 tau=.1, prototype_warmup_epochs=3, prototype_ramp_epochs=5,
                 prototype_samples_per_group=128, prototype_chunk_size=512,
                 num_train_scenes=700, min_scene_mass=32., min_scene_support=10,
                 calibration_interval=10, calibration_cap=4, utility=None):
        super().__init__()
        # The memory and utility modules are channel-agnostic. LitePT keeps
        # its native 72-channel interface, while another backbone can expose
        # a different width through its output adapter.
        if num_classes not in (16, 19, 22) or int(backbone_out_channels) < 1:
            raise ValueError('Expected a positive feature width and 16, 19 or 22 semantic classes')
        if list(range_anchors) != [10,20,30,50,70] or range_bandwidth != 5:
            raise ValueError('Approved five anchors and 5m bandwidth required')
        if (lambda_global,lambda_range) != (.05,.10) or tau <= 0:
            raise ValueError('Keep the original 0.05 + 0.10 auxiliary budget')
        if min(calibration_interval,calibration_cap,prototype_samples_per_group,prototype_chunk_size) < 1:
            raise ValueError('Positive sample and compute budgets required')
        self.num_classes, self.feature_channels = num_classes,backbone_out_channels
        self.seg_head = nn.Linear(backbone_out_channels,num_classes)
        self._point_factory = None
        if isinstance(backbone,dict):
            from pointcept.models.builder import build_model
            from pointcept.models.utils.structure import Point
            self.backbone,self._point_factory = build_model(backbone),Point
        elif isinstance(backbone,nn.Module):
            self.backbone = backbone
        else:
            raise ValueError('Explicit backbone config/module required')
        if isinstance(criteria,(list,tuple)):
            from pointcept.models.losses import build_criteria
            self.criteria = build_criteria(criteria)
        elif callable(criteria): self.criteria = criteria
        else: raise ValueError('Explicit CE + Lovasz criterion required')
        self.memory = SeparatedMemory(num_classes,backbone_out_channels,range_anchors,range_bandwidth,
                                      memory_half_life,support_half_life,support_kappa)
        self.scene_gate = SceneSNR(num_train_scenes,num_classes,backbone_out_channels,len(range_anchors),
                                  min_scene_mass,min_scene_support)
        settings = dict(utility or {})
        if any(k in settings for k in ('num_scenes','classes','channels','anchors','bandwidth','q0')):
            raise ValueError('Utility dimensions and neutral weight are bound to D')
        self.utility = EvidenceUtility(num_train_scenes,num_classes,backbone_out_channels,
                                       range_anchors,range_bandwidth,q0=lambda_range/(lambda_global+lambda_range),**settings)
        self.lambda_global,self.lambda_range,self.tau = lambda_global,lambda_range,tau
        self.warmup,self.ramp = int(prototype_warmup_epochs),int(prototype_ramp_epochs)
        self.cap,self.chunk = int(prototype_samples_per_group),int(prototype_chunk_size)
        self.calibration_interval,self.calibration_cap = int(calibration_interval),int(calibration_cap)
        for name in ('training_epoch','skipped_optimizer_steps','successful_optimizer_steps','consecutive_skipped_steps'):
            self.register_buffer(name,torch.tensor(0,dtype=torch.int64))
        self._pending = self._accumulated = self._scale_before = self._last_output = None

    def before_train(self): pass

    def assert_fresh_initial_state(self):
        if not self.utility.empty() or int(self.utility.reference_epoch) or int(self.utility.calibration_epoch):
            raise ValueError('Fresh initialization requires empty evidence state')
        for key,value in self.utility.state_dict().items():
            if key in ('anchors','scene_folds'): continue
            if key in ('q','candidate_q'):
                if not torch.equal(value,torch.full_like(value,self.utility.q0)):
                    raise ValueError('Fresh auxiliary weights are not neutral')
            elif bool(value.any()): raise ValueError('Fresh reference/utility state is not empty')

    def after_train(self):
        if self._pending is not None or self._accumulated is not None:
            raise RuntimeError('Uncommitted optimizer statistics')

    def before_epoch(self):
        self.after_train()
        if self.trainer is not None: self.training_epoch.fill_(self.trainer.epoch)
        if not self.utility.empty() or int(self.utility.calibration_epoch) != int(self.training_epoch):
            raise RuntimeError('Epoch must begin at the previous complete calibration boundary')
        self.scene_gate.reset_epoch()
        if int(self.training_epoch) >= self.warmup and not bool(self.memory.global_valid.all()):
            raise RuntimeError(f'Warmup ended without all {self.num_classes} global prototypes')

    def before_step(self):
        self._scale_before = (self.trainer.scaler.get_scale() if self.trainer is not None
                              and self.trainer.cfg.enable_amp else None)

    def ramp_factor(self):
        e = int(self.training_epoch)
        return 0. if e < self.warmup else min(1.,(e-self.warmup+1)/max(1,self.ramp))

    def _encode(self,data):
        current = {k:data[k] for k in ('coord','grid_coord','feat','offset') if k in data}
        if 'grid_size' in data: current['grid_size'] = data['grid_size']
        out = self.backbone(self._point_factory(current) if self._point_factory else current)
        if isinstance(out,torch.Tensor): return out
        while 'pooling_parent' in out:
            parent,inverse = out.pop('pooling_parent'),out.pop('pooling_inverse')
            parent.feat = torch.cat((parent.feat,out.feat[inverse]),-1); out = parent
        return out.feat

    def sample_queries(self,y,r):
        bins = torch.bucketize(r,r.new_tensor([10,20,30,40,60]),right=True)
        chosen = []
        for c in range(self.num_classes):
            for b in range(6):
                ids = torch.nonzero((y==c)&(bins==b),as_tuple=False).flatten()
                if len(ids)>self.cap: ids=ids[torch.randperm(len(ids),device=ids.device)[:self.cap]]
                chosen.append(ids)
        return torch.cat(chosen)

    def prototype_losses(self,z,y,r):
        zero = z.sum()*0
        if not self.ramp_factor(): return zero,zero,zero,zero.detach()
        if not bool(self.memory.global_valid.all()): raise RuntimeError(f'All {self.num_classes} competitors required')
        ids=self.sample_queries(y,r); queries,labels,ranges=z[ids],y[ids],r[ids]
        g=self.memory.global_prototype.detach()
        delta,rho=self.memory.supported_residuals()
        delta,rho=delta.detach(),rho.detach()*self.scene_gate.reliability.detach()
        lg=lr=aux=zero
        for start in range(0,len(ids),self.chunk):
            q=queries[start:start+self.chunk]; yy=labels[start:start+self.chunk]; rr=ranges[start:start+self.chunk]
            direction=self.memory.global_mean.detach()[None]+torch.einsum('nk,ckd,ck->ncd',self.memory.basis(rr),delta,rho)
            p=F.normalize(direction,dim=-1,eps=1e-8)
            p=torch.where((direction.norm(dim=-1)>1e-6)[...,None],p,g[None])
            ell_g=F.cross_entropy(q@g.T/self.tau,yy,reduction='none')
            ell_r=F.cross_entropy(torch.einsum('nd,ncd->nc',q,p)/self.tau,yy,reduction='none')
            allocation=self.utility.weights(yy,rr)
            aux=aux+((1-allocation)*ell_g+allocation*ell_r).sum()*(self.lambda_global+self.lambda_range)
            lg=lg+ell_g.sum(); lr=lr+ell_r.sum()
        count=z.new_tensor(float(len(ids)))
        return distributed_loss_mean(aux,count),distributed_loss_mean(lg,count),distributed_loss_mean(lr,count),count.detach()

    @torch.no_grad()
    def calibration_queries(self,data,y,r,step):
        frame,point=data['source_frame_index'].long().reshape(-1),data['source_point_index'].long().reshape(-1)
        copy=data['copy_index'].long().reshape(-1)
        if any(len(v)!=len(y) for v in (frame,point,copy)) or min(int(frame.min()),int(point.min()),int(copy.min()))<0:
            raise ValueError('Missing/aligned original point identities required')
        if (point >= 2**32).any(): raise ValueError('Original point index exceeds UID encoding')
        uid=frame*(2**32)+point
        # Stable sort: choose the lowest retained copy index of each original UID.
        order=torch.argsort(copy,stable=True); order=order[torch.argsort(uid[order],stable=True)]
        keep=torch.ones(len(order),dtype=torch.bool,device=order.device)
        keep[1:]=uid[order[1:]]!=uid[order[:-1]]
        order=order[keep]
        bins=torch.bucketize(r,r.new_tensor([10,20,30,40,60]),right=True)
        steps_per_epoch = len(self.trainer.train_loader) if self.trainer is not None else 0
        salt=(int(self.training_epoch)*steps_per_epoch+int(step)+1)%2147483647
        score=((uid%2147483647)*48271+salt*69621)%2147483647
        chosen=[]
        for c in range(self.num_classes):
            for b in range(6):
                ids=order[(y[order]==c)&(bins[order]==b)]
                if len(ids)>self.calibration_cap: ids=ids[torch.argsort(score[ids],stable=True)[:self.calibration_cap]]
                chosen.append(ids)
        return torch.cat(chosen)

    def _loss(self,logits,y):
        return self.criteria(logits,y) if (y!=-1).any() else logits.sum()*0

    def forward(self,data,return_point=False):
        if self.training and self._pending is not None: raise RuntimeError('Previous forward not committed')
        if any(k.startswith('history_') for k in data): raise ValueError('This experiment is single-frame only')
        h=self._encode(data)
        if h.shape != (len(data['coord']),self.feature_channels) or not torch.isfinite(h).all():
            raise FloatingPointError('Invalid native point features')
        logits=self.seg_head(h)
        if not torch.isfinite(logits).all(): raise FloatingPointError('Nonfinite segmentation logits')
        if not self.training:
            out={'seg_logits':logits}
            if 'segment' in data: out['loss']=self._loss(logits,data['segment'].long().reshape(-1))
            if return_point: out['point']={'coord':data['coord'],'feat':h}
            return out
        if return_point: raise ValueError('Training returns scalar metrics only')
        y=data['segment'].long().reshape(-1); r=data['sensor_range'].float().reshape(-1)
        scene=data['scene_index'].long().reshape(-1)
        if len(y)!=len(h) or len(r)!=len(h) or len(scene)!=len(h) or not torch.isfinite(r).all() or (r<0).any():
            raise ValueError('Invalid point-wise physical metadata')
        if ((y < -1)|(y>=self.num_classes)).any(): raise ValueError(f'Labels outside the configured {self.num_classes} classes')
        seg=self._loss(logits,y)
        context=torch.autocast(device_type=h.device.type,enabled=False) if h.device.type in ('cpu','cuda') else nullcontext()
        with context:
            norms=h.float().norm(dim=-1)
            if (norms<1e-8).any(): raise FloatingPointError('Collapsed feature norm')
            z=h.float()/norms[:,None]
            aux,lg,lr,count=self.prototype_losses(z,y,r)
        loss=seg+self.ramp_factor()*aux
        if not torch.isfinite(loss): raise FloatingPointError('Nonfinite total loss')
        step=int(self.successful_optimizer_steps+self.skipped_optimizer_steps)
        payload=None; measured=usable=0
        if step%self.calibration_interval==0:
            ids=self.calibration_queries(data,y,r,step)
            masks=self.utility.context_masks(scene,data['offset'])
            # Stops at the final feature tensor: no second backbone forward or parameter backward.
            # Like AMP backward, scale before differentiating into FP16 features.
            # Only direction is consumed, so no unscale/reduction of tiny values
            # is needed. This never touches the optimizer or its scaler state.
            diagnostic_scale=(float(self._scale_before) if self._scale_before is not None else 65536.) if h.dtype==torch.float16 else 1.
            main_grad=torch.autograd.grad(seg.float()*diagnostic_scale,h,retain_graph=True,create_graph=False)[0].detach().float()
            gain,alignment,valid=self.utility.measure(h[ids].detach(),y[ids],r[ids],masks[ids],main_grad[ids],self.tau)
            measured,usable=len(ids),int(valid.sum())
            payload={k:v.detach().cpu().numpy() for k,v in dict(z=z[ids],label=y[ids],range=r[ids],scene=scene[ids],
                frame=data['source_frame_index'].reshape(-1)[ids],point=data['source_point_index'].reshape(-1)[ids],
                mask=masks[ids],gain=gain,alignment=alignment,valid=valid).items()}
        self._pending=(z.detach(),y.detach(),r.detach(),scene.detach(),payload,step)
        out=dict(loss=loss,loss_seg=seg.detach(),loss_global=lg.detach(),loss_range=lr.detach(),
                 loss_aux=aux.detach(),prototype_queries=count,prototype_ramp=loss.new_tensor(self.ramp_factor()),
                 memory_updates=self.memory.updates.float(),memory_change=loss.new_zeros(()),
                 allocation_mean=self.utility.q.mean().detach(),calibration_epoch=self.utility.calibration_epoch.float(),
                 calibration_queries=loss.new_tensor(float(measured)),calibration_valid_queries=loss.new_tensor(float(usable)))
        self._last_output=out
        return out

    @torch.no_grad()
    def commit_statistics(self,skipped=False):
        if self._pending is None: raise RuntimeError('Duplicate or missing optimizer commit')
        if dist.is_available() and dist.is_initialized():
            flag=self.memory.updates.new_tensor(int(skipped)); dist.all_reduce(flag)
            if int(flag) not in (0,dist.get_world_size()): raise RuntimeError('Ranks disagree on AMP optimizer skip')
        z,y,r,scene,payload,step=self._pending; self._pending=None
        if skipped:
            self.skipped_optimizer_steps.add_(1); self.consecutive_skipped_steps.add_(1)
            if int(self.consecutive_skipped_steps)>20: raise FloatingPointError('Persistent AMP overflow')
        else:
            old=self.memory.global_mean.clone()
            self.memory.update(self.memory.statistics(z,y,r))
            self.scene_gate.update(self.scene_gate.statistics(z,y,r,scene,self.memory.basis))
            if step%self.calibration_interval==0: self.utility.add_payloads(gather_payload(payload),step)
            self.successful_optimizer_steps.add_(1); self.consecutive_skipped_steps.zero_()
            if self._last_output is not None: self._last_output['memory_change']=(self.memory.global_mean-old).norm()
        self._last_output=None

    def after_step(self):
        if self.trainer is not None and getattr(self.trainer,'_gradient_accumulation_counter',0):
            raise RuntimeError('This isolated experiment does not support gradient accumulation')
        skip=self._scale_before is not None and self.trainer is not None and self.trainer.scaler.get_scale()<self._scale_before
        self.commit_statistics(skipped=skip)

    @torch.no_grad()
    def after_epoch(self):
        self.after_train()
        self.scene_gate.calibrate(int(self.training_epoch))
        self.utility.calibrate(int(self.training_epoch)+1)
        if bool(self.memory.global_valid.all()):
            p=self.memory.global_prototype; cosine=p@p.T
            if cosine[~torch.eye(self.num_classes,dtype=torch.bool,device=p.device)].min()>.9999:
                raise FloatingPointError('Global prototype collapse')


def register_pointcept():
    from pointcept.models.builder import MODELS
    from pointcept.engines.hooks.default import HookBase
    if MODELS.get('EvidenceUtilityDSegmentor') is None:
        class PointceptEvidenceUtilityD(EvidenceUtilityDSegmentor,HookBase): pass
        MODELS.register_module(name='EvidenceUtilityDSegmentor')(PointceptEvidenceUtilityD)
    return MODELS.get('EvidenceUtilityDSegmentor')
