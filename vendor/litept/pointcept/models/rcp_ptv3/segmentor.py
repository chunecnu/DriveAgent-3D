"""Unified B1/B2/B3 implementation; old-state loss, post-step detached updates."""
import torch
from torch import nn
import torch.nn.functional as F
from pointcept.models.default import DefaultSegmentorV2
from pointcept.models.builder import MODELS
from pointcept.models.utils.structure import Point
from pointcept.engines.hooks.default import HookBase
from .modules import RangeResidualAdapter,ContinuousPrototypeMemory,SceneCalibratedResidualField,SceneResidualReliabilityGate,range_prototype_scores,distributed_loss_mean

@MODELS.register_module()
class RCPPTv3(DefaultSegmentorV2,HookBase):
    def __init__(self,num_classes,backbone_out_channels,backbone=None,criteria=None,
        use_adapter=False,use_scene_reliability=False,use_global_proto=True,use_range_proto=True,
        lambda_global=.05,lambda_range=.10,tau=.1,prototype_warmup_epochs=3,prototype_ramp_epochs=5,
        range_anchors=(5,15,25,35,50,70),range_bandwidth=10.,memory_half_life=700.,support_kappa=1000.,
        prototype_samples_per_group=128,num_train_scenes=700,min_scene_mass=32.,min_scene_support=10,prototype_chunk_size=2048,scene_gate_mode="none",range_negative_mode="conditional"):
        super().__init__(num_classes,backbone_out_channels,backbone,criteria)
        if (num_classes,backbone_out_channels)!=(16,64):raise ValueError('RCP schema is 16 classes / 64 features')
        if use_scene_reliability and not use_range_proto:raise ValueError('Scene field requires range loss')
        self.use_adapter=use_adapter;self.use_scene_reliability=use_scene_reliability;self.use_global_proto=use_global_proto;self.use_range_proto=use_range_proto
        if scene_gate_mode not in ('none','snr_ratio'):raise ValueError('Unknown scene_gate_mode')
        if range_negative_mode not in ('conditional','global'):raise ValueError('Unknown range_negative_mode')
        if scene_gate_mode!='none' and (use_scene_reliability or not use_range_proto):
            raise ValueError('Gate-only mode requires EMA range residuals, not the B3 Scene field')
        if range_negative_mode!='conditional' and not use_range_proto:raise ValueError('Global negatives require range loss')
        self.scene_gate_mode=scene_gate_mode;self.range_negative_mode=range_negative_mode
        self.scene_gate=SceneResidualReliabilityGate(num_train_scenes,16,64,min_scene_mass,min_scene_support) if scene_gate_mode=='snr_ratio' else None
        self.adapter=RangeResidualAdapter(64,range_anchors,range_bandwidth) if use_adapter else None
        self.memory=ContinuousPrototypeMemory(16,64,range_anchors,range_bandwidth,memory_half_life,support_kappa)
        self.field=SceneCalibratedResidualField(num_train_scenes,16,64,min_scene_mass,min_scene_support) if use_scene_reliability else None
        self.lambda_global=lambda_global;self.lambda_range=lambda_range;self.tau=tau
        self.warmup=prototype_warmup_epochs;self.ramp=prototype_ramp_epochs;self.cap=prototype_samples_per_group;self.chunk=prototype_chunk_size
        self.register_buffer('training_epoch',torch.tensor(0,dtype=torch.int64))
        self.register_buffer('skipped_optimizer_steps',torch.tensor(0,dtype=torch.int64))
        self._pending=None;self._accumulated=None;self._scale_before=None;self._last_output=None;self._consecutive_skips=0

    def before_epoch(self):
        if self.trainer is not None:self.training_epoch.fill_(self.trainer.epoch)
        if self._pending is not None or self._accumulated is not None:raise RuntimeError('Uncommitted epoch-tail accumulation')
        if self.field is not None:self.field.reset_epoch()
        if self.scene_gate is not None:self.scene_gate.reset_epoch()
        if int(self.training_epoch)>=self.warmup and not bool(self.memory.global_valid.all()):raise RuntimeError('Warmup ended without all 16 global candidates')

    def before_step(self):
        self._scale_before=self.trainer.scaler.get_scale() if self.trainer is not None and self.trainer.cfg.enable_amp else None

    def ramp_factor(self):
        epoch=int(self.training_epoch)
        return 0. if epoch<self.warmup else min(1.,(epoch-self.warmup+1)/max(1,self.ramp))

    def sample_queries(self,labels,r):
        # Divide the per-optimizer-step cap across accumulated microbatches, so
        # even with accumulation each class/range/rank contributes <=128 queries.
        accumulation=getattr(self.trainer.cfg,'gradient_accumulation_steps',1) if self.trainer is not None else 1
        microstep=getattr(self.trainer,'_gradient_accumulation_counter',0) if self.trainer is not None else 0
        cap=self.cap//accumulation+int(microstep<self.cap%accumulation)
        bins=torch.bucketize(r.float(),torch.tensor([10,20,30,40,60],device=r.device),right=True)
        valid=(labels>=0)&(labels<16);groups=labels*6+bins;chosen=[]
        for g in range(96):
            idx=torch.nonzero(valid&(groups==g),as_tuple=False).flatten()
            if len(idx)>cap:idx=idx[torch.randperm(len(idx),device=idx.device)[:cap]]
            if len(idx):chosen.append(idx)
        return torch.cat(chosen) if chosen else torch.empty(0,dtype=torch.long,device=r.device)

    def prototype_losses(self,z,labels,r):
        zero=z.sum()*0;factor=self.ramp_factor()
        if factor==0 or not (self.use_global_proto or self.use_range_proto):return zero,zero,zero.detach()
        if not bool(self.memory.global_valid.all()):raise RuntimeError('All strategies require the same 16 valid global candidates')
        chosen=self.sample_queries(labels,r);q=z[chosen];y=labels[chosen];rq=r[chosen]
        # Buffers are read-only until after backward/optimizer; cloned detached
        # directions cannot become part of the prototype update gradient graph.
        g=self.memory.global_prototype.detach();global_sum=zero;range_sum=zero
        if self.use_global_proto:
            global_sum=F.cross_entropy(q@g.T/self.tau,y,reduction='sum') if len(q) else zero
        if self.use_range_proto:
            if self.field is not None:delta=self.field.delta.detach();alpha=self.field.reliability.detach()
            else:
                delta,alpha=self.memory.supported_residuals();delta=delta.detach();alpha=alpha.detach()
                if self.scene_gate is not None:alpha=alpha*self.scene_gate.reliability.detach()
            for first in range(0,len(q),self.chunk):
                end=min(first+self.chunk,len(q));weights=self.memory.basis(rq[first:end])
                direction=self.memory.global_mean.detach()[None]+torch.einsum('nk,ckd,ck->ncd',weights,delta,alpha)
                norms=direction.norm(dim=-1);prototype=F.normalize(direction,dim=-1,eps=1e-8)
                prototype=torch.where((norms>1e-6)[...,None],prototype,g[None])
                scores=range_prototype_scores(q[first:end],prototype,g,y[first:end],self.range_negative_mode)
                range_sum=range_sum+F.cross_entropy(scores/self.tau,y[first:end],reduction='sum')
        n=torch.tensor(float(len(chosen)),device=z.device)
        global_loss=distributed_loss_mean(global_sum,n) if self.use_global_proto else zero
        range_loss=distributed_loss_mean(range_sum,n) if self.use_range_proto else zero
        return global_loss,range_loss,n.detach()

    def forward(self,input_dict,return_point=False):
        if self.training and self._pending is not None:raise RuntimeError('Missing ModelHook.after_step: pending Memory statistics')
        r=input_dict['sensor_range'].float().reshape(-1)
        if not torch.isfinite(r).all() or (r<0).any():raise ValueError('Invalid original sensor range')
        point=self.backbone(Point(input_dict))
        while 'pooling_parent' in point:
            parent=point.pop('pooling_parent');inv=point.pop('pooling_inverse');parent.feat=torch.cat((parent.feat,point.feat[inv]),dim=-1);point=parent
        h=point.feat
        if h.shape!=(len(r),64):raise ValueError('Head feature/range alignment failed')
        adapted=self.adapter(h,r) if self.adapter is not None else h
        logits=self.seg_head(adapted)
        if not torch.isfinite(adapted).all() or not torch.isfinite(logits).all():raise FloatingPointError('Nonfinite RCP features/logits')
        out={}
        if 'segment' in input_dict:
            y=input_dict['segment'].long().reshape(-1)
            out['loss']=self.criteria(logits,y) if (y!=-1).any() else logits.sum()*0
        elif self.training:raise KeyError('Training requires Train labels')
        if self.training:
            with torch.autocast(device_type='cuda',enabled=False):
                features=adapted.float();norms=features.norm(dim=-1)
                if not torch.isfinite(norms).all() or (norms<1e-8).any():raise FloatingPointError('Illegal feature norm / collapse')
                z=features/norms[:,None];lg,lr,n=self.prototype_losses(z,y,r)
            factor=self.ramp_factor();seg=out['loss'];loss=seg+factor*(self.lambda_global*lg+self.lambda_range*lr)
            if not torch.isfinite(loss):raise FloatingPointError('Nonfinite total training loss')
            out=dict(loss=loss,loss_seg=seg.detach(),loss_global=lg.detach(),loss_range=lr.detach(),
                prototype_ramp=loss.detach().new_tensor(factor),prototype_queries=n,
                memory_valid_classes=self.memory.global_valid.sum().float(),memory_updates=self.memory.updates.float(),
                memory_change=loss.detach().new_zeros(()))
            scene=input_dict.get('scene_index')
            if (self.field is not None or self.scene_gate is not None) and (scene is None or scene.numel()!=len(r)):raise ValueError('Per-point Train scene identity missing')
            self._pending=(z.detach(),y.detach(),r.detach(),scene.detach() if scene is not None else None);self._last_output=out
        else:out['seg_logits']=logits
        if return_point:point.feat=adapted;out['point']=point
        return out

    @torch.no_grad()
    def after_step(self):
        if self._pending is None:return
        z,y,r,scene=self._pending;self._pending=None
        with torch.autocast(device_type='cuda',enabled=False):
            values=list(self.memory.statistics(z,y,r))
            scene_module=self.field if self.field is not None else self.scene_gate
            if scene_module is not None:values+=list(scene_module.statistics(z,y,r,scene,self.memory.basis))
        if self._accumulated is None:self._accumulated=values
        else:
            for a,b in zip(self._accumulated,values):a.add_(b)
        if self.trainer is not None and getattr(self.trainer,'_gradient_accumulation_counter',0):return
        skipped=self._scale_before is not None and self.trainer is not None and self.trainer.scaler.get_scale()<self._scale_before
        if skipped:
            self.skipped_optimizer_steps.add_(1);self._consecutive_skips+=1
            if self._consecutive_skips>20:raise FloatingPointError('Repeated AMP overflow: no safe optimizer progress')
        else:
            self._consecutive_skips=0;old=self.memory.global_mean.clone();self.memory.update(self._accumulated[:4])
            scene_module=self.field if self.field is not None else self.scene_gate
            if scene_module is not None:scene_module.update(self._accumulated[4:])
            if self._last_output is not None:self._last_output['memory_change']=(self.memory.global_mean-old).norm()
        self._accumulated=None;self._last_output=None

    @torch.no_grad()
    def after_epoch(self):
        if self._pending is not None or self._accumulated is not None:raise RuntimeError('Optimizer/memory accumulation tail not committed')
        if self.field is not None:self.field.calibrate(int(self.training_epoch))
        if self.scene_gate is not None:self.scene_gate.calibrate(int(self.training_epoch))
        if self.memory.global_valid.all():
            p=self.memory.global_prototype;cos=p@p.T;off=cos[~torch.eye(16,device=p.device,dtype=torch.bool)]
            if off.min()>.9999:raise FloatingPointError('Degenerate global prototype collapse')
