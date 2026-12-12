"""RCP-PTv3 buffers and residual modules. No trainable prototype parameters."""
import math
import torch
from torch import nn
import torch.distributed as dist
import torch.nn.functional as F

def synchronize_sum(tensor):
    if dist.is_available() and dist.is_initialized():dist.all_reduce(tensor,op=dist.ReduceOp.SUM)
    return tensor

class GaussianRangeBasis(nn.Module):
    def __init__(self,anchors=(5,15,25,35,50,70),bandwidth=10.):
        super().__init__();self.register_buffer('anchors',torch.tensor(anchors,dtype=torch.float32))
        self.register_buffer('bandwidth',torch.tensor(float(bandwidth)))
        if len(anchors)!=6 or bandwidth<=0:raise ValueError('Six positive-bandwidth Gaussian bases required')
    def forward(self,r):
        return torch.softmax(-.5*((r.float().reshape(-1,1)-self.anchors)/self.bandwidth).square(),dim=-1)

class RangeResidualAdapter(nn.Module):
    def __init__(self,channels=64,anchors=(5,15,25,35,50,70),bandwidth=10.):
        super().__init__();self.basis=GaussianRangeBasis(anchors,bandwidth)
        self.range_encoder=nn.Sequential(nn.Linear(6,16),nn.SiLU())
        self.residual=nn.Sequential(nn.Linear(channels+16,32),nn.SiLU(),nn.Linear(32,channels))
        nn.init.zeros_(self.residual[-1].weight);nn.init.zeros_(self.residual[-1].bias)
    def forward(self,h,r):
        encoded=self.range_encoder(self.basis(r).to(h.dtype))
        return h+self.residual(torch.cat((h,encoded),dim=-1))

class ContinuousPrototypeMemory(nn.Module):
    def __init__(self,num_classes=16,channels=64,anchors=(5,15,25,35,50,70),bandwidth=10.,half_life=700.,kappa=1000.):
        super().__init__();self.C=num_classes;self.D=channels;self.K=6;self.basis=GaussianRangeBasis(anchors,bandwidth)
        self.register_buffer('ema_beta',torch.tensor(2.**(-1./half_life)))
        self.register_buffer('kappa',torch.tensor(float(kappa)))
        for key,shape,dtype in [('global_sum',(self.C,self.D),torch.float32),('global_mass',(self.C,),torch.float32),
            ('global_count',(self.C,),torch.int64),('conditional_sum',(self.C,6,self.D),torch.float32),
            ('conditional_mass',(self.C,6),torch.float32),('global_mean',(self.C,self.D),torch.float32),
            ('conditional_mean',(self.C,6,self.D),torch.float32),('global_prototype',(self.C,self.D),torch.float32),
            ('conditional_prototype',(self.C,6,self.D),torch.float32),('global_valid',(self.C,),torch.bool),
            ('conditional_valid',(self.C,6),torch.bool),('updates',(),torch.int64)]:self.register_buffer(key,torch.zeros(shape,dtype=dtype))

    @torch.no_grad()
    def statistics(self,z,labels,r):
        good=(labels>=0)&(labels<self.C);z=z[good].detach().float();y=labels[good].long();r=r[good]
        if not torch.isfinite(z).all():raise FloatingPointError('Nonfinite detached memory feature')
        sums=z.new_zeros(self.C,self.D);sums.index_add_(0,y,z)
        counts=torch.bincount(y,minlength=self.C).to(z.dtype)
        alpha=self.basis(r);condition=z.new_zeros(self.C,6,self.D);mass=z.new_zeros(self.C,6)
        for k in range(6):
            condition[:,k].index_add_(0,y,z*alpha[:,k,None]);mass[:,k].index_add_(0,y,alpha[:,k])
        return sums,counts,condition,mass

    @torch.no_grad()
    def update(self,stats):
        g,n,S,M=stats
        for x in stats:synchronize_sum(x)
        observed=n>0;active=M>1e-8;beta=float(self.ema_beta)
        self.global_sum[observed]=self.global_sum[observed]*beta+g[observed]
        self.global_mass[observed]=self.global_mass[observed]*beta+n[observed]
        self.global_count.add_(n.long())
        self.conditional_sum[active]=self.conditional_sum[active]*beta+S[active]
        self.conditional_mass[active]=self.conditional_mass[active]*beta+M[active]
        self.global_mean.copy_(self.global_sum/self.global_mass.clamp_min(1e-8)[:,None])
        self.conditional_mean.copy_(self.conditional_sum/self.conditional_mass.clamp_min(1e-8)[...,None])
        gn=self.global_mean.norm(dim=-1);cn=self.conditional_mean.norm(dim=-1)
        self.global_valid.copy_((self.global_mass>1e-8)&(gn>1e-6))
        self.conditional_valid.copy_((self.conditional_mass>1e-8)&(cn>1e-6))
        self.global_prototype.copy_(F.normalize(self.global_mean,dim=-1,eps=1e-8))
        self.conditional_prototype.copy_(F.normalize(self.conditional_mean,dim=-1,eps=1e-8));self.updates.add_(1)
        if not torch.isfinite(self.global_mean).all() or not torch.isfinite(self.conditional_mean).all():raise FloatingPointError('Invalid EMA Memory')

    def supported_residuals(self):
        rho=self.conditional_mass/(self.conditional_mass+self.kappa)
        delta=self.conditional_mean-self.global_mean[:,None,:]
        rho=rho*self.conditional_valid.float()
        return delta,rho

class SceneCalibratedResidualField(nn.Module):
    def __init__(self,num_scenes=700,num_classes=16,channels=64,min_scene_mass=32.,min_scenes=10):
        super().__init__();self.Scenes=num_scenes;self.C=num_classes;self.D=channels
        for key,shape,dtype in [('scene_sum',(num_scenes,num_classes,6,channels),torch.float32),
            ('scene_mass',(num_scenes,num_classes,6),torch.float32),('scene_global_sum',(num_scenes,num_classes,channels),torch.float32),
            ('scene_global_mass',(num_scenes,num_classes),torch.float32),('delta',(num_classes,6,channels),torch.float32),
            ('variance',(num_classes,6),torch.float32),('noise',(num_classes,6),torch.float32),('signal',(num_classes,6),torch.float32),
            ('reliability',(num_classes,6),torch.float32),('scene_support',(num_classes,6),torch.int64),('calibration_epoch',(),torch.int64)]:
            self.register_buffer(key,torch.zeros(shape,dtype=dtype))
        self.register_buffer('min_scene_mass',torch.tensor(float(min_scene_mass)))
        self.register_buffer('min_scenes',torch.tensor(int(min_scenes),dtype=torch.int64))

    @torch.no_grad()
    def reset_epoch(self):
        for name in ['scene_sum','scene_mass','scene_global_sum','scene_global_mass']:getattr(self,name).zero_()

    @torch.no_grad()
    def statistics(self,z,labels,r,scene,basis):
        good=(labels>=0)&(labels<self.C)
        z=z[good].detach().float();y=labels[good].long();s=scene[good].long();r=r[good]
        if s.numel() and (s.min()<0 or s.max()>=self.Scenes):raise ValueError('Scene calibration accepts Train scenes only')
        ids=s*self.C+y;a=basis(r);shape=self.Scenes*self.C
        G=z.new_zeros(shape,self.D);N=z.new_zeros(shape);G.index_add_(0,ids,z);N.index_add_(0,ids,torch.ones_like(ids,dtype=z.dtype))
        S=z.new_zeros(shape,6,self.D);M=z.new_zeros(shape,6)
        for k in range(6):S[:,k].index_add_(0,ids,z*a[:,k,None]);M[:,k].index_add_(0,ids,a[:,k])
        return G.reshape_as(self.scene_global_sum),N.reshape_as(self.scene_global_mass),S.reshape_as(self.scene_sum),M.reshape_as(self.scene_mass)

    @torch.no_grad()
    def update(self,stats):
        for key,value in zip(['scene_global_sum','scene_global_mass','scene_sum','scene_mass'],stats):
            synchronize_sum(value);getattr(self,key).add_(value)

    @torch.no_grad()
    def calibrate(self,epoch):
        # Equal weight for each independent Scene, not each point/frame.
        S=self.scene_sum.double();N=self.scene_mass.double();G=self.scene_global_sum.double();M=self.scene_global_mass.double()
        valid=(N>=self.min_scene_mass)&(M[:,:,None]>=self.min_scene_mass)
        ds=S/N.clamp_min(1e-8)[...,None]-(G/M.clamp_min(1e-8)[...,None])[:,:,None,:]
        n=valid.sum(0);mean=(ds*valid[...,None]).sum(0)/n.clamp_min(1)[...,None]
        variance=(((ds-mean[None]).square().sum(-1))*valid).sum(0)/(n-1).clamp_min(1)
        noise=variance/n.clamp_min(1);signal=mean.square().sum(-1)
        alpha=(1.-noise/signal.clamp_min(1e-12)).clamp(0,1)
        enough=(n>=self.min_scenes)&(signal>1e-12);alpha=alpha*enough
        self.delta.copy_(mean.float());self.variance.copy_(variance.float());self.noise.copy_(noise.float());self.signal.copy_(signal.float())
        self.reliability.copy_(alpha.float());self.scene_support.copy_(n);self.calibration_epoch.fill_(epoch+1)
        if not torch.isfinite(self.reliability).all() or not torch.isfinite(self.delta).all():raise FloatingPointError('Invalid Scene reliability')

def distributed_loss_mean(local_sum,local_count):
    packed=torch.stack([local_sum.detach().float(),local_count.detach().float()]);synchronize_sum(packed)
    world=dist.get_world_size() if dist.is_available() and dist.is_initialized() else 1
    gradient_loss=local_sum*world/packed[1].clamp_min(1)
    return gradient_loss+(packed[0]/packed[1].clamp_min(1)-gradient_loss.detach())


class SceneResidualReliabilityGate(SceneCalibratedResidualField):
    """Train-Scene SNR gate only; residuals remain the original B2 EMA residuals.

    Raw per-Scene sums are synchronized and submitted only after successful
    optimizer steps. The previous epoch gate is read-only during the next epoch.
    """
    @torch.no_grad()
    def calibrate(self,epoch):
        S=self.scene_sum.double();N=self.scene_mass.double()
        G=self.scene_global_sum.double();M=self.scene_global_mass.double()
        valid=(N>=self.min_scene_mass)&(M[:,:,None]>=self.min_scene_mass)
        ds=S/N.clamp_min(1e-8)[...,None]-(G/M.clamp_min(1e-8)[...,None])[:,:,None,:]
        n=valid.sum(0)
        mean=(ds*valid[...,None]).sum(0)/n.clamp_min(1)[...,None]
        variance=(((ds-mean[None]).square().sum(-1))*valid).sum(0)/(n-1).clamp_min(1)
        noise=variance/n.clamp_min(1);signal=mean.square().sum(-1)
        eta=signal/(signal+noise+1e-12)
        enough=(n>=self.min_scenes)&(signal>1e-12)
        eta=eta*enough
        self.delta.copy_(mean.float());self.variance.copy_(variance.float())
        self.noise.copy_(noise.float());self.signal.copy_(signal.float())
        self.reliability.copy_(eta.float());self.scene_support.copy_(n)
        self.calibration_epoch.fill_(epoch+1)
        for name in ['delta','variance','noise','signal','reliability']:
            if not torch.isfinite(getattr(self,name)).all():
                raise FloatingPointError('Invalid Train Scene SNR gate: '+name)
        if (self.reliability<0).any() or (self.reliability>1).any():
            raise FloatingPointError('Scene reliability outside [0,1]')


def range_prototype_scores(query,conditional_prototype,global_prototype,labels,negative_mode):
    """Sixteen training candidates; GT only selects the conditional positive.

    In global-negative mode replace, rather than append, the GT score. This
    helper is used only for training auxiliary loss, never for Val predictions.
    """
    if negative_mode=='conditional':
        return torch.einsum('nd,ncd->nc',query,conditional_prototype)
    if negative_mode!='global':raise ValueError('Unknown range negative mode')
    scores=query@global_prototype.T
    positive=(query*conditional_prototype[torch.arange(len(query),device=query.device),labels]).sum(-1)
    return scores.scatter(1,labels[:,None],positive[:,None])
