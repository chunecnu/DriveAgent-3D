"""CPU-safe dynamic-K form of the accepted D Memory and SceneSNR equations.

The feature numerator and denominator decay together (H=350); support has
its own H=700 clock. A clock advances only for an observed class/anchor cell.
Statistics passed to update are local sums, synchronized exactly once.
"""
import torch
from torch import nn
from torch.nn import functional as F
import torch.distributed as dist


def synchronize_sum(value):
    if dist.is_available() and dist.is_initialized():
        dist.all_reduce(value, op=dist.ReduceOp.SUM)
    return value


def distributed_loss_mean(local_sum, local_count):
    packed = torch.stack((local_sum.detach().float(), local_count.detach().float()))
    synchronize_sum(packed)
    world = dist.get_world_size() if dist.is_available() and dist.is_initialized() else 1
    grad_loss = local_sum * world / packed[1].clamp_min(1)
    return grad_loss + (packed[0] / packed[1].clamp_min(1) - grad_loss.detach())


class GaussianRangeBasis(nn.Module):
    def __init__(self, anchors=(10, 20, 30, 50, 70), bandwidth=5.0):
        super().__init__()
        a = torch.as_tensor(anchors, dtype=torch.float32)
        if a.ndim != 1 or len(a) < 1 or not torch.isfinite(a).all() or (a < 0).any():
            raise ValueError("Invalid prototype anchors")
        if len(a) > 1 and not (a[1:] > a[:-1]).all():
            raise ValueError("Anchors must be strictly increasing")
        if not 0 < float(bandwidth) < float('inf'):
            raise ValueError("Positive finite bandwidth required")
        self.register_buffer('anchors', a.clone())
        self.register_buffer('bandwidth', torch.tensor(float(bandwidth)))

    def forward(self, r):
        return torch.softmax(-0.5 * ((r.float().reshape(-1, 1) - self.anchors) / self.bandwidth).square(), -1)


class SeparatedMemory(nn.Module):
    def __init__(self, num_classes=16, channels=72, anchors=(10, 20, 30, 50, 70),
                 bandwidth=5.0, half_life=350., support_half_life=700., kappa=1000.):
        super().__init__()
        if num_classes < 1 or channels < 1 or min(half_life, support_half_life, kappa) <= 0:
            raise ValueError("Invalid Memory dimensions or timescale")
        self.C, self.D, self.K = int(num_classes), int(channels), len(anchors)
        self.basis = GaussianRangeBasis(anchors, bandwidth)
        for key, value in [('ema_beta', 2. ** (-1. / half_life)),
                           ('support_beta', 2. ** (-1. / support_half_life)), ('kappa', kappa)]:
            self.register_buffer(key, torch.tensor(float(value)))
        shapes = {'global_sum': (self.C, self.D), 'global_mass': (self.C,),
                  'global_mean': (self.C, self.D), 'global_prototype': (self.C, self.D),
                  'conditional_sum': (self.C, self.K, self.D),
                  'conditional_mass': (self.C, self.K),
                  'conditional_mean': (self.C, self.K, self.D),
                  'conditional_prototype': (self.C, self.K, self.D),
                  'support_mass': (self.C, self.K)}
        for key, shape in shapes.items():
            self.register_buffer(key, torch.zeros(shape, dtype=torch.float32))
        for key, shape, dtype in [('global_count', (self.C,), torch.int64),
                                  ('global_valid', (self.C,), torch.bool),
                                  ('conditional_valid', (self.C, self.K), torch.bool),
                                  ('observed_updates', (self.C, self.K), torch.int64),
                                  ('updates', (), torch.int64), ('support_updates', (), torch.int64)]:
            self.register_buffer(key, torch.zeros(shape, dtype=dtype))

    @torch.no_grad()
    def statistics(self, z, labels, r):
        good = (labels >= 0) & (labels < self.C)
        z, y, r = z[good].detach().float(), labels[good].long(), r[good]
        if z.ndim != 2 or z.shape[1] != self.D or not torch.isfinite(z).all():
            raise ValueError("Invalid Memory feature statistics")
        sums = z.new_zeros(self.C, self.D)
        sums.index_add_(0, y, z)
        counts = torch.bincount(y, minlength=self.C).to(z.dtype)
        alpha = self.basis(r)
        condition = z.new_zeros(self.C, self.K, self.D)
        mass = z.new_zeros(self.C, self.K)
        for k in range(self.K):
            condition[:, k].index_add_(0, y, z * alpha[:, k, None])
            mass[:, k].index_add_(0, y, alpha[:, k])
        return sums, counts, condition, mass

    @torch.no_grad()
    def update(self, stats):
        if len(stats) != 4:
            raise ValueError("Four local statistics required")
        for value in stats:
            synchronize_sum(value)
            if not torch.isfinite(value).all():
                raise FloatingPointError("Nonfinite global Memory statistics")
        g, n, sums, mass = stats
        if sums.shape != self.conditional_sum.shape or mass.shape != self.conditional_mass.shape:
            raise ValueError("Memory anchor schema mismatch")
        observed, active = n > 0, mass > 1e-8
        beta = float(self.ema_beta)
        self.global_sum[observed] = self.global_sum[observed] * beta + g[observed]
        self.global_mass[observed] = self.global_mass[observed] * beta + n[observed]
        self.global_count.add_(n.long())
        self.conditional_sum[active] = self.conditional_sum[active] * beta + sums[active]
        self.conditional_mass[active] = self.conditional_mass[active] * beta + mass[active]
        self.support_mass[active] = self.support_mass[active] * float(self.support_beta) + mass[active]
        self.observed_updates.add_(active.long())
        self.global_mean.copy_(self.global_sum / self.global_mass.clamp_min(1e-8)[:, None])
        self.conditional_mean.copy_(self.conditional_sum / self.conditional_mass.clamp_min(1e-8)[..., None])
        self.global_valid.copy_((self.global_mass > 1e-8) & (self.global_mean.norm(dim=-1) > 1e-6))
        self.conditional_valid.copy_((self.conditional_mass > 1e-8) & (self.conditional_mean.norm(dim=-1) > 1e-6))
        self.global_prototype.copy_(F.normalize(self.global_mean, dim=-1, eps=1e-8))
        self.conditional_prototype.copy_(F.normalize(self.conditional_mean, dim=-1, eps=1e-8))
        self.updates.add_(1)
        self.support_updates.add_(1)
        if not all(torch.isfinite(x).all() for x in (self.global_mean, self.conditional_mean, self.support_mass)):
            raise FloatingPointError("Nonfinite Memory state")

    def supported_residuals(self):
        delta = self.conditional_mean - self.global_mean[:, None, :]
        rho = self.support_mass / (self.support_mass + self.kappa)
        return delta, rho * self.conditional_valid.float()


class SceneSNR(nn.Module):
    """Exact accepted signal/(signal+noise) gate with dynamic anchor dimension."""
    def __init__(self, num_scenes=700, num_classes=16, channels=72, num_anchors=5,
                 min_scene_mass=32., min_scenes=10):
        super().__init__()
        self.Scenes, self.C, self.D, self.K = num_scenes, num_classes, channels, num_anchors
        if min(num_scenes, num_classes, channels, num_anchors, min_scene_mass, min_scenes) <= 0:
            raise ValueError("Invalid SceneSNR contract")
        shapes = {'scene_sum': (num_scenes, num_classes, num_anchors, channels),
                  'scene_mass': (num_scenes, num_classes, num_anchors),
                  'scene_global_sum': (num_scenes, num_classes, channels),
                  'scene_global_mass': (num_scenes, num_classes),
                  'delta': (num_classes, num_anchors, channels)}
        shapes.update({k: (num_classes, num_anchors) for k in ('variance', 'noise', 'signal', 'reliability')})
        for key, shape in shapes.items():
            self.register_buffer(key, torch.zeros(shape))
        self.register_buffer('scene_support', torch.zeros(num_classes, num_anchors, dtype=torch.int64))
        self.register_buffer('calibration_epoch', torch.tensor(0, dtype=torch.int64))
        self.register_buffer('min_scene_mass', torch.tensor(float(min_scene_mass)))
        self.register_buffer('min_scenes', torch.tensor(int(min_scenes)))

    @torch.no_grad()
    def reset_epoch(self):
        for key in ('scene_sum', 'scene_mass', 'scene_global_sum', 'scene_global_mass'):
            getattr(self, key).zero_()

    @torch.no_grad()
    def statistics(self, z, labels, r, scene, basis):
        good = (labels >= 0) & (labels < self.C)
        z, y, r, s = z[good].detach().float(), labels[good].long(), r[good], scene[good].long()
        if s.numel() and ((s < 0).any() or (s >= self.Scenes).any()):
            raise ValueError("SceneSNR accepts original Train scenes only")
        if len(basis.anchors) != self.K:
            raise ValueError("SceneSNR anchor dimension mismatch")
        ids, size = s * self.C + y, self.Scenes * self.C
        g, n = z.new_zeros(size, self.D), z.new_zeros(size)
        g.index_add_(0, ids, z)
        n.index_add_(0, ids, torch.ones_like(ids, dtype=z.dtype))
        a = basis(r)
        sums, mass = z.new_zeros(size, self.K, self.D), z.new_zeros(size, self.K)
        for k in range(self.K):
            sums[:, k].index_add_(0, ids, z * a[:, k, None])
            mass[:, k].index_add_(0, ids, a[:, k])
        return (g.reshape_as(self.scene_global_sum), n.reshape_as(self.scene_global_mass),
                sums.reshape_as(self.scene_sum), mass.reshape_as(self.scene_mass))

    @torch.no_grad()
    def update(self, stats):
        for name, value in zip(('scene_global_sum', 'scene_global_mass', 'scene_sum', 'scene_mass'), stats):
            synchronize_sum(value)
            if value.shape != getattr(self, name).shape or not torch.isfinite(value).all():
                raise ValueError("Invalid SceneSNR statistics")
            getattr(self, name).add_(value)

    @torch.no_grad()
    def calibrate(self, epoch):
        sums, mass = self.scene_sum.double(), self.scene_mass.double()
        g, n_global = self.scene_global_sum.double(), self.scene_global_mass.double()
        valid = (mass >= self.min_scene_mass) & (n_global[:, :, None] >= self.min_scene_mass)
        ds = sums / mass.clamp_min(1e-8)[..., None] - (g / n_global.clamp_min(1e-8)[..., None])[:, :, None, :]
        n = valid.sum(0)
        mean = (ds * valid[..., None]).sum(0) / n.clamp_min(1)[..., None]
        variance = (((ds - mean[None]).square().sum(-1)) * valid).sum(0) / (n - 1).clamp_min(1)
        noise, signal = variance / n.clamp_min(1), mean.square().sum(-1)
        eta = signal / (signal + noise + 1e-12)
        eta *= (n >= self.min_scenes) & (signal > 1e-12)
        for key, value in [('delta', mean), ('variance', variance), ('noise', noise), ('signal', signal), ('reliability', eta)]:
            if not torch.isfinite(value).all():
                raise FloatingPointError('Invalid SceneSNR ' + key)
            getattr(self, key).copy_(value.float())
        self.scene_support.copy_(n)
        self.calibration_epoch.fill_(int(epoch) + 1)
