"""Forward-only pooled BN statistics; parameters and non-BN modes untouched."""
import torch
from torch import nn


class PooledMoments:
    def __init__(self):
        self.count=0;self.batches=0;self.mean=None;self.m2=None

    def update(self,x):
        dims=(0,*range(2,x.ndim))
        var,mean=torch.var_mean(x.detach().float(),dim=dims,correction=0)
        var=var.double().cpu();mean=mean.double().cpu()
        n=x.numel()//x.shape[1]
        if self.count==0:self.mean=mean;self.m2=var*n
        else:
            delta=mean-self.mean;total=self.count+n
            self.m2+=var*n+delta.square()*(self.count*n/total)
            self.mean+=delta*(n/total)
        self.count+=n;self.batches+=1

    def variance(self):
        if self.count<2:raise ValueError('Insufficient BN calibration observations')
        return self.m2/(self.count-1)


def recalibrate_bn(model,batches,forward):
    """One pass: BN uses batch statistics, others eval; swap pooled input moments.

    Population aggregation is weighted by actual activation count, including
    varying physical widths/partial batches. Variance includes between-batch
    mean differences. Padding is included just as in ordinary inference BN.
    Deeper-layer inputs are generated with upstream batch-mode BN (AdaBN),
    not an iterative solution for final inference-mode activation moments.
    """
    layers={n:m for n,m in model.named_modules() if isinstance(m,nn.modules.batchnorm._BatchNorm)}
    if not layers:raise ValueError('No BN layers to calibrate')
    if any(not m.track_running_stats for m in layers.values()):raise ValueError('Tracked BN statistics required')
    modes={n:m.training for n,m in model.named_modules()};momenta={n:m.momentum for n,m in layers.items()}
    moments={n:PooledMoments() for n in layers};hooks=[]
    try:
        model.eval()
        for name,layer in layers.items():
            # Avoid recursively enabling dropout children in fused BN/activation.
            layer.training=True;layer.momentum=0.
            hooks.append(layer.register_forward_pre_hook(lambda m,args,n=name:moments[n].update(args[0])))
        with torch.no_grad():
            for batch in batches:forward(model,batch)
        if any(v.count<2 for v in moments.values()):raise ValueError('Unvisited or insufficiently calibrated BN layer')
        with torch.no_grad():
            for name,layer in layers.items():
                stats=moments[name]
                layer.running_mean.copy_(stats.mean.to(layer.running_mean))
                layer.running_var.copy_(stats.variance().to(layer.running_var))
                layer.num_batches_tracked.fill_(stats.batches)
        return {n:dict(activation_count=s.count,batches=s.batches) for n,s in moments.items()}
    finally:
        for hook in hooks:hook.remove()
        for n,layer in layers.items():layer.momentum=momenta[n]
        for n,layer in model.named_modules():layer.training=modes[n]


def freeze_all_bn_eval(model):
    """Put all BatchNorm layers into eval() mode so running stats stay frozen."""
    bns = []
    for name, module in model.named_modules():
        if isinstance(module, nn.modules.batchnorm._BatchNorm):
            module.eval()
            bns.append((name, module))
    return bns


def snapshot_bn_buffers(model):
    """Return a CPU clone of every BatchNorm running buffer (mean, var, num_batches_tracked)."""
    snaps = {}
    for name, module in model.named_modules():
        if isinstance(module, nn.modules.batchnorm._BatchNorm):
            for bname, buf in module.named_buffers(recurse=False):
                snaps[f'{name}.{bname}'] = buf.detach().cpu().clone()
    return snaps


def verify_bn_buffers_identical(model, baseline):
    """Assert every BatchNorm buffer matches baseline bit-for-bit."""
    current = snapshot_bn_buffers(model)
    if set(current.keys()) != set(baseline.keys()):
        raise RuntimeError('BN buffer key set changed during training')
    for k, v0 in baseline.items():
        if not torch.equal(current[k], v0):
            raise RuntimeError(f'BN buffer mutated: {k}')
    return len(current)


def audit_live_bn_buffers(model, baseline, *, strict_finite: bool = True):
    """Audit BatchNorm running buffers after an explicitly unfrozen-BN phase.

    Verifies finite means/variances and strictly positive variances (`running_var > 0`),
    and reports exact delta statistics vs `baseline` without enforcing frozen bit-identity.
    """
    current = snapshot_bn_buffers(model)
    if set(current.keys()) != set(baseline.keys()):
        raise RuntimeError('BN buffer key set changed during live-BN training')
    changed = 0
    nonfinite = 0
    degenerate_var = 0
    max_mean_abs_delta = 0.0
    max_var_rel_delta = 0.0
    max_batches_tracked = 0
    for k, v in current.items():
        v0 = baseline[k]
        if not torch.equal(v, v0):
            changed += 1
        if v.is_floating_point():
            if not torch.isfinite(v).all():
                nonfinite += 1
            if k.endswith('.running_mean'):
                d = float((v.float() - v0.float()).abs().max().item()) if v.numel() else 0.0
                if d > max_mean_abs_delta:
                    max_mean_abs_delta = d
            elif k.endswith('.running_var'):
                if (v <= 0).any():
                    degenerate_var += 1
                denom = v0.float().abs().clamp_min(1e-6)
                rd = float(((v.float() - v0.float()).abs() / denom).max().item()) if v.numel() else 0.0
                if rd > max_var_rel_delta:
                    max_var_rel_delta = rd
        elif k.endswith('.num_batches_tracked'):
            bt = int(v.item()) if v.numel() == 1 else 0
            if bt > max_batches_tracked:
                max_batches_tracked = bt
    if strict_finite and (nonfinite > 0 or degenerate_var > 0):
        raise RuntimeError(
            f'Live-BN safety failure: nonfinite_buffers={nonfinite}, degenerate_var_buffers={degenerate_var}'
        )
    return {
        'bn_buffers_total': len(current),
        'bn_buffers_changed': changed,
        'bn_nonfinite_count': nonfinite,
        'bn_degenerate_var_count': degenerate_var,
        'max_mean_abs_delta': round(max_mean_abs_delta, 6),
        'max_var_rel_delta': round(max_var_rel_delta, 6),
        'max_num_batches_tracked': max_batches_tracked,
    }


@torch.no_grad()
def swap_bn_running_buffers_in_memory(
    target_model: nn.Module,
    donor_model: nn.Module,
    *,
    expected_bn_modules: int | None = 49,
    expected_bn_buffers: int | None = 147,
) -> dict:
    """In-memory diagnostic swap of ONLY BatchNorm running buffers (`running_mean`, `running_var`, `num_batches_tracked`).

    Never touches BN affine parameters (`weight`/`bias`) or any non-BN parameters/buffers.
    Verifies bit-identity of every non-BN tensor to `target_model`'s pre-swap state and every
    swapped BN buffer to `donor_model`'s buffers.
    """
    target_bns = {
        name: mod for name, mod in target_model.named_modules() if isinstance(mod, nn.modules.batchnorm._BatchNorm)
    }
    donor_bns = {
        name: mod for name, mod in donor_model.named_modules() if isinstance(mod, nn.modules.batchnorm._BatchNorm)
    }
    if set(target_bns.keys()) != set(donor_bns.keys()):
        raise ValueError("Target and donor BatchNorm module sets do not match")
    if expected_bn_modules is not None and len(target_bns) != expected_bn_modules:
        raise ValueError(f"Expected {expected_bn_modules} BN modules, found {len(target_bns)}")

    allowed_bufs = ("running_mean", "running_var", "num_batches_tracked")
    swapped_keys: set[str] = set()
    pre_target_state = {k: v.detach().cpu().clone() for k, v in target_model.state_dict().items()}
    donor_state = {k: v.detach().cpu().clone() for k, v in donor_model.state_dict().items()}

    for name, t_mod in target_bns.items():
        d_mod = donor_bns[name]
        for bname in allowed_bufs:
            t_buf = getattr(t_mod, bname, None)
            d_buf = getattr(d_mod, bname, None)
            if t_buf is None or d_buf is None:
                raise ValueError(f"Missing BN buffer {name}.{bname}")
            t_buf.copy_(d_buf.detach().to(device=t_buf.device, dtype=t_buf.dtype))
            swapped_keys.add(f"{name}.{bname}")

    if expected_bn_buffers is not None and len(swapped_keys) != expected_bn_buffers:
        raise ValueError(f"Expected {expected_bn_buffers} swapped BN buffers, got {len(swapped_keys)}")

    post_state = {k: v.detach().cpu().clone() for k, v in target_model.state_dict().items()}
    non_bn_verified = 0
    swapped_verified = 0
    for k, post_v in post_state.items():
        if k in swapped_keys:
            if not torch.equal(post_v, donor_state[k]):
                raise RuntimeError(f"Swapped BN buffer {k} does not match donor bit-identically")
            swapped_verified += 1
        else:
            if not torch.equal(post_v, pre_target_state[k]):
                raise RuntimeError(f"Non-BN tensor {k} was unexpectedly mutated during BN buffer swap")
            non_bn_verified += 1

    return {
        "bn_modules_swapped": len(target_bns),
        "bn_buffers_swapped": swapped_verified,
        "non_bn_tensors_verified_identical": non_bn_verified,
        "total_state_tensors": len(post_state),
    }
