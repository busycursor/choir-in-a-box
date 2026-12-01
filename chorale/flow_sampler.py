"""SoulX-Singer's spectrogram sampler with midpoint steps.

SoulX makes a spectrogram by integrating a flow from noise, in fixed steps.
Its own sampler (FlowMatchingTransformer.reverse_diffusion) takes Euler
steps; under guidance they overshoot, and the overshoot is heard as a fast
flutter, little dropouts, on every held note. Lower guidance, more steps and
this second-order step each slowed it; soulx_render.py puts this in SoulX's
place. Same guidance and rescale as SoulX's; torch only, so it is tested
without SoulX installed.
"""
import torch


def midpoint_sampler(self, cond, prompt, x_mask=None, prompt_mask=None, n_timesteps=10, cfg=1.0, rescale_cfg=0.75):
    """Stands in for FlowMatchingTransformer.reverse_diffusion (self is that model). Each step
    takes the flow at its start, goes half a step, and steps the whole way with the flow there."""
    h = 1.0 / n_timesteps
    P = prompt.shape[1]
    T = cond.shape[1] - P
    x_mask = torch.ones(cond.shape[0], T).to(cond.device) if x_mask is None else x_mask
    prompt_mask = torch.ones(cond.shape[0], P).to(cond.device) if prompt_mask is None else prompt_mask
    mask = torch.cat([prompt_mask, x_mask], dim=1)

    def flow(xt, tv):
        t = tv * torch.ones(xt.shape[0], dtype=xt.dtype, device=xt.device)
        f = self.diff_estimator(torch.cat([prompt, xt], dim=1), t, cond, mask)[:, P:, :]
        if cfg > 0:
            u = self.diff_estimator(xt, t, torch.zeros_like(cond)[:, : xt.shape[1], :], x_mask)
            sd = f.std()
            g = f + cfg * (f - u)
            f = rescale_cfg * (g * sd / g.std()) + (1 - rescale_cfg) * g
        return f

    xt = torch.randn((cond.shape[0], T, self.mel_dim), dtype=cond.dtype, device=cond.device)
    for i in range(n_timesteps):
        k1 = flow(xt, i * h)
        xt = xt + h * flow(xt + 0.5 * h * k1, (i + 0.5) * h)
    return xt
