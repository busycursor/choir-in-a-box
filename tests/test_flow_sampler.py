import math

import torch

from chorale import flow_sampler


class Decay:
    """A stand-in for SoulX's flow model: the flow is -x, whatever the score, so a sample's
    end is its start times e^-1, and an integrator's error can be read off exactly."""
    mel_dim = 4

    def diff_estimator(self, x, t, cond, mask):
        return -x


def run(steps, step_fn):
    torch.manual_seed(0)
    cond, prompt = torch.zeros(1, 13, 8), torch.zeros(1, 3, 4)
    return step_fn(Decay(), cond, prompt, n_timesteps=steps, cfg=0)


def euler(self, cond, prompt, n_timesteps, cfg):
    """SoulX's own step, for comparison."""
    x = torch.randn((1, cond.shape[1] - prompt.shape[1], self.mel_dim)); h = 1 / n_timesteps
    for i in range(n_timesteps):
        x = x + h * self.diff_estimator(torch.cat([prompt, x], 1), None, cond, None)[:, prompt.shape[1]:]
    return x


def test_shape_is_the_target_frames():
    assert run(8, flow_sampler.midpoint_sampler).shape == (1, 10, 4)


def test_midpoint_is_far_closer_than_euler():
    torch.manual_seed(0); start = torch.randn(1, 10, 4)
    exact = start * math.exp(-1)
    mid = (run(16, flow_sampler.midpoint_sampler) - exact).abs().max()
    eul = (run(16, euler) - exact).abs().max()
    assert mid < eul / 10
    assert mid < 1e-3


def test_guidance_off_and_on_agree_when_the_score_changes_nothing():
    torch.manual_seed(0)
    a = flow_sampler.midpoint_sampler(Decay(), torch.zeros(1, 13, 8), torch.zeros(1, 3, 4), n_timesteps=8, cfg=0)
    torch.manual_seed(0)
    b = flow_sampler.midpoint_sampler(Decay(), torch.zeros(1, 13, 8), torch.zeros(1, 3, 4), n_timesteps=8, cfg=3)
    assert torch.allclose(a, b, atol=1e-5)
