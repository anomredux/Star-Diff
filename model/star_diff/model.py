"""Star-Diff: Residual Denoising Diffusion Model for H&E → IHC virtual staining.

Unofficial implementation of Star-Diff (arXiv 2508.02528, Computers in Biology
and Medicine, 2025), which applies the RDDM framework (Liu et al., CVPR 2024)
to the H&E-to-IHC virtual staining task.

=== Core Innovation ===

Standard DDPM adds only Gaussian noise to the clean image:
    x_t = √ᾱ_t · x_0 + √(1−ᾱ_t) · ε                              (DDPM)

Star-Diff (via RDDM) adds BOTH a deterministic restoration residual AND noise:
    x_t = x_0 + ᾱ_t · I_res + β̄_t · ε                             (Eq. 4)

where:
    x_0     = clean IHC target image
    I_res   = x_input - x_0 = H&E - IHC (the "restoration residual")
    ᾱ_t     = cumulative residual schedule (0 → 1, linearly decreasing per step)
    β̄_t     = cumulative noise schedule (0 → √sum_scale, linearly increasing)
    ε       ~ N(0, I) standard Gaussian noise

At t=T: x_T = x_0 + 1·I_res + β̄_T·ε = x_input + β̄_T·ε (noisy H&E).
This means the diffusion process starts from the clean IHC and transitions
toward a noisy version of the H&E input.

=== Dual U-Net Architecture ===

Two separate lightweight U-Nets predict the two components simultaneously:
    r_θ(x_t, t, x_input)  →  predicted I_res  (restoration / structural path)
    ε_θ(x_t, t, x_input)  →  predicted noise   (stochastic / variability path)

Both are conditioned on x_t and x_input (H&E) via channel concatenation.

=== Reverse Sampling (DDIM) ===

    x_{t-1} = x_t − Δα · r_θ − (β̄_t − √(β̄²_{t-1} − σ²)) · ε_θ + σ · z

where Δα = ᾱ_t − ᾱ_{t-1}, and σ² controls stochasticity (σ=0 for DDIM).
At the final step (t_next < 0), we directly return the predicted x_0.

Reference implementation: https://github.com/nachifur/RDDM (MIT License)
Reference paper: https://arxiv.org/abs/2508.02528
"""

from __future__ import annotations

import itertools
from functools import partial

import torch
import torch.nn as nn
import torch.nn.functional as F
from tqdm.autonotebook import tqdm

from model.diffusion_core.unet import Unet

# ---------------------------------------------------------------------------
# Schedule generation
# ---------------------------------------------------------------------------


def gen_coefficients(
    timesteps: int,
    schedule: str = "increased",
    sum_scale: float = 1.0,
) -> torch.Tensor:
    """Generate per-step diffusion coefficients that sum to ``sum_scale``.

    RDDM uses two independent linear schedules:
    - "decreased" for α_t: large steps early (fast structural change), small
      steps late. Cumulative sum ᾱ_T = sum_scale (typically 1.0).
    - "increased" for β²_t: small noise early, large noise late. Cumulative
      sum β̄²_T = sum_scale (controls total noise level).

    The linear ramp is normalized so that coefficients sum to exactly 1.0
    before scaling by ``sum_scale``.

    Args:
        timesteps: Number of diffusion steps T.
        schedule: "decreased" (large→small) or "increased" (small→large).
        sum_scale: Target total sum of the coefficients.

    Returns:
        Tensor of shape [T] with per-step coefficients.
    """
    # Linear ramp: [1, 2, 3, ..., T]
    x = torch.linspace(1, timesteps, timesteps, dtype=torch.float64)
    # Normalize so that sum = 1.0: each coeff = i / (T*(T+1)/2)
    scale = 0.5 * timesteps * (timesteps + 1)
    if schedule == "decreased":
        # Flip so that early steps have large coefficients
        x = torch.flip(x, dims=[0])
    coeffs = x / scale
    assert abs(coeffs.sum().item() - 1.0) < 1e-10, "Coefficients must sum to 1"
    return coeffs * sum_scale


# ---------------------------------------------------------------------------
# Helper: extract schedule value at timestep t
# ---------------------------------------------------------------------------


def extract(a: torch.Tensor, t: torch.Tensor, x_shape: tuple) -> torch.Tensor:
    """Index into schedule tensor ``a`` at timestep ``t`` and reshape for
    broadcasting against a tensor of shape ``x_shape``.

    Args:
        a: 1D schedule tensor of shape [T].
        t: Batch of integer timesteps, shape [B].
        x_shape: Shape of the target tensor (e.g., [B, C, H, W]).

    Returns:
        Tensor of shape [B, 1, 1, 1] (or matching x_shape dims).
    """
    b, *_ = t.shape
    out = a.gather(-1, t)
    return out.reshape(b, *((1,) * (len(x_shape) - 1)))


# ===========================================================================
# Star-Diff Model
# ===========================================================================


class StarDiffModel(nn.Module):
    """Star-Diff: dual-path residual denoising diffusion for virtual staining.

    This model manages two lightweight UNets (residual and noise predictors),
    the RDDM schedule, and the forward/reverse diffusion processes.

    The ``forward()`` and ``sample()`` methods match the interface expected by
    the ``StarDiffRunner``, matching the interface it expects.

    Config parameters (under ``model.BB.params``):
        num_timesteps: Total diffusion steps T (default 1000).
        sum_scale: β̄²_T, controls total noise injection (default 1.0).
        sample_step: Number of DDIM sampling steps (default 10).
        ddim_sampling_eta: DDIM stochasticity (0=deterministic, 1=DDPM).
        loss_type: "l1" or "l2" (default "l1", per RDDM).
        UNetParams: Dict with UNet hyperparameters.
            dim: Base channel count (default 64).
            dim_mults: Channel multipliers per level (default (1,2,4,8)).
            channels: Image channels (default 3).
            condition_channels: Condition image channels (default 3).
            resnet_block_groups: GroupNorm groups (default 8).
    """

    def __init__(self, model_config):
        super().__init__()
        self.model_config = model_config
        model_params = model_config.BB.params

        # ------------------------------------------------------------------ #
        # Diffusion hyperparameters
        # ------------------------------------------------------------------ #

        # Total number of diffusion steps T. At training time, t is sampled
        # uniformly from [0, T-1]. Larger T means finer-grained schedule but
        # doesn't affect sampling speed (DDIM subsamples).
        self.num_timesteps = model_params.num_timesteps

        # β̄²_T: total cumulative noise variance at t=T. Controls how much
        # stochastic noise is injected at the endpoint of the forward process.
        # RDDM uses sum_scale=0.01 for restoration tasks (condition=True) and
        # sum_scale=1.0 for unconditional generation. Virtual staining is a
        # restoration task, so 0.01 is the correct default.
        self.sum_scale = getattr(model_params, "sum_scale", 0.01)

        # Number of DDIM sampling steps (subset of the full T steps).
        # RDDM restoration tasks typically use 2-10 steps.
        self.sampling_timesteps = getattr(model_params, "sample_step", 10)

        # DDIM eta: 0 = fully deterministic sampling, 1 = equivalent to DDPM.
        # For virtual staining, eta=0 gives reproducible outputs; eta>0
        # enables multi-sample diversity for uncertainty estimation.
        self.ddim_sampling_eta = getattr(model_params, "ddim_sampling_eta", 0.0)

        # Loss function: L1 (RDDM default) or L2.
        self.loss_type = model_params.loss_type

        # Image spatial resolution (must match UNet expectations).
        self.image_size = model_params.UNetParams.image_size

        # ------------------------------------------------------------------ #
        # Register RDDM schedules as buffers (not parameters)
        # ------------------------------------------------------------------ #
        self.register_schedule()

        # ------------------------------------------------------------------ #
        # Dual U-Nets
        # ------------------------------------------------------------------ #
        # Star-Diff uses two SEPARATE UNets (not weight-shared):
        #   res_net:   predicts the restoration residual r_θ ≈ I_res = H&E - IHC
        #   noise_net: predicts the added Gaussian noise ε_θ ≈ ε
        #
        # Both receive the same input: [x_t; x_input] concatenated along
        # the channel dimension (6 channels for RGB→RGB).
        #
        # The UNet architecture is the lightweight lucidrains variant (NOT the
        # OpenAI/ADM UNet). Key features: weight-standardized convolutions,
        # linear attention at every level, full attention only at the bottleneck.

        unet_params = vars(model_params.UNetParams).copy()
        # Remove non-UNet keys that may be in the config namespace
        for key in ["image_size", "condition_key"]:
            unet_params.pop(key, None)

        self.res_net = Unet(**unet_params)  # Restoration residual predictor
        self.noise_net = Unet(**unet_params)  # Noise predictor

    # ====================================================================== #
    # Schedule registration
    # ====================================================================== #

    def register_schedule(self):
        """Pre-compute and register the RDDM diffusion schedules as buffers.

        Two independent schedules control the forward process:

        1. Alpha schedule (residual):
           - Per-step: α_t, linearly DECREASING (large changes early, fine
             adjustments late — coarse-to-fine restoration).
           - Cumulative: ᾱ_t = Σ_{i=1}^{t} α_i, monotonically increasing
             from 0 to 1. At t=T, the full residual I_res is added.

        2. Beta² schedule (noise):
           - Per-step: β²_t, linearly INCREASING (low noise early when the
             signal is still clean, more noise late for diversity).
           - Cumulative: β̄²_t = Σ_{i=1}^{t} β²_i, from 0 to sum_scale.
           - β̄_t = √(β̄²_t), the noise standard deviation.

        These schedules are registered as non-learnable buffers so they
        automatically move to the correct device with the model.
        """
        T = self.num_timesteps

        # --- Alpha (residual) schedule ---
        # Decreasing: α_1 > α_2 > ... > α_T, sum = 1.0
        alphas = gen_coefficients(T, schedule="decreased", sum_scale=1.0)
        # Cumulative sum: ᾱ_t increases from ~0 to 1.0
        alphas_cumsum = alphas.cumsum(dim=0).clip(0, 1)

        # --- Beta² (noise) schedule ---
        # Increasing: β²_1 < β²_2 < ... < β²_T, sum = sum_scale
        betas2 = gen_coefficients(T, schedule="increased", sum_scale=self.sum_scale)
        # Cumulative sum: β̄²_t increases from ~0 to sum_scale
        betas2_cumsum = betas2.cumsum(dim=0).clip(0, self.sum_scale)
        # β̄_t = √(β̄²_t): the noise std at each timestep
        betas_cumsum = torch.sqrt(betas2_cumsum)

        # Previous-step cumulative noise (for posterior variance computation).
        # Pad with 1.0 to match RDDM convention (boundary condition at t=0).
        betas2_cumsum_prev = F.pad(betas2_cumsum[:-1], (1, 0), value=1.0)

        # Posterior variance: σ²_t = β²_t · β̄²_{t-1} / β̄²_t
        # Used for stochastic (DDPM) sampling; zero when eta=0 (DDIM).
        posterior_variance = (
            betas2 * betas2_cumsum_prev / betas2_cumsum.clamp(min=1e-20)
        )
        posterior_variance[0] = 0  # No variance at t=0

        # Register all as float32 buffers
        to_torch = partial(torch.tensor, dtype=torch.float32)
        self.register_buffer("alphas", to_torch(alphas.numpy()))
        self.register_buffer("alphas_cumsum", to_torch(alphas_cumsum.numpy()))
        self.register_buffer("betas2", to_torch(betas2.numpy()))
        self.register_buffer("betas2_cumsum", to_torch(betas2_cumsum.numpy()))
        self.register_buffer("betas_cumsum", to_torch(betas_cumsum.numpy()))
        self.register_buffer("posterior_variance", to_torch(posterior_variance.numpy()))

    # ====================================================================== #
    # Forward process
    # ====================================================================== #

    def q_sample(
        self,
        x_start: torch.Tensor,
        x_res: torch.Tensor,
        t: torch.Tensor,
        noise: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Apply the RDDM forward process to produce noisy image x_t.

        Forward equation (Eq. 4 in Star-Diff paper):
            x_t = x_0 + ᾱ_t · I_res + β̄_t · ε

        This adds two components to the clean image x_0:
        1. ᾱ_t · I_res: deterministic structural shift toward H&E
        2. β̄_t · ε: stochastic noise for modeling variability

        Args:
            x_start: Clean IHC target image x_0, shape [B, 3, H, W].
            x_res: Restoration residual I_res = x_input - x_0, shape [B, 3, H, W].
            t: Timestep indices, shape [B].
            noise: Optional pre-sampled Gaussian noise.

        Returns:
            Noisy image x_t, shape [B, 3, H, W].
        """
        if noise is None:
            noise = torch.randn_like(x_start)
        return (
            x_start
            + extract(self.alphas_cumsum, t, x_start.shape) * x_res
            + extract(self.betas_cumsum, t, x_start.shape) * noise
        )

    def predict_x0_from_res_noise(
        self,
        x_t: torch.Tensor,
        t: torch.Tensor,
        pred_res: torch.Tensor,
        pred_noise: torch.Tensor,
    ) -> torch.Tensor:
        """Invert the forward process to recover x_0 from predictions.

        From: x_t = x_0 + ᾱ_t · I_res + β̄_t · ε
        We get: x_0 = x_t − ᾱ_t · r_θ − β̄_t · ε_θ

        This is used both during training (to monitor reconstruction quality)
        and during sampling (to compute the predicted clean image).

        Args:
            x_t: Noisy image at timestep t.
            t: Timestep indices, shape [B].
            pred_res: Predicted residual r_θ(x_t, t).
            pred_noise: Predicted noise ε_θ(x_t, t).

        Returns:
            Predicted clean image x_0, shape [B, 3, H, W].
        """
        return (
            x_t
            - extract(self.alphas_cumsum, t, x_t.shape) * pred_res
            - extract(self.betas_cumsum, t, x_t.shape) * pred_noise
        )

    # ====================================================================== #
    # Training loss
    # ====================================================================== #

    @property
    def _loss_fn(self):
        """Return the pixel-level loss function (L1 or L2)."""
        if self.loss_type == "l1":
            return F.l1_loss
        elif self.loss_type == "l2":
            return F.mse_loss
        else:
            raise ValueError(f"invalid loss type {self.loss_type}")

    def p_losses(
        self,
        x_start: torch.Tensor,
        x_input: torch.Tensor,
        t: torch.Tensor,
        noise: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, dict]:
        """Compute training loss for the dual U-Net.

        Training objective (RDDM Eq. 11, Star-Diff implicit):
            L = L1(r_θ(x_t, t), I_res) + L1(ε_θ(x_t, t), ε)

        Both losses are weighted equally (sum, not average). The residual
        predictor learns the deterministic H&E→IHC structural transformation,
        while the noise predictor learns the stochastic component.

        Args:
            x_start: Clean IHC target image, shape [B, 3, H, W], range [-1, 1].
            x_input: H&E condition image, shape [B, 3, H, W], range [-1, 1].
            t: Randomly sampled timesteps, shape [B].
            noise: Optional pre-sampled noise for reproducibility.

        Returns:
            loss: Scalar training loss.
            log_dict: Dictionary with monitoring values (detached).
        """
        if noise is None:
            noise = torch.randn_like(x_start)

        # Compute the restoration residual: I_res = H&E - IHC
        # This is the "structural gap" that the residual UNet must predict.
        x_res = x_input - x_start

        # Apply forward process to get noisy image x_t
        x_t = self.q_sample(x_start, x_res, t, noise)

        # --- Dual U-Net predictions ---
        # Both UNets receive the same inputs: noisy image x_t and condition x_input
        # (concatenated along channel dim inside the UNet's forward method).
        pred_res = self.res_net(x_t, time=t, x_cond=x_input)  # r_θ → I_res
        pred_noise = self.noise_net(x_t, time=t, x_cond=x_input)  # ε_θ → noise

        # --- Loss computation ---
        # L1 loss on both predictions (RDDM default, equal weight)
        loss_res = self._loss_fn(pred_res, x_res)
        loss_noise = self._loss_fn(pred_noise, noise)
        loss = loss_res + loss_noise

        # --- Monitoring: reconstruct x_0 for visualization ---
        x0_recon = self.predict_x0_from_res_noise(x_t, t, pred_res, pred_noise)

        log_dict = {
            "loss": loss,
            "loss_res": loss_res.detach(),
            "loss_noise": loss_noise.detach(),
            "x0_recon": x0_recon,
        }

        return loss, log_dict

    def forward(self, x, y, context=None):
        """Training forward pass. Called by StarDiffRunner.loss_fn().

        Standard training interface (target, condition):
            x = IHC target image (x_start)
            y = H&E condition image (x_input)

        Samples a random timestep t ~ Uniform(0, T-1) for each batch element,
        then computes the dual-UNet loss.

        Args:
            x: Target IHC image, shape [B, 3, H, W], range [-1, 1].
            y: Condition H&E image, shape [B, 3, H, W], range [-1, 1].
            context: Unused (kept for API compatibility).

        Returns:
            loss: Scalar training loss.
            log_dict: Monitoring dictionary.
        """
        b, c, h, w = x.shape
        assert (
            h == self.image_size and w == self.image_size
        ), f"height and width of image must be {self.image_size}"
        t = torch.randint(0, self.num_timesteps, (b,), device=x.device).long()
        return self.p_losses(x, y, t)

    # ====================================================================== #
    # Reverse process (DDIM sampling)
    # ====================================================================== #

    @torch.no_grad()
    def ddim_sample(
        self,
        x_input: torch.Tensor,
        clip_denoised: bool = True,
        eta_override: float | None = None,
    ) -> torch.Tensor:
        """DDIM reverse sampling for restoration.

        Starting point: x_T = x_input + √sum_scale · ε  (noisy H&E)
        End point: x_0 ≈ IHC prediction

        The sampling iterates through a subsampled set of timesteps (DDIM)
        and at each step subtracts the predicted residual and noise:

            x_{t-1} = x_t − Δα · r_θ − (β̄_t − √(β̄²_{t-1} − σ²)) · ε_θ + σ · z

        where:
            Δα = ᾱ_t − ᾱ_{t-1}  (residual step size)
            σ² = eta · (Δβ² · β̄²_{t-1} / β̄²_t)  (stochastic component)
            z ~ N(0, I)  (only added when eta > 0)

        At the final step (time_next < 0), we directly return x_0 predicted
        from the full inversion formula.

        Args:
            x_input: Condition H&E image [B, 3, H, W], range [-1, 1].
            clip_denoised: Whether to clip predicted x_0 to [-1, 1].
            eta_override: Override DDIM eta for this call (for uncertainty sweep).

        Returns:
            Generated IHC image [B, 3, H, W], range [-1, 1].
        """
        b = x_input.shape[0]
        device = x_input.device
        eta = eta_override if eta_override is not None else self.ddim_sampling_eta

        # --- Initialize: x_T = x_input + √sum_scale · noise ---
        # This is the noisy version of the H&E input that the reverse
        # process will gradually denoise into an IHC prediction.
        img = x_input + (self.sum_scale**0.5) * torch.randn_like(x_input)

        # --- DDIM time schedule ---
        # Subsample self.sampling_timesteps evenly-spaced steps from [0, T-1].
        # E.g., T=1000, sampling_timesteps=10 → steps at [0, 100, 200, ..., 900, 999]
        # The "-1" start ensures the last step returns x_0 directly.
        times = torch.linspace(
            -1, self.num_timesteps - 1, steps=self.sampling_timesteps + 1
        )
        times = list(reversed(times.int().tolist()))
        time_pairs = list(zip(times[:-1], times[1:]))  # [(999, 899), (899, 799), ...]

        maybe_clip = (lambda x: x.clamp(-1.0, 1.0)) if clip_denoised else (lambda x: x)

        for time, time_next in tqdm(
            time_pairs, desc="DDIM sampling", total=len(time_pairs)
        ):
            t = torch.full((b,), time, device=device, dtype=torch.long)

            # --- Dual UNet predictions ---
            pred_res = maybe_clip(self.res_net(img, time=t, x_cond=x_input))
            pred_noise = self.noise_net(img, time=t, x_cond=x_input)

            # Predict clean image x_0 from current x_t and predictions
            x_start = self.predict_x0_from_res_noise(img, t, pred_res, pred_noise)
            x_start = maybe_clip(x_start)

            # If this is the last step, return x_0 directly
            if time_next < 0:
                img = x_start
                continue

            # --- DDIM update coefficients ---
            # Residual step: how much of I_res to subtract
            alpha_cumsum = self.alphas_cumsum[time]
            alpha_cumsum_next = self.alphas_cumsum[time_next]
            delta_alpha = alpha_cumsum - alpha_cumsum_next

            # Noise step: how much of ε to subtract
            betas2_cumsum_t = self.betas2_cumsum[time]
            betas2_cumsum_next = self.betas2_cumsum[time_next]
            delta_betas2 = betas2_cumsum_t - betas2_cumsum_next
            betas_cumsum_t = self.betas_cumsum[time]

            # Stochastic component (σ²): 0 when eta=0 (deterministic DDIM)
            sigma2 = eta * (
                delta_betas2 * betas2_cumsum_next / betas2_cumsum_t.clamp(min=1e-20)
            )

            noise = 0 if eta == 0 else torch.randn_like(img)

            # --- DDIM reverse step ---
            # x_{t-1} = x_t
            #           − Δα · r_θ                         (subtract residual)
            #           − (β̄_t − √(β̄²_{t-1} − σ²)) · ε_θ (subtract noise)
            #           + σ · z                             (inject fresh noise)
            img = (
                img
                - delta_alpha * pred_res
                - (betas_cumsum_t - (betas2_cumsum_next - sigma2).clamp(min=0).sqrt())
                * pred_noise
                + sigma2.sqrt() * noise
            )

        return img

    @torch.no_grad()
    def sample(
        self,
        y,
        context=None,
        clip_denoised=True,
        sample_mid_step=False,
        record_trajectory=False,
        return_uncertainty=False,
        eta_override=None,
    ):
        """Public sampling API. Called by StarDiffRunner.sample().

        This wraps ``ddim_sample()`` with the same function signature as
        the runner's expected sampling interface.

        Args:
            y: Condition H&E image, shape [B, 3, H, W], range [-1, 1].
            clip_denoised: Clip predicted x_0 to [-1, 1].
            eta_override: Override eta for this call. Enables multi-sample
                          diversity without retraining (eta>0 → stochastic).

        Returns:
            Generated IHC image [B, 3, H, W], range [-1, 1].
        """
        return self.ddim_sample(
            y, clip_denoised=clip_denoised, eta_override=eta_override
        )

    # ====================================================================== #
    # Utilities
    # ====================================================================== #

    def apply(self, weight_init):
        """Apply weight initialization to both UNets."""
        self.res_net.apply(weight_init)
        self.noise_net.apply(weight_init)
        return self

    def get_parameters(self):
        """Return all trainable parameters from both UNets."""
        return itertools.chain(self.res_net.parameters(), self.noise_net.parameters())
