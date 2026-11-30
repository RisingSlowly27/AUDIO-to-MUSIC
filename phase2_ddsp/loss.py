"""
Multi-Scale Spectral Loss for DDSP model training.
Compares audio waveforms across multiple temporal/frequency resolutions
using combined linear and log magnitude spectrogram distances.
"""

from typing import Dict, List, Tuple
import torch
import torch.nn as nn


class MultiScaleSpectralLoss(nn.Module):
    r"""
    Multi-Scale Spectral Loss across multiple FFT window sizes.
    Uses 75% overlap (hop_size = fft_size // 4) and Hann windowing.
    Combines:
    - Linear magnitude L1 loss: || |Y| - |\hat{Y}| ||_1
    - Log magnitude L1 loss: || log(|Y| + eps) - log(|\hat{Y}| + eps) ||_1
    """
    def __init__(
        self,
        fft_sizes: List[int] = [2048, 1024, 512, 256, 128, 64],
        alpha_linear: float = 1.0,
        alpha_log: float = 1.0,
        eps: float = 1e-5,
    ):
        super().__init__()
        self.fft_sizes = fft_sizes
        self.alpha_linear = alpha_linear
        self.alpha_log = alpha_log
        self.eps = eps

        # Pre-register Hann windows for each scale
        for s in fft_sizes:
            self.register_buffer(f"window_{s}", torch.hann_window(s))

    def forward(
        self,
        pred_audio: torch.Tensor,
        target_audio: torch.Tensor,
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        """
        Compute total multi-scale spectral loss.

        Parameters
        ----------
        pred_audio : torch.Tensor of shape (B, N)
        target_audio : torch.Tensor of shape (B, N)

        Returns
        -------
        total_loss : torch.Tensor (scalar)
        loss_dict  : Dict of loss breakdown per scale
        """
        device = pred_audio.device
        total_loss = torch.tensor(0.0, device=device, requires_grad=True)
        loss_dict: Dict[str, float] = {}

        for s in self.fft_sizes:
            hop = s // 4  # 75% overlap
            window = getattr(self, f"window_{s}").to(device)

            # Compute complex STFT
            # Shape: (B, freq_bins, frames)
            pred_stft = torch.stft(
                pred_audio,
                n_fft=s,
                hop_length=hop,
                win_length=s,
                window=window,
                return_complex=True,
            )
            target_stft = torch.stft(
                target_audio,
                n_fft=s,
                hop_length=hop,
                win_length=s,
                window=window,
                return_complex=True,
            )

            # Magnitude spectrograms
            pred_mag = torch.abs(pred_stft)
            target_mag = torch.abs(target_stft)

            # 1. Linear spectral loss (Mean L1)
            lin_loss = torch.mean(torch.abs(target_mag - pred_mag))

            # 2. Log spectral loss (Mean L1 in log space)
            log_loss = torch.mean(
                torch.abs(torch.log(target_mag + self.eps) - torch.log(pred_mag + self.eps))
            )

            scale_loss = self.alpha_linear * lin_loss + self.alpha_log * log_loss
            total_loss = total_loss + scale_loss

            loss_dict[f"scale_{s}_lin"] = float(lin_loss.detach().item())
            loss_dict[f"scale_{s}_log"] = float(log_loss.detach().item())
            loss_dict[f"scale_{s}_total"] = float(scale_loss.detach().item())

        loss_dict["total_loss"] = float(total_loss.detach().item())
        return total_loss, loss_dict
