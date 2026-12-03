"""Spatial policies for Apple RL. Keep this module next to train.py when loading models."""
import math
import torch
from torch import nn
from torch.nn import functional as F
from stable_baselines3.common.torch_layers import BaseFeaturesExtractor
from sb3_contrib.common.maskable.policies import MaskableActorCriticPolicy
from game import ROWS, COLS, RECTS, ACTION_COUNT

CHANNELS = 32
CELLS = ROWS * COLS
FEATURES = (CHANNELS + 1) * CELLS


class AppleCNN(BaseFeaturesExtractor):
    """Preserve spatial resolution; also retain raw board for rectangle metadata."""
    def __init__(self, observation_space):
        super().__init__(observation_space, features_dim=FEATURES)
        self.cnn = nn.Sequential(
            nn.Conv2d(10, 32, 3, padding=1), nn.ReLU(),
            nn.Conv2d(32, 64, 3, padding=1), nn.ReLU(),
            nn.Conv2d(64, CHANNELS, 3, padding=1), nn.ReLU(),
        )
        self.register_buffer('digits', torch.arange(10, dtype=torch.float32).view(1, 10, 1, 1))

    def forward(self, observations):
        board = (observations * self.digits).sum(dim=1, keepdim=True)
        spatial = self.cnn(observations)
        return torch.cat((spatial.flatten(1), board.flatten(1)), dim=1)


def integral(x):
    return F.pad(x.cumsum(-2).cumsum(-1), (1, 0, 1, 0))


def rect_sum(p, r, c, b, d):
    # p: [batch, rows+1, cols+1]; outputs [batch, rectangles]
    return p[:, b+1, d+1] - p[:, r, d+1] - p[:, b+1, c] + p[:, r, c]


def roi_sum(p, batch, r, c, b, d):
    # p: [batch, rows+1, cols+1, channels]; one result per selected ROI
    return p[batch, b+1, d+1] - p[batch, r, d+1] - p[batch, b+1, c] + p[batch, r, c]


class SharedActionScorer(nn.Module):
    """One MLP scores each legal rectangle; scatter back to stable action IDs."""
    def __init__(self):
        super().__init__()
        self.register_buffer('rects', torch.as_tensor(RECTS.astype('int64')))
        # Global mean, rectangle mean, surrounding ring mean, four geometry/count features.
        self.scorer = nn.Sequential(nn.Linear(3 * CHANNELS + 4, 128), nn.ReLU(),
                                    nn.Linear(128, 64), nn.ReLU(), nn.Linear(64, 1))

    def valid_mask(self, board):
        r, c, b, d = self.rects.T
        p = integral(board)
        return ((rect_sum(p, r, c, b, d) == 10)
                & (rect_sum(p, r, c, r, d) > 0)
                & (rect_sum(p, b, c, b, d) > 0)
                & (rect_sum(p, r, c, b, c) > 0)
                & (rect_sum(p, r, d, b, d) > 0))

    def forward(self, features):
        spatial = features[:, :CHANNELS * CELLS].reshape(-1, CHANNELS, ROWS, COLS)
        board = features[:, CHANNELS * CELLS:].reshape(-1, ROWS, COLS).round().to(torch.int64)
        mask = self.valid_mask(board)
        batch, action = mask.nonzero(as_tuple=True)
        # Finite negative constant for numerical stability, including terminal rows.
        logits = features.new_full((features.shape[0], ACTION_COUNT), -1e8)
        if action.numel() == 0:
            return logits
        r, c, b, d = self.rects[action].T
        h, w = b-r+1, d-c+1
        area = (h*w).to(features.dtype)
        r0, c0 = (r-1).clamp_min(0), (c-1).clamp_min(0)
        b0, d0 = (b+1).clamp_max(ROWS-1), (d+1).clamp_max(COLS-1)
        outer_area = ((b0-r0+1)*(d0-c0+1)).to(features.dtype)
        p = integral(spatial).permute(0, 2, 3, 1)
        inner = roi_sum(p, batch, r, c, b, d)
        outer = roi_sum(p, batch, r0, c0, b0, d0)
        region = inner / area[:, None]
        ring = (outer - inner) / (outer_area-area).clamp_min(1)[:, None]
        global_feat = spatial.mean(dim=(-1,-2))[batch]
        occupancy = integral((board > 0).to(features.dtype)).unsqueeze(-1)
        count = roi_sum(occupancy, batch, r, c, b, d).squeeze(-1)
        geometry = torch.stack((count/10, h.to(features.dtype)/ROWS,
                                w.to(features.dtype)/COLS, 1-count/area), dim=1)
        action_features = torch.cat((global_feat, region, ring, geometry), dim=1)
        scores = self.scorer(action_features).squeeze(-1)
        return logits.index_put((batch, action), scores)


class SharedScorerPolicy(MaskableActorCriticPolicy):
    """Uses SB3's forward/evaluate/predict paths and MaskablePPO's original loss."""
    def _build(self, lr_schedule):
        # Actor latent is the unchanged feature vector (net_arch pi=[]).
        self._build_mlp_extractor()
        if self.mlp_extractor.latent_dim_pi != FEATURES:
            raise ValueError('SharedScorerPolicy requires AppleCNN and net_arch pi=[]')
        self.action_net = SharedActionScorer()
        self.value_net = nn.Linear(self.mlp_extractor.latent_dim_vf, 1)
        if self.ortho_init:
            self.features_extractor.apply(lambda m: self.init_weights(m, gain=math.sqrt(2)))
            self.mlp_extractor.apply(lambda m: self.init_weights(m, gain=math.sqrt(2)))
            self.action_net.apply(lambda m: self.init_weights(m, gain=math.sqrt(2)))
            self.init_weights(self.action_net.scorer[-1], gain=0.01)
            self.init_weights(self.value_net, gain=1.0)
        self.optimizer = self.optimizer_class(self.parameters(), lr=lr_schedule(1), **self.optimizer_kwargs)
