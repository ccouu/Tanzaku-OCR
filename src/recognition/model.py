"""MobileNetV4 spatial encoder with an orientation-conditioned CTC head."""
import torch
from torch import nn
from torch.nn import functional as F

BACKBONE = 'mobilenetv4_conv_small.e2400_r224_in1k'


class ChannelLayerNorm(nn.Module):
    """Normalize channels independently at each time, never across padded time."""
    def __init__(self,channels,eps=1e-5):
        super().__init__()
        self.weight=nn.Parameter(torch.ones(channels))
        self.bias=nn.Parameter(torch.zeros(channels))
        self.eps=eps

    def forward(self,x):
        return F.layer_norm(x.transpose(1,2),(x.shape[1],),self.weight,self.bias,self.eps).transpose(1,2)


def temporal_normalization(channels,kind):
    if kind=='batch':
        return nn.BatchNorm1d(channels)
    if kind=='layer':
        return ChannelLayerNorm(channels)
    raise ValueError('Unknown temporal normalization')


class TemporalBlock(nn.Module):
    def __init__(self, channels=256, norm='batch'):
        super().__init__()
        self.body = nn.Sequential(
            nn.Conv1d(channels, channels, 5, padding=2, groups=channels, bias=False),
            temporal_normalization(channels,norm), nn.ReLU(),
            nn.Conv1d(channels, channels, 1, bias=False), temporal_normalization(channels,norm))

    def forward(self, x):
        return torch.relu(x + self.body(x))


class ResidualBiLSTM(nn.Module):
    """Packed recurrent residual; zero projection preserves the pretrained path."""
    def __init__(self, num_layers=1):
        super().__init__()
        self.num_layers = num_layers
        self.lstm = nn.LSTM(
            256, 128, num_layers=num_layers, bidirectional=True, batch_first=True, dropout=0.0
        )
        self.output = nn.Linear(256, 256)
        nn.init.zeros_(self.output.weight)
        nn.init.zeros_(self.output.bias)

    def forward(self, features, lengths):
        if lengths is None:
            raise ValueError('BiLSTM requires valid feature sequence lengths')
        lengths = torch.as_tensor(lengths).detach().cpu()
        if (lengths.ndim != 1 or len(lengths) != features.shape[0]
                or lengths.dtype not in (torch.int32, torch.int64)
                or torch.any(lengths < 1) or torch.any(lengths > features.shape[-1])):
            raise ValueError('Invalid recurrent sequence lengths')
        # FP32 recurrent computation is portable across CUDA packed-LSTM kernels.
        with torch.autocast(features.device.type, enabled=False):
            packed = nn.utils.rnn.pack_padded_sequence(
                features.transpose(1, 2).float(), lengths, batch_first=True, enforce_sorted=False)
            encoded, _ = self.lstm(packed)
            encoded, _ = nn.utils.rnn.pad_packed_sequence(
                encoded, batch_first=True, total_length=features.shape[-1])
            residual = self.output(encoded).transpose(1, 2)
            valid = torch.arange(features.shape[-1], device=features.device)[None, :] < lengths.to(features.device)[:, None]
            residual = residual * valid[:, None, :]
        return features + residual.to(features.dtype)


def _apply_rope_1d(q: torch.Tensor, k: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Apply parameter-free 1D Rotary Position Embeddings to q, k of shape (B, H, T, D)."""
    T, D = q.shape[2], q.shape[3]
    half = D // 2
    inv_freq = 1.0 / (10000.0 ** (torch.arange(0, half, device=q.device, dtype=torch.float32) / float(half)))
    pos = torch.arange(T, device=q.device, dtype=torch.float32)
    freqs = torch.outer(pos, inv_freq)  # (T, half)
    cos = freqs.cos()[None, None, :, :].to(q.dtype)
    sin = freqs.sin()[None, None, :, :].to(q.dtype)

    def _rot(x: torch.Tensor) -> torch.Tensor:
        x1, x2 = x[..., :half], x[..., half:]
        return torch.cat((x1 * cos - x2 * sin, x1 * sin + x2 * cos), dim=-1)

    return _rot(q), _rot(k)


class CompactConformerBlock(nn.Module):
    """Lightweight LayerNorm-only Conformer block with RoPE MHSA and padding-masked DWConv1d."""

    def __init__(
        self,
        dim: int = 256,
        num_heads: int = 4,
        ffn_mult: float = 1.5,
        conv_kernel: int = 9,
        dropout: float = 0.1,
    ):
        super().__init__()
        if dim % num_heads != 0 or (dim // num_heads) % 2 != 0:
            raise ValueError(f'dim={dim} must be divisible by num_heads={num_heads} with even head_dim')
        if conv_kernel % 2 == 0:
            raise ValueError(f'conv_kernel must be odd, got {conv_kernel}')
        self.dim = dim
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        ffn_dim = int(round(dim * ffn_mult))

        # Macaron FFN 1
        self.ffn1_norm = nn.LayerNorm(dim)
        self.ffn1 = nn.Sequential(
            nn.Linear(dim, ffn_dim),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(ffn_dim, dim),
            nn.Dropout(dropout),
        )

        # Multi-Head Self-Attention with RoPE
        self.attn_norm = nn.LayerNorm(dim)
        self.qkv = nn.Linear(dim, dim * 3, bias=False)
        self.attn_out = nn.Linear(dim, dim)
        self.attn_drop_p = float(dropout)
        self.attn_out_drop = nn.Dropout(dropout)

        # Conformer Conv Module (ChannelLayerNorm only — zero BatchNorm buffers)
        self.conv_norm = nn.LayerNorm(dim)
        self.conv_pw1 = nn.Conv1d(dim, dim * 2, kernel_size=1)
        self.conv_dw = nn.Conv1d(dim, dim, kernel_size=conv_kernel, padding=conv_kernel // 2, groups=dim, bias=False)
        self.conv_dw_norm = ChannelLayerNorm(dim)
        self.conv_pw2 = nn.Conv1d(dim, dim, kernel_size=1)
        self.conv_drop = nn.Dropout(dropout)

        # Macaron FFN 2 + Final LayerNorm
        self.ffn2_norm = nn.LayerNorm(dim)
        self.ffn2 = nn.Sequential(
            nn.Linear(dim, ffn_dim),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(ffn_dim, dim),
            nn.Dropout(dropout),
        )
        self.final_norm = nn.LayerNorm(dim)

    def forward(self, x: torch.Tensor, valid_mask: torch.Tensor, attn_mask: torch.Tensor) -> torch.Tensor:
        # x: (B, T, C); valid_mask: (B, T, 1) bool/float; attn_mask: (B, 1, 1, T) additive float mask
        x = x + 0.5 * self.ffn1(self.ffn1_norm(x))

        # RoPE Self-Attention
        h = self.attn_norm(x)
        B, T, C = h.shape
        qkv = self.qkv(h).reshape(B, T, 3, self.num_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k = _apply_rope_1d(qkv[0], qkv[1])
        v = qkv[2]
        attn = F.scaled_dot_product_attention(
            q, k, v,
            attn_mask=attn_mask.to(q.dtype),
            dropout_p=self.attn_drop_p if self.training else 0.0,
        )
        attn = attn.transpose(1, 2).reshape(B, T, C)
        x = x + self.attn_out_drop(self.attn_out(attn))

        # Padding-masked Conformer Conv Module (prevents padded tail bleed into valid frames)
        vm = valid_mask.to(x.dtype)
        c_in = (self.conv_norm(x) * vm).transpose(1, 2)  # (B, C, T)
        c_in = F.glu(self.conv_pw1(c_in), dim=1) * vm.transpose(1, 2)
        c_in = F.silu(self.conv_dw_norm(self.conv_dw(c_in)))
        c_out = self.conv_drop(self.conv_pw2(c_in)).transpose(1, 2) * vm
        x = x + c_out

        x = x + 0.5 * self.ffn2(self.ffn2_norm(x))
        return self.final_norm(x) * vm


class CompactConformerStack(nn.Module):
    """Drop-in replacement for ResidualBiLSTM accepting (B, C, T) and lengths (B,)."""

    def __init__(
        self,
        dim: int = 256,
        num_layers: int = 2,
        num_heads: int = 4,
        ffn_mult: float = 1.5,
        conv_kernel: int = 9,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.num_layers = int(num_layers)
        self.blocks = nn.ModuleList([
            CompactConformerBlock(
                dim=dim,
                num_heads=num_heads,
                ffn_mult=ffn_mult,
                conv_kernel=conv_kernel,
                dropout=dropout,
            )
            for _ in range(self.num_layers)
        ])

    def forward(self, features: torch.Tensor, lengths: torch.Tensor | None) -> torch.Tensor:
        B, C, T = features.shape
        if lengths is None:
            lengths_t = torch.full((B,), T, device=features.device, dtype=torch.int64)
        else:
            lengths_t = torch.as_tensor(lengths, device=features.device, dtype=torch.int64)
            if lengths_t.ndim != 1 or len(lengths_t) != B or torch.any(lengths_t < 1) or torch.any(lengths_t > T):
                raise ValueError('Invalid conformer sequence lengths')
        valid = torch.arange(T, device=features.device)[None, :] < lengths_t[:, None]  # (B, T)
        valid_mask = valid[:, :, None]
        attn_mask = torch.zeros((B, 1, 1, T), device=features.device, dtype=torch.float32)
        attn_mask.masked_fill_(~valid[:, None, None, :], float('-inf'))

        x = features.transpose(1, 2)  # (B, T, C)
        for blk in self.blocks:
            x = blk(x, valid_mask, attn_mask)
        return x.transpose(1, 2)


class ColumnAttention4x4(nn.Module):
    """Bottleneck pre-LN 4x4 self-attention along encoder height H=4 before Conv2d(4,1) contraction.

    Operates strictly per column t (zero cross-column bleed, preserving exact padding invariance)
    and uses LayerNorm only (zero BatchNorm buffers).
    """

    def __init__(
        self,
        channels: int = 960,
        bottleneck_dim: int = 256,
        num_heads: int = 4,
        height: int = 4,
        dropout: float = 0.1,
    ):
        super().__init__()
        if bottleneck_dim % num_heads != 0:
            raise ValueError(f'bottleneck_dim={bottleneck_dim} must be divisible by num_heads={num_heads}')
        self.channels = channels
        self.bottleneck_dim = bottleneck_dim
        self.num_heads = num_heads
        self.head_dim = bottleneck_dim // num_heads
        self.height = int(height)

        self.norm = nn.LayerNorm(channels)
        self.down = nn.Linear(channels, bottleneck_dim, bias=False)
        self.pos_h = nn.Parameter(torch.zeros(1, self.height, bottleneck_dim))
        self.qkv = nn.Linear(bottleneck_dim, bottleneck_dim * 3, bias=False)
        self.attn_proj = nn.Linear(bottleneck_dim, bottleneck_dim)
        self.up = nn.Linear(bottleneck_dim, channels)
        self.attn_drop_p = float(dropout)
        self.out_drop = nn.Dropout(dropout)

    def forward(self, feat_4d: torch.Tensor) -> torch.Tensor:
        # feat_4d: (B, C, H, W)
        B, C, H, W = feat_4d.shape
        if H != self.height:
            raise ValueError(f'ColumnAttention4x4 expected H={self.height}, got {H}')
        x = feat_4d.permute(0, 3, 2, 1).reshape(B * W, H, C)  # (B*W, 4, C)
        h = self.down(self.norm(x)) + self.pos_h.to(x.dtype)  # (B*W, 4, D)
        qkv = self.qkv(h).reshape(B * W, H, 3, self.num_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        attn = F.scaled_dot_product_attention(
            q, k, v,
            dropout_p=self.attn_drop_p if self.training else 0.0,
        )
        attn = attn.transpose(1, 2).reshape(B * W, H, self.bottleneck_dim)
        out = x + self.out_drop(self.up(self.attn_proj(attn)))
        return out.reshape(B, W, H, C).permute(0, 3, 2, 1).contiguous()


class AuxSpatialStrokeHead(nn.Module):
    """Lightweight (~17K-param, BN-free) 2D crop-level stroke/clutter head on MNv4 stride-4 (16 x W/2).

    Predicts 2 channels at crisp 16 x W/2 crop resolution:
      - ch 0: Target-line foreground stroke logits
      - ch 1: Foreign line / distractor logits (neighbor strokes, washes, red circles, underlines)
    """

    def __init__(self, in_ch_s4: int = 48, in_ch_s8: int = 80, hidden_ch: int = 96):
        super().__init__()
        self.skip_s8 = nn.Conv2d(in_ch_s8, in_ch_s4, kernel_size=1, bias=False)
        self.body = nn.Sequential(
            nn.Conv2d(in_ch_s4, in_ch_s4, kernel_size=3, padding=1, groups=in_ch_s4, bias=False),
            nn.GroupNorm(8, in_ch_s4),
            nn.Conv2d(in_ch_s4, hidden_ch, kernel_size=1, bias=False),
            nn.GELU(),
            nn.Conv2d(hidden_ch, hidden_ch, kernel_size=3, padding=1, groups=hidden_ch, bias=False),
            nn.GroupNorm(8, hidden_ch),
            nn.Conv2d(hidden_ch, 64, kernel_size=1, bias=False),
            nn.GELU(),
            nn.Conv2d(64, 2, kernel_size=1, bias=True),
        )

    def forward(self, feat_s4: torch.Tensor, feat_s8: torch.Tensor | None = None) -> torch.Tensor:
        x = feat_s4
        if feat_s8 is not None:
            s8_up = F.interpolate(self.skip_s8(feat_s8), size=feat_s4.shape[-2:], mode='bilinear', align_corners=False)
            x = x + s8_up
        return self.body(x)


ARCH_SPECS = {
    'v60_ref': {
        'stage_strides': ((2, 2), (2, 2), (2, 1), (2, 1), (2, 1)),
        'expected_h': 2,
        'height_pool': 'conv2d',
        'bilstm_layers': 1,
    },
    'v60_delay_s4_random10': {
        'stage_strides': ((2, 2), (2, 1), (2, 1), (2, 1), (2, 2)),
        'expected_h': 2,
        'height_pool': 'conv2d',
        'bilstm_layers': 1,
    },
    'h4_k41': {
        'stage_strides': ((2, 2), (2, 1), (2, 1), (2, 1), (1, 2)),
        'expected_h': 4,
        'height_pool': 'conv2d_h4',
        'bilstm_layers': 1,
    },
    'v60_h4_k41_random10': {
        'stage_strides': ((2, 2), (2, 1), (2, 1), (2, 1), (1, 2)),
        'expected_h': 4,
        'height_pool': 'conv2d_h4',
        'bilstm_layers': 1,
    },
    'l3a_s21222_h4_b1': {
        'stage_strides': ((2, 2), (1, 1), (2, 1), (2, 1), (2, 2)),
        'expected_h': 4,
        'height_pool': 'conv2d_h4',
        'bilstm_layers': 1,
    },
    'l3b_s12222_h4_b1': {
        'stage_strides': ((1, 1), (2, 2), (2, 1), (2, 1), (2, 2)),
        'expected_h': 4,
        'height_pool': 'conv2d_h4',
        'bilstm_layers': 1,
    },
    'l4_h4_conformer2': {
        'stage_strides': ((2, 2), (2, 1), (2, 1), (2, 1), (1, 2)),
        'expected_h': 4,
        'height_pool': 'conv2d_h4',
        'bilstm_layers': 1,
        'temporal': False,
        'sequence_head': 'conformer',
        'conformer_layers': 2,
        'conformer_heads': 4,
        'conformer_ffn_mult': 1.5,
        'conformer_conv_kernel': 9,
        'conformer_dropout': 0.1,
    },
    'l4b_h4_colattn_conformer2': {
        'stage_strides': ((2, 2), (2, 1), (2, 1), (2, 1), (1, 2)),
        'expected_h': 4,
        'height_pool': 'conv2d_h4',
        'bilstm_layers': 1,
        'temporal': False,
        'column_attention': True,
        'sequence_head': 'conformer',
        'conformer_layers': 2,
        'conformer_heads': 4,
        'conformer_ffn_mult': 1.5,
        'conformer_conv_kernel': 9,
        'conformer_dropout': 0.1,
    },
    'l5_mnv4m_h4_conformer2': {
        'backbone': 'mobilenetv4_conv_medium.e250_r384_in12k_ft_in1k',
        'drop_path_rate': 0.1,
        'stage_strides': ((2, 2), (2, 1), (2, 1), (2, 1), (1, 2)),
        'expected_h': 4,
        'height_pool': 'conv2d_h4',
        'bilstm_layers': 1,
        'temporal': False,
        'sequence_head': 'conformer',
        'conformer_layers': 2,
        'conformer_heads': 4,
        'conformer_ffn_mult': 1.5,
        'conformer_conv_kernel': 9,
        'conformer_dropout': 0.1,
    },
    'l5_mnv4m_h4_conformer2_rgbm': {
        'backbone': 'mobilenetv4_conv_medium.e250_r384_in12k_ft_in1k',
        'in_channels': 4,
        'drop_path_rate': 0.1,
        'stage_strides': ((2, 2), (2, 1), (2, 1), (2, 1), (1, 2)),
        'expected_h': 4,
        'height_pool': 'conv2d_h4',
        'bilstm_layers': 1,
        'temporal': False,
        'sequence_head': 'conformer',
        'conformer_layers': 2,
        'conformer_heads': 4,
        'conformer_ffn_mult': 1.5,
        'conformer_conv_kernel': 9,
        'conformer_dropout': 0.1,
    },
    'l5_mnv4m_h4_conformer2_aux2d': {
        'backbone': 'mobilenetv4_conv_medium.e250_r384_in12k_ft_in1k',
        'drop_path_rate': 0.1,
        'stage_strides': ((2, 2), (2, 1), (2, 1), (2, 1), (1, 2)),
        'expected_h': 4,
        'height_pool': 'conv2d_h4',
        'bilstm_layers': 1,
        'temporal': False,
        'sequence_head': 'conformer',
        'conformer_layers': 2,
        'conformer_heads': 4,
        'conformer_ffn_mult': 1.5,
        'conformer_conv_kernel': 9,
        'conformer_dropout': 0.1,
        'aux_spatial_head': True,
        'aux_spatial_gate': False,
    },
    'l5_mnv4m_h4_conformer2_aux2d_gate': {
        'backbone': 'mobilenetv4_conv_medium.e250_r384_in12k_ft_in1k',
        'drop_path_rate': 0.1,
        'stage_strides': ((2, 2), (2, 1), (2, 1), (2, 1), (1, 2)),
        'expected_h': 4,
        'height_pool': 'conv2d_h4',
        'bilstm_layers': 1,
        'temporal': False,
        'sequence_head': 'conformer',
        'conformer_layers': 2,
        'conformer_heads': 4,
        'conformer_ffn_mult': 1.5,
        'conformer_conv_kernel': 9,
        'conformer_dropout': 0.1,
        'aux_spatial_head': True,
        'aux_spatial_gate': True,
    },
}


class MenuRecognizer(nn.Module):
    def __init__(
        self,
        classes,
        pretrained=False,
        temporal=True,
        orientation=True,
        temporal_norm='batch',
        use_bilstm=False,
        height_pool='mean',
        stage_strides=((2, 2), (2, 2), (2, 1), (2, 1), (2, 1)),
        expected_h=2,
        bilstm_layers=1,
        sequence_head='bilstm',
        conformer_layers=2,
        conformer_heads=4,
        conformer_ffn_mult=1.5,
        conformer_conv_kernel=9,
        conformer_dropout=0.1,
        column_attention=False,
        backbone=BACKBONE,
        drop_path_rate=0.0,
        in_channels=3,
        aux_spatial_head=False,
        aux_spatial_gate=False,
    ):
        super().__init__()
        import timm
        if height_pool not in ('mean', 'conv2d', 'conv2d_h4'):
            raise ValueError(f'Unsupported height_pool={height_pool!r}')
        if len(stage_strides) != 5:
            raise ValueError(f'Expected 5 stage_strides, got {stage_strides}')
        self.backbone_name = str(backbone)
        self.drop_path_rate = float(drop_path_rate)
        self.in_channels = int(in_channels)
        self.height_pool = height_pool
        self.expected_h = int(expected_h)
        self.stage_strides = tuple(tuple(s) for s in stage_strides)
        self.encoder = timm.create_model(
            self.backbone_name,
            pretrained=pretrained,
            num_classes=0,
            drop_path_rate=self.drop_path_rate,
            in_chans=self.in_channels,
        )
        # Enumerate the actual spatial downsampling convolutions, not stage aliases.
        downsamples = [(name, layer) for name, layer in self.encoder.named_modules()
                       if isinstance(layer, nn.Conv2d) and tuple(layer.stride) == (2, 2)]
        if len(downsamples) != 5:
            raise ValueError(f'Unexpected backbone downsamplers: {[n for n, _ in downsamples]}')
        self.stride_changes = []
        for (name, layer), target_stride in zip(downsamples, self.stage_strides):
            before = tuple(layer.stride)
            layer.stride = tuple(target_stride)
            if tuple(target_stride) != before:
                self.stride_changes.append(name)
        if self.encoder.num_features != 960:
            raise ValueError('Expected 960 spatial feature channels')
        # forward_features excludes these ImageNet classification head modules.
        self.encoder.conv_head = nn.Identity()
        self.encoder.norm_head = nn.Identity()
        self.encoder.act2 = nn.Identity()
        self.col_attn = (
            ColumnAttention4x4(
                channels=960,
                bottleneck_dim=256,
                num_heads=conformer_heads,
                height=self.expected_h,
                dropout=conformer_dropout,
            )
            if column_attention
            else None
        )
        if height_pool == 'conv2d':
            self.projection = nn.Conv2d(960, 256, kernel_size=(2, 1), stride=(2, 1), padding=0, bias=True)
        elif height_pool == 'conv2d_h4':
            self.projection = nn.Conv2d(960, 256, kernel_size=(4, 1), stride=(4, 1), padding=0, bias=True)
        else:
            self.projection = nn.Conv1d(960, 256, 1)
        self.temporal_norm=temporal_norm
        self.use_orientation = orientation
        self.condition = nn.Sequential(nn.Conv1d(257, 256, 1), nn.ReLU())
        self.temporal = nn.Sequential(TemporalBlock(norm=temporal_norm), TemporalBlock(norm=temporal_norm)) if temporal else nn.Identity()
        self.classifier = nn.Conv1d(256, classes, 1)
        self.sequence_head = sequence_head
        if sequence_head == 'conformer':
            self.recurrent = CompactConformerStack(
                dim=256,
                num_layers=conformer_layers,
                num_heads=conformer_heads,
                ffn_mult=conformer_ffn_mult,
                conv_kernel=conformer_conv_kernel,
                dropout=conformer_dropout,
            )
        elif sequence_head == 'bilstm':
            self.recurrent = ResidualBiLSTM(num_layers=bilstm_layers) if use_bilstm else None
        else:
            raise ValueError(f'Unsupported sequence_head={sequence_head!r}')

        self.aux_spatial_enabled = bool(aux_spatial_head)
        self.aux_spatial_gate_enabled = bool(aux_spatial_head and aux_spatial_gate)
        if self.aux_spatial_enabled:
            self.aux_spatial = AuxSpatialStrokeHead(in_ch_s4=48, in_ch_s8=80, hidden_ch=96)
            self.spatial_gate_alpha = nn.Parameter(torch.zeros(1)) if self.aux_spatial_gate_enabled else None
        else:
            self.aux_spatial = None
            self.spatial_gate_alpha = None
        self.last_aux_spatial_logits = None

    def _forward_encoder_with_aux(self, images: torch.Tensor):
        x = self.encoder.conv_stem(images)
        x = self.encoder.bn1(x)
        if hasattr(self.encoder, 'act1'):
            x = self.encoder.act1(x)
        feat_s4 = None
        feat_s8 = None
        for idx, blk in enumerate(self.encoder.blocks):
            x = blk(x)
            if idx == 0:
                feat_s4 = x
            elif idx == 1:
                feat_s8 = x
        return x, feat_s4, feat_s8

    def forward(self, images, orientation, lengths=None):
        if self.aux_spatial is not None:
            feat_4d, feat_s4, feat_s8 = self._forward_encoder_with_aux(images)
            aux_logits = self.aux_spatial(feat_s4, feat_s8)
            self.last_aux_spatial_logits = aux_logits
            if self.spatial_gate_alpha is not None:
                gate_16 = torch.sigmoid(aux_logits[:, 0:1] - aux_logits[:, 1:2])
                gate_4d = F.adaptive_avg_pool2d(gate_16, (feat_4d.shape[2], feat_4d.shape[3]))
                feat_4d = feat_4d * (1.0 + self.spatial_gate_alpha.to(feat_4d.dtype) * gate_4d.to(feat_4d.dtype))
        else:
            self.last_aux_spatial_logits = None
            feat_4d = self.encoder.forward_features(images)
        if self.height_pool in ('conv2d', 'conv2d_h4'):
            if feat_4d.shape[2] != self.expected_h:
                raise ValueError(
                    f'Expected encoder height H={self.expected_h} before Conv2d projection, got {tuple(feat_4d.shape)}'
                )
            if self.col_attn is not None:
                feat_4d = self.col_attn(feat_4d)
            features = self.projection(feat_4d).squeeze(2)
        else:
            features = self.projection(feat_4d.mean(dim=2))
        flag = orientation.to(features.dtype).reshape(-1, 1, 1).expand(-1, 1, features.shape[-1])
        if not self.use_orientation:
            flag = torch.zeros_like(flag)
        features = self.condition(torch.cat((features, flag), dim=1))
        features = self.temporal(features)
        if self.recurrent is not None:
            features = self.recurrent(features, lengths)
        return self.classifier(features).permute(2, 0, 1)

    def freeze_encoder(self, frozen):
        self.encoder.requires_grad_(not frozen)
        if frozen:
            self.encoder.eval()


def load_recognizer_state(model,state,initialize_recurrent=False):
    """Strict load, explicitly dropping only migrated temporal BN buffers for LN."""
    state=dict(state)
    removed=[]
    for name,layer in model.named_modules():
        if isinstance(layer,ChannelLayerNorm):
            for suffix in ('running_mean','running_var','num_batches_tracked'):
                key=name+'.'+suffix
                if key in state:
                    state.pop(key);removed.append(key)
    if initialize_recurrent:
        if getattr(model,'recurrent',None) is None or any(k.startswith('recurrent.') for k in state):
            raise ValueError('Recurrent initialization requires a base checkpoint and a recurrent model')
        # Supply only the new branch keys; every existing key remains strict.
        state.update({k:v for k,v in model.state_dict().items() if k.startswith('recurrent.')})
    model.load_state_dict(state,strict=True)
    return removed
