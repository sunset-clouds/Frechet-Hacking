"""TensorFlow-compatible Inception-v3 used by representation evaluation.

Adapted from Jiawei-Yang/FD-Loss at commit
5c03b8112fec8b9432631e4ce053c0d918cc24bc (MIT License). The architecture,
resize behavior, pooling quirk, and released torch-fidelity weights are kept
compatible with that evaluator.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


INCEPTION_URL = (
    "https://github.com/toshas/torch-fidelity/releases/download/"
    "v0.2.0/weights-inception-2015-12-05-6726825d.pth"
)


def resize_tf(x, size=(299, 299)):
    """Bilinear resize matching TensorFlow 1.x coordinate behavior."""
    output_height, output_width = size
    input_height, input_width = x.shape[2:]
    scale_y = input_height / output_height
    scale_x = input_width / output_width

    grid_y = torch.arange(output_height, dtype=x.dtype, device=x.device) * scale_y
    y_low = grid_y.long()
    y_high = (y_low + 1).clamp_max(input_height - 1)
    delta_y = grid_y - y_low.float()

    grid_x = torch.arange(output_width, dtype=x.dtype, device=x.device) * scale_x
    x_low = grid_x.long()
    x_high = (x_low + 1).clamp_max(input_width - 1)
    delta_x = grid_x - x_low.float()

    input_00 = x[:, :, y_low, :][:, :, :, x_low]
    input_01 = x[:, :, y_low, :][:, :, :, x_high]
    input_10 = x[:, :, y_high, :][:, :, :, x_low]
    input_11 = x[:, :, y_high, :][:, :, :, x_high]

    input_0 = input_00 + (input_01 - input_00) * delta_x.view(1, 1, 1, output_width)
    input_1 = input_10 + (input_11 - input_10) * delta_x.view(1, 1, 1, output_width)
    return input_0 + (input_1 - input_0) * delta_y.view(1, 1, output_height, 1)


class BasicConv2d(nn.Module):
    def __init__(self, in_channels, out_channels, **kwargs):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, bias=False, **kwargs)
        self.bn = nn.BatchNorm2d(out_channels, eps=0.001)

    def forward(self, x):
        return F.relu(self.bn(self.conv(x)), inplace=True)


class InceptionA(nn.Module):
    def __init__(self, in_channels, pool_features):
        super().__init__()
        self.branch1x1 = BasicConv2d(in_channels, 64, kernel_size=1)
        self.branch5x5_1 = BasicConv2d(in_channels, 48, kernel_size=1)
        self.branch5x5_2 = BasicConv2d(48, 64, kernel_size=5, padding=2)
        self.branch3x3dbl_1 = BasicConv2d(in_channels, 64, kernel_size=1)
        self.branch3x3dbl_2 = BasicConv2d(64, 96, kernel_size=3, padding=1)
        self.branch3x3dbl_3 = BasicConv2d(96, 96, kernel_size=3, padding=1)
        self.branch_pool = BasicConv2d(in_channels, pool_features, kernel_size=1)

    def forward(self, x):
        return torch.cat(
            [
                self.branch1x1(x),
                self.branch5x5_2(self.branch5x5_1(x)),
                self.branch3x3dbl_3(self.branch3x3dbl_2(self.branch3x3dbl_1(x))),
                self.branch_pool(F.avg_pool2d(x, 3, 1, 1, count_include_pad=False)),
            ],
            dim=1,
        )


class InceptionB(nn.Module):
    def __init__(self, in_channels):
        super().__init__()
        self.branch3x3 = BasicConv2d(in_channels, 384, kernel_size=3, stride=2)
        self.branch3x3dbl_1 = BasicConv2d(in_channels, 64, kernel_size=1)
        self.branch3x3dbl_2 = BasicConv2d(64, 96, kernel_size=3, padding=1)
        self.branch3x3dbl_3 = BasicConv2d(96, 96, kernel_size=3, stride=2)

    def forward(self, x):
        return torch.cat(
            [
                self.branch3x3(x),
                self.branch3x3dbl_3(self.branch3x3dbl_2(self.branch3x3dbl_1(x))),
                F.max_pool2d(x, 3, 2),
            ],
            dim=1,
        )


class InceptionC(nn.Module):
    def __init__(self, in_channels, channels_7x7):
        super().__init__()
        c7 = channels_7x7
        self.branch1x1 = BasicConv2d(in_channels, 192, kernel_size=1)
        self.branch7x7_1 = BasicConv2d(in_channels, c7, kernel_size=1)
        self.branch7x7_2 = BasicConv2d(c7, c7, kernel_size=(1, 7), padding=(0, 3))
        self.branch7x7_3 = BasicConv2d(c7, 192, kernel_size=(7, 1), padding=(3, 0))
        self.branch7x7dbl_1 = BasicConv2d(in_channels, c7, kernel_size=1)
        self.branch7x7dbl_2 = BasicConv2d(c7, c7, kernel_size=(7, 1), padding=(3, 0))
        self.branch7x7dbl_3 = BasicConv2d(c7, c7, kernel_size=(1, 7), padding=(0, 3))
        self.branch7x7dbl_4 = BasicConv2d(c7, c7, kernel_size=(7, 1), padding=(3, 0))
        self.branch7x7dbl_5 = BasicConv2d(c7, 192, kernel_size=(1, 7), padding=(0, 3))
        self.branch_pool = BasicConv2d(in_channels, 192, kernel_size=1)

    def forward(self, x):
        branch_7x7 = self.branch7x7_3(self.branch7x7_2(self.branch7x7_1(x)))
        branch_7x7_double = self.branch7x7dbl_5(
            self.branch7x7dbl_4(
                self.branch7x7dbl_3(
                    self.branch7x7dbl_2(self.branch7x7dbl_1(x))
                )
            )
        )
        return torch.cat(
            [
                self.branch1x1(x),
                branch_7x7,
                branch_7x7_double,
                self.branch_pool(F.avg_pool2d(x, 3, 1, 1, count_include_pad=False)),
            ],
            dim=1,
        )


class InceptionD(nn.Module):
    def __init__(self, in_channels):
        super().__init__()
        self.branch3x3_1 = BasicConv2d(in_channels, 192, kernel_size=1)
        self.branch3x3_2 = BasicConv2d(192, 320, kernel_size=3, stride=2)
        self.branch7x7x3_1 = BasicConv2d(in_channels, 192, kernel_size=1)
        self.branch7x7x3_2 = BasicConv2d(192, 192, kernel_size=(1, 7), padding=(0, 3))
        self.branch7x7x3_3 = BasicConv2d(192, 192, kernel_size=(7, 1), padding=(3, 0))
        self.branch7x7x3_4 = BasicConv2d(192, 192, kernel_size=3, stride=2)

    def forward(self, x):
        branch_7x7 = self.branch7x7x3_4(
            self.branch7x7x3_3(
                self.branch7x7x3_2(self.branch7x7x3_1(x))
            )
        )
        return torch.cat(
            [
                self.branch3x3_2(self.branch3x3_1(x)),
                branch_7x7,
                F.max_pool2d(x, 3, 2),
            ],
            dim=1,
        )


class InceptionE1(nn.Module):
    def __init__(self, in_channels):
        super().__init__()
        self.branch1x1 = BasicConv2d(in_channels, 320, kernel_size=1)
        self.branch3x3_1 = BasicConv2d(in_channels, 384, kernel_size=1)
        self.branch3x3_2a = BasicConv2d(384, 384, kernel_size=(1, 3), padding=(0, 1))
        self.branch3x3_2b = BasicConv2d(384, 384, kernel_size=(3, 1), padding=(1, 0))
        self.branch3x3dbl_1 = BasicConv2d(in_channels, 448, kernel_size=1)
        self.branch3x3dbl_2 = BasicConv2d(448, 384, kernel_size=3, padding=1)
        self.branch3x3dbl_3a = BasicConv2d(384, 384, kernel_size=(1, 3), padding=(0, 1))
        self.branch3x3dbl_3b = BasicConv2d(384, 384, kernel_size=(3, 1), padding=(1, 0))
        self.branch_pool = BasicConv2d(in_channels, 192, kernel_size=1)

    def forward(self, x):
        branch_3x3 = self.branch3x3_1(x)
        branch_3x3_double = self.branch3x3dbl_2(self.branch3x3dbl_1(x))
        return torch.cat(
            [
                self.branch1x1(x),
                torch.cat(
                    [self.branch3x3_2a(branch_3x3), self.branch3x3_2b(branch_3x3)],
                    dim=1,
                ),
                torch.cat(
                    [
                        self.branch3x3dbl_3a(branch_3x3_double),
                        self.branch3x3dbl_3b(branch_3x3_double),
                    ],
                    dim=1,
                ),
                self.branch_pool(F.avg_pool2d(x, 3, 1, 1, count_include_pad=False)),
            ],
            dim=1,
        )


class InceptionE2(InceptionE1):
    def forward(self, x):
        branch_3x3 = self.branch3x3_1(x)
        branch_3x3_double = self.branch3x3dbl_2(self.branch3x3dbl_1(x))
        return torch.cat(
            [
                self.branch1x1(x),
                torch.cat(
                    [self.branch3x3_2a(branch_3x3), self.branch3x3_2b(branch_3x3)],
                    dim=1,
                ),
                torch.cat(
                    [
                        self.branch3x3dbl_3a(branch_3x3_double),
                        self.branch3x3dbl_3b(branch_3x3_double),
                    ],
                    dim=1,
                ),
                # The released evaluator preserves this TensorFlow max-pool quirk.
                self.branch_pool(F.max_pool2d(x, 3, 1, 1)),
            ],
            dim=1,
        )


class InceptionV3(nn.Module):
    """Return TensorFlow-compatible pool features and unbiased logits."""

    def __init__(self, normalize=True):
        super().__init__()
        self.Conv2d_1a_3x3 = BasicConv2d(3, 32, kernel_size=3, stride=2)
        self.Conv2d_2a_3x3 = BasicConv2d(32, 32, kernel_size=3)
        self.Conv2d_2b_3x3 = BasicConv2d(32, 64, kernel_size=3, padding=1)
        self.MaxPool_1 = nn.MaxPool2d(3, 2)
        self.Conv2d_3b_1x1 = BasicConv2d(64, 80, kernel_size=1)
        self.Conv2d_4a_3x3 = BasicConv2d(80, 192, kernel_size=3)
        self.MaxPool_2 = nn.MaxPool2d(3, 2)
        self.Mixed_5b = InceptionA(192, pool_features=32)
        self.Mixed_5c = InceptionA(256, pool_features=64)
        self.Mixed_5d = InceptionA(288, pool_features=64)
        self.Mixed_6a = InceptionB(288)
        self.Mixed_6b = InceptionC(768, channels_7x7=128)
        self.Mixed_6c = InceptionC(768, channels_7x7=160)
        self.Mixed_6d = InceptionC(768, channels_7x7=160)
        self.Mixed_6e = InceptionC(768, channels_7x7=192)
        self.Mixed_7a = InceptionD(768)
        self.Mixed_7b = InceptionE1(1280)
        self.Mixed_7c = InceptionE2(2048)
        self.AvgPool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Linear(2048, 1008)
        self.normalize = normalize

    def forward(self, x):
        x = resize_tf(x.float(), (299, 299))
        x = (x - 128) / 128 if self.normalize else x * 2 - 1
        x = self.Conv2d_1a_3x3(x)
        x = self.Conv2d_2a_3x3(x)
        x = self.Conv2d_2b_3x3(x)
        x = self.MaxPool_1(x)
        x = self.Conv2d_3b_1x1(x)
        x = self.Conv2d_4a_3x3(x)
        x = self.MaxPool_2(x)
        x = self.Mixed_5b(x)
        x = self.Mixed_5c(x)
        x = self.Mixed_5d(x)
        x = self.Mixed_6a(x)
        x = self.Mixed_6b(x)
        x = self.Mixed_6c(x)
        x = self.Mixed_6d(x)
        x = self.Mixed_6e(x)
        x = self.Mixed_7a(x)
        x = self.Mixed_7b(x)
        x = self.Mixed_7c(x)
        pool = torch.flatten(self.AvgPool(x), 1).float()
        logits_unbiased = pool.mm(self.fc.weight.T).float()
        return pool, logits_unbiased


def load_inception(device="cuda", normalize=True, progress=True):
    model = InceptionV3(normalize=normalize)
    state = torch.hub.load_state_dict_from_url(INCEPTION_URL, progress=progress)
    model.load_state_dict(state)
    return model.to(device).eval().requires_grad_(False)
