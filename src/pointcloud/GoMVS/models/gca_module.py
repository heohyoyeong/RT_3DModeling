import torch
import torch.nn as nn
import torch.nn.functional as F

def _sample_cost(x, dp, normal, intri, kernel, stride):
    """Sample in (neighbor, depth) order, ready for the 3D convolution."""
    b, c, d, height, width = x.shape
    h, w = height // stride, width // stride
    n = kernel ** 2
    pad = kernel // 2

    def neighbors(t):
        padded = F.pad(t, [pad] * 4, mode="replicate")
        return F.unfold(padded, kernel, stride=stride).view(b, t.size(1), n, h, w)

    y, x_pixel = torch.meshgrid(torch.arange(height, device=x.device, dtype=torch.float32),
                                torch.arange(width, device=x.device, dtype=torch.float32), indexing="ij")
    xy = torch.stack((x_pixel, y)).expand(b, -1, -1, -1)
    origin = intri[:, :2, 2, None, None]
    focal = intri[:, (0, 1), (0, 1), None, None]
    u, v = neighbors((xy - origin) / focal).unbind(1)
    nx, ny, nz = neighbors(normal).unbind(1)
    mid = slice(n // 2, n // 2 + 1)
    numerator = nx * u[:, mid] + ny * v[:, mid] + nz
    denom = nx * u + ny * v + nz
    denom = torch.where(denom.abs() < 1e-8, denom.sign() * 1e-8, denom)
    weights = torch.nan_to_num(numerator / denom, nan=1., posinf=1., neginf=1.)

    # All depths use the same two neighboring samples to compute the interval.
    base, next_depth = neighbors(dp[:, :2]).unbind(1)
    center = dp[:, :, ::stride, ::stride]
    z = (weights.unsqueeze(2) * center.unsqueeze(1) - base.unsqueeze(2)) / (next_depth - base).unsqueeze(2)
    z = z / ((d - 1) / 2) - 1
    px, py = neighbors(xy).unbind(1)
    px = px / ((width - 1) / 2) - 1
    py = py / ((height - 1) / 2) - 1
    grid = torch.stack((px.unsqueeze(2).expand_as(z), py.unsqueeze(2).expand_as(z), z), dim=-1)
    sampled = F.grid_sample(x, grid.view(b, n * d, h, w, 3), mode="bilinear",
                            padding_mode="zeros", align_corners=True)
    return sampled.view(b, c * n, d, h, w)


class GoConv3D(nn.Module):
    def __init__(self,
                 in_channels,
                 out_channels,
                 kernel_size=(3, 3, 3),
                 stride=(1, 1, 1),
                 padding=(1, 1, 1),
                 bn=True):
        super(GoConv3D, self).__init__()

        assert kernel_size[1] == kernel_size[2]
        assert stride[1] == stride[2]
        assert padding[1] == padding[2]

        self.kernel_size = kernel_size[2]
        self.stride = stride[2]
        self.conv3d = nn.Conv3d(in_channels * self.kernel_size * self.kernel_size,
                                out_channels,
                                kernel_size=(kernel_size[0], 1, 1),
                                padding=(padding[0], 0, 0),
                                stride=(stride[0], 1, 1),
                                bias=False)
        if bn:
            self.bn = nn.BatchNorm3d(out_channels, momentum=0.1)
        else:
            self.bn = None

    def forward(self, x, dp, normal, intri):
        x = _sample_cost(x, dp, normal, intri, self.kernel_size, self.stride)
        x = self.conv3d(x)  # b c,d h w
        if self.bn is not None:
            x = F.relu(self.bn(x), inplace=True)
        return x


class GoUpConv3D(nn.Module):
    def __init__(self,
                 in_channels,
                 out_channels,
                 kernel_size=(3, 3, 3),
                 stride=(1, 1, 1),
                 padding=(1, 1, 1),
                 bn=True):
        super(GoUpConv3D, self).__init__()

        assert kernel_size[1] == kernel_size[2]
        assert stride[1] == stride[2]
        assert padding[1] == padding[2]

        self.kernel_size = kernel_size[2]
        self.stride = stride[2]
        self.out_channels = out_channels
        self.conv3d = nn.Conv3d(in_channels * self.kernel_size * self.kernel_size,
                                out_channels * 2 * 2,
                                kernel_size=(kernel_size[0], 1, 1),
                                padding=(padding[0], 0, 0),
                                stride=(stride[0], 1, 1),
                                bias=False)
        if bn:
            self.bn = nn.BatchNorm3d(out_channels, momentum=0.1)
        else:
            self.bn = None

    def forward(self, x, pd, normal, intri):

        b, c, d, h, w = x.shape
        x = _sample_cost(x, pd, normal, intri, self.kernel_size, self.stride)
        x = self.conv3d(x)  # b c,d h w
        x = x.reshape(b, self.out_channels, 2, 2, d, h, w)
        x = x.permute(0, 1, 4, 5, 2, 6, 3).reshape(b, self.out_channels, d, h * 2,w * 2)
        x = F.relu(self.bn(x), inplace=True)
        return x


class GCACostRegNet(nn.Module):
    '''
    input b d h w
    output b d h w
    '''

    def __init__(self, in_channels, base_channels):
        super(GCACostRegNet, self).__init__()

        self.conv0 = GoConv3D(in_channels, base_channels)

        self.conv1 = GoConv3D(base_channels, base_channels * 2, stride=(1, 2, 2))
        self.conv2 = GoConv3D(base_channels * 2, base_channels * 2)

        self.conv3 = GoConv3D(base_channels * 2, base_channels * 4, stride=(1, 2, 2))
        self.conv4 = GoConv3D(base_channels * 4, base_channels * 4)

        self.conv5 = GoConv3D(base_channels * 4, base_channels * 8, stride=(1, 2, 2))
        self.conv6 = GoConv3D(base_channels * 8, base_channels * 8)

        self.conv7 = GoUpConv3D(base_channels * 8, base_channels * 4)

        self.conv9 = GoUpConv3D(base_channels * 4, base_channels * 2)

        self.conv11 = GoUpConv3D(base_channels * 2, base_channels * 1)

        self.prob = GoConv3D(base_channels, 1, bn=False)

    def forward(self, x, d, normal, intri):
        conv0 = self.conv0(x, d, normal, intri)

        d1 = F.interpolate(d, scale_factor=0.5)
        normal1 = F.interpolate(normal, scale_factor=0.5)
        intri1 = intri[:, 0:2, :] * 0.5

        conv2 = self.conv2(self.conv1(conv0, d, normal, intri), d1, normal1, intri1)

        d2 = F.interpolate(d1, scale_factor=0.5)
        normal2 = F.interpolate(normal1, scale_factor=0.5)
        intri2 = intri1[:, 0:2, :] * 0.5

        conv4 = self.conv4(self.conv3(conv2, d1, normal1, intri1), d2, normal2, intri2)

        d3 = F.interpolate(d2, scale_factor=0.5)
        normal3 = F.interpolate(normal2, scale_factor=0.5)
        intri3 = intri2[:, 0:2, :] * 0.5

        x = self.conv6(self.conv5(conv4, d2, normal2, intri2), d3, normal3, intri3)  # b 32 d h/8 w/8
        x = conv4 + self.conv7(x, d3, normal3, intri3)  # b 16 d h/4 w/4
        x = conv2 + self.conv9(x, d2, normal2, intri2)  # b 8 d h/2 w/2
        x = conv0 + self.conv11(x, d1, normal1, intri1)  # b 4 d h w
        x = self.prob(x, d, normal, intri)
        return x
