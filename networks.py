# -*- coding: UTF-8 -*-
import torch
import torch.nn.functional as F
from torch import nn
import math
from math import log
from einops import rearrange
import matplotlib.pyplot as plt


Vth = 1.0
a = 1.0
TimeStep = 4
tau = 0.5
momentum_SGD = 0.9
alpha = 0.5

class StepFunction(torch.autograd.Function):
    @staticmethod
    def forward(ctx, input):
        ctx.save_for_backward(input)
        output = torch.ge(input, 0)
        return output.float()

    @staticmethod
    def backward(ctx, grad_output):
        input, = ctx.saved_tensors
        grad_input = grad_output.clone()
        hu = (abs(input) < (a/2)) / a
        return grad_input * hu

step = StepFunction.apply

class SpikeFunction(torch.autograd.Function):
    """ Approximate derivative definition. """
    @staticmethod
    def forward(ctx, input):
        ctx.save_for_backward(input)

        output = torch.gt(input, Vth)
        return output.float()

    @staticmethod
    def backward(ctx, grad_output):
        input, = ctx.saved_tensors
        grad_input = grad_output.clone()
        hu = (abs(input - Vth) < (a/2)) / a
        return grad_input * hu

spikefunc = SpikeFunction.apply


class ASN(nn.Module):
    def __init__(self, ca=True, sa=True, csa=False, channel=64):
        super(ASN, self).__init__()

        t = int(abs((log(channel, 2) + 1) / 2))
        k = t if t % 2 else t + 1
        self.pool = nn.AdaptiveAvgPool1d(1)
        self.ca_conv = nn.Conv1d(in_channels=1, out_channels=1, kernel_size=k, padding=int(k / 2), stride=1, bias=False)
        self.sa_conv = nn.Conv1d(in_channels=1, out_channels=1, kernel_size=7, padding=3, stride=1, bias=False)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        bs = int(x.shape[0] / TimeStep)
        u = torch.zeros((bs,) + x.shape[1:], device=x.device)
        o = torch.zeros(x.shape, device=x.device)
        for t in range(TimeStep):
            tmp = self.pool(x[t * bs:(t + 1) * bs, ...]).transpose(-1, -2)
            ca_w = self.ca_conv(tmp).transpose(-1, -2)
            sa_w = self.sa_conv(torch.mean(x[t * bs:(t + 1) * bs, ...], dim=1, keepdim=True))
            weight = self.sigmoid(ca_w * sa_w)
            info = weight * x[t * bs:(t + 1) * bs, ...]
            u = tau * u + info
            spike = spikefunc(u)
            u = u - spike
            o[t * bs:(t + 1) * bs, ...] = spike
        return o

    def extra_repr(self):
        return super().extra_repr() + f'attention spiking neuron, tau={tau}, Vth={Vth}'

class LIF(nn.Module):
    def __init__(self):
        super(LIF, self).__init__()
    def forward(self, x):
        bs = int(x.shape[0] / TimeStep)
        u = torch.zeros((bs,) + x.shape[1:], device=x.device)
        o = torch.zeros(x.shape, device=x.device)
        for t in range(TimeStep):
            u = tau * u + x[t * bs:(t + 1) * bs, ...]
            o[t * bs:(t + 1) * bs, ...] = spikefunc(u)
            u = u - spikefunc(u)
        return o

    def extra_repr(self):
        return f'LIF neuron, tau={tau}, Vth={Vth}'


class SpikingBasicBlock(nn.Module):
    expansion = 1

    def __init__(self, in_planes, planes, stride):
        super(SpikingBasicBlock, self).__init__()
        self.conv1 = nn.Conv1d(in_planes, planes, 3, stride, 1, bias=False)
        self.bn1 = nn.BatchNorm1d(planes)
        self.conv2 = nn.Conv1d(planes, planes, 3, 1, 1, bias=False)
        self.bn2 = nn.BatchNorm1d(planes)

        self.spike_func = ASN(channel=planes)
        # self.spike_func = LIF()
        self.spike_func2 = ASN(channel=planes)
        # self.spike_func2 = LIF()
        self.shortcut = nn.Sequential()

        if stride != 1 or in_planes != planes:
            self.shortcut = nn.Sequential(
                nn.Conv1d(in_planes, planes, 1, stride, bias=False),
                nn.BatchNorm1d(planes),
            )

    def forward(self, x):
        out = self.spike_func(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        out += self.shortcut(x)
        out = self.spike_func2(out)
        return out

class AttSpikingBasicBlock(nn.Module):
    expansion = 1

    def __init__(self, in_planes, planes, stride):
        super(AttSpikingBasicBlock, self).__init__()
        self.conv1 = nn.Conv1d(in_planes, planes, 3, stride, 1, bias=False)
        self.bn1 = nn.BatchNorm1d(planes)
        self.conv2 = nn.Conv1d(planes, planes, 3, 1, 1, bias=False)
        self.bn2 = nn.BatchNorm1d(planes)

        self.spike_func = ASN(channel=planes)
        self.spike_func2 = ASN(channel=planes)
        self.shortcut = nn.Sequential()


        t = int(abs((log(planes, 2) + 1) / 2))
        k = t if t % 2 else t + 1
        self.pool = nn.AdaptiveAvgPool1d(1)
        self.ca_conv = nn.Conv1d(in_channels=1, out_channels=1, kernel_size=k, padding=int(k / 2), stride=1, bias=False)
        self.sa_conv = nn.Conv1d(in_channels=1, out_channels=1, kernel_size=7, padding=3, stride=1, bias=False)
        self.sigmoid = nn.Sigmoid()

        if stride != 1 or in_planes != planes:
            self.shortcut = nn.Sequential(
                nn.Conv1d(in_planes, planes, 1, stride, bias=False),
                nn.BatchNorm1d(planes),
            )

    def forward(self, x):
        out = self.spike_func(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        
        tmp = self.pool(out).transpose(-1, -2)
        ca_w = self.sigmoid(self.ca_conv(tmp).transpose(-1, -2))
        out = out * ca_w
        sa_w = self.sa_conv(torch.mean(out, dim=1, keepdim=True))
        sa_w = self.sigmoid(sa_w)
        out = out * sa_w

        out += self.shortcut(x)
        out = self.spike_func2(out)

        return out

class BLock_Layer(nn.Module):
    def __init__(self, block, in_planes, planes, num_block, downsample):
        super(BLock_Layer, self).__init__()
        layers = []
        if downsample:
            layers.append(block(in_planes, planes, 2))
        else:
            layers.append(block(in_planes, planes, 1))
        for _ in range(1, num_block):
            layers.append(block(planes, planes, 1))
        self.execute = nn.Sequential(*layers)

    def forward(self, x):
        return self.execute(x)

class SpikingResNet18(nn.Module):
    def __init__(self, block=SpikingBasicBlock):
        super(SpikingResNet18, self).__init__()

        self.conv1 = nn.Conv1d(1, 64, kernel_size=3, padding=1, stride=1, bias=False)
        self.bn1 = nn.BatchNorm1d(64)
        self.layer1 = BLock_Layer(block, 64, 64, 2, False)
        self.layer2 = BLock_Layer(block, 64, 128, 2, True)
        self.layer3 = BLock_Layer(block, 128, 256, 2, True)
        self.layer4 = BLock_Layer(block, 256, 512, 2, True)
        self.avg_pool = nn.AdaptiveAvgPool1d((1))
        self.fc = nn.Linear(512, 15)

        self.spike_func = LIF()

        for m in self.modules():
            if isinstance(m, nn.Linear) or isinstance(m, nn.Conv1d):
                nn.init.kaiming_normal_(m.weight)

    def forward(self, x):
        out = self.spike_func(self.bn1(self.conv1(x.unsqueeze(1))))
        out = self.layer1(out)
        out = self.layer2(out)
        out = self.layer3(out)
        out = self.layer4(out)
        out = self.avg_pool(out)
        out = out.view(out.shape[0], -1)
        out = self.fc(out)
        bs = int(out.shape[0] / TimeStep)
        o = torch.zeros((bs,) + out.shape[1:], device=out.device)
        for t in range(TimeStep):
            o += out[t*bs:(t+1)*bs, ...]
        o /= TimeStep
        return o


class MRASNN(nn.Module):
    def __init__(self):
        super(MRASNN, self).__init__()
        self.coding3 = nn.Sequential(
            nn.Conv1d(in_channels=1, out_channels=32, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm1d(32),
            ASN(channel=32),
            nn.AvgPool1d(2),
            nn.Conv1d(in_channels=32, out_channels=64, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm1d(64)
        )
        self.coding5 = nn.Sequential(
            nn.Conv1d(in_channels=1, out_channels=32, kernel_size=5, stride=1, padding=2),
            nn.BatchNorm1d(32),
            ASN(channel=32),
            nn.AvgPool1d(2),
            nn.Conv1d(in_channels=32, out_channels=64, kernel_size=5, stride=1, padding=2),
            nn.BatchNorm1d(64),
        )
        self.coding7 = nn.Sequential(
            nn.Conv1d(in_channels=1, out_channels=32, kernel_size=7, stride=1, padding=3),
            nn.BatchNorm1d(32),
            ASN(channel=32),
            nn.AvgPool1d(2),
            nn.Conv1d(in_channels=32, out_channels=64, kernel_size=7, stride=1, padding=3),
            nn.BatchNorm1d(64),
        )
        self.sn = ASN(channel=192)
        self.layer2 = BLock_Layer(AttSpikingBasicBlock, 192, 256, 1, True)
        self.layer3 = BLock_Layer(AttSpikingBasicBlock, 256, 512, 1, True)
        self.adpool = nn.AdaptiveAvgPool1d(1)
        self.classifier = nn.Linear(512, 15, bias=False)
        self.eca_conv = nn.Conv1d(1, 1, kernel_size=7, padding=3, bias=False)

    def forward(self, x):
        o3 = self.coding3(x.unsqueeze(1))
        o5 = self.coding5(x.unsqueeze(1))
        o7 = self.coding7(x.unsqueeze(1))
        x = torch.cat((o3, o5, o7), dim=1)

        y = self.adpool(x)
        y = self.eca_conv(y.transpose(-1, -2)).transpose(-1, -2)
        y = torch.sigmoid(y)
        x = x * y.expand_as(x)

        out = self.sn(x)

        out = self.layer2(out)
        out = self.layer3(out)

        out = self.adpool(out)
        out = out.view(out.shape[0], -1)
        out = self.classifier(out)

        bs = int(out.shape[0] / TimeStep)
        o = torch.zeros((bs,) + out.shape[1:], device=out.device)
        for t in range(TimeStep):
            o += out[t * bs:(t + 1) * bs, ...]
        o /= TimeStep

        return o
