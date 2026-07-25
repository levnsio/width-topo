'''
This file to replace the sublevel.py in https://github.com/bruel-gabrielsson/TopologyLayer/tree/master/topologylayer/functional
Then Re-run the setup.py file according to the instructions in https://github.com/bruel-gabrielsson/TopologyLayer.
'''


from __future__ import print_function

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.autograd import Variable, Function
from .persistence import SimplicialComplex, persistenceForwardCohom, persistenceBackward, persistenceForwardHom


class soft_topo(nn.Module):
    def __init__(self, in_channel, half_kersize=1, k_learn=True):
        super(soft_topo, self).__init__()

        self.c = in_channel
        self.half_kernel = half_kersize
        self.kernel_size = 2 * half_kersize + 1
        self.padding = half_kersize
        self.trans = nn.MaxPool2d(2 * half_kersize + 1, 1, half_kersize)
        self.avgpool = nn.AvgPool2d(2 * half_kersize + 1, 1, half_kersize, count_include_pad=False, divisor_override=1)
        self.alpha = nn.Parameter(torch.FloatTensor([4.0]), requires_grad=True)
        self.beta = nn.Parameter(torch.FloatTensor([4.0]), requires_grad=True)
        self.a = nn.Parameter(torch.FloatTensor([1.0]), requires_grad=True)
        self.b = nn.Parameter(torch.FloatTensor([1.0]), requires_grad=True)

        self.conv_b = nn.Conv2d(1, 1, 2 * half_kersize + 1, 1, half_kersize)
        self.conv_d = nn.Conv2d(1, 1, 2 * half_kersize + 1, 1, half_kersize)

        ker_init = torch.zeros((2 * half_kersize + 1, 2 * half_kersize + 1), dtype=torch.float).cuda()
        ker_init[half_kersize, half_kersize] = 1
        ker_init = ker_init.expand(in_channel, 1, 2 * half_kersize + 1, 2 * half_kersize + 1)
        bias_init = torch.FloatTensor([0]).cuda()

        if k_learn:
            self.conv_b.weight = nn.Parameter(ker_init, requires_grad=True)
            self.conv_b.bias = nn.Parameter(bias_init, requires_grad=True)
            self.conv_d.weight = nn.Parameter(ker_init, requires_grad=True)
            self.conv_d.bias = nn.Parameter(bias_init, requires_grad=True)
        else:
            self.conv_b.weight = nn.Parameter(ker_init, requires_grad=False)
            self.conv_b.bias = nn.Parameter(bias_init, requires_grad=False)
            self.conv_d.weight = nn.Parameter(ker_init, requires_grad=False)
            self.conv_d.bias = nn.Parameter(bias_init, requires_grad=False)

    def connectivity_matrix(self, img):

        conn = F.unfold(img, kernel_size=self.kernel_size, stride=1, padding=self.padding)
        conn = conn.view(img.size(0), img.size(1), self.kernel_size * self.kernel_size, img.size(2), img.size(3)).permute(0,1,3,4,2)

        return conn

    def soft_minpool(self, unary):
        unary = self.conv_d(unary)
        unfolded = self.connectivity_matrix(unary)

        # 计算 Softmax 权重
        weights = F.softmax(-unfolded * (self.beta ** 2), dim=-1)

        # 加权求和
        pooled = (unfolded * weights).sum(dim=-1)
        entropy = (weights * torch.log(weights)).sum(dim=-1)

        erode = pooled + entropy / (self.beta ** 2)

        return erode

    def soft_maxpool(self, unary):
        unary = self.conv_b(unary)
        unfolded = self.connectivity_matrix(unary)

        # 计算 Softmax 权重
        weights = F.softmax(unfolded * (self.alpha ** 2), dim=-1)

        # 加权求和
        pooled = (unfolded * weights).sum(dim=-1)
        entropy = (weights * torch.log(weights)).sum(dim=-1)

        dilate = pooled - entropy / (self.alpha ** 2)

        return dilate

    def grad_max(self, unary, max_grad):

        max_unary = unary - self.trans(unary)
        max_exp_img = torch.exp((max_unary * (self.alpha ** 2)))
        avg_max = self.avgpool(max_exp_img)
        avg_max = max_grad / (avg_max+1e-15)
        max_weight = self.connectivity_matrix(avg_max)
        max_weight = max_weight.sum(dim=-1)
        grad_max = max_weight * max_exp_img

        return self.conv_b(grad_max)

    def grad_min(self, unary, min_grad):

        min_unary = unary + self.trans(-unary)
        min_exp_img = torch.exp(-(min_unary * (self.beta ** 2)))
        avg_min = self.avgpool(min_exp_img)
        avg_min = min_grad / (avg_min+1e-15)
        min_weight = self.connectivity_matrix(avg_min)
        min_weight = min_weight.sum(dim=-1)
        grad_min = min_weight * min_exp_img


        return self.conv_d(grad_min)

    def forward(self, unary, grad):
        b_grad = torch.relu(grad)
        d_grad = -torch.relu(-grad)

        unary_b = self.conv_b(unary)
        unary_d = self.conv_d(unary)

        # return self.a * b_grad + self.b * d_grad
        return self.a * self.grad_max(unary_b, b_grad) + self.b * self.grad_min(unary_d, d_grad)


class SubLevelSetDiagram(Function):
    """
    Compute sub-level set persistence on a space
    forward inputs:
        X - simplicial complex
        f - torch.float tensor of function values on vertices of X
        maxdim - maximum homology dimension
        alg - algorithm
            'hom' = homology (default)
            'hom2' = nz suppressing homology variant
            'cohom' = cohomology
    """
    @staticmethod
    def forward(ctx, X, f, maxdim, alg='hom'):
        ctx.retshape = f.shape
        ctx.f = f
        f = f.view(-1)
        device = f.device
        ctx.device = device
        X.extendFloat(f.cpu())
        if alg == 'hom':
            ret = persistenceForwardHom(X, maxdim, 0)
        elif alg == 'hom2':
            ret = persistenceForwardHom(X, maxdim, 1)
        elif alg == 'cohom':
            ret = persistenceForwardCohom(X, maxdim)
        ctx.X = X
        ret = [r.to(device) for r in ret]
        return tuple(ret)

    @staticmethod
    def backward(ctx, *grad_dgms):
        # print(grad_dgms)
        X = ctx.X
        device = ctx.device
        retshape = ctx.retshape
        grad_ret = [gd.cpu() for gd in grad_dgms]
        grad_f = persistenceBackward(X, grad_ret)
        grad_f = grad_f.view(retshape).to(device)
        topopoint = soft_topo(in_channel=1, half_kersize=2, k_learn=False).to(device)
        f = ctx.f
        grad_f = topopoint(f.expand(1,1,f.size()[0], f.size()[1]), grad_f.expand(1,1,f.size()[0], f.size()[1])).squeeze()
        return None, grad_f, None, None

    # def backward(ctx, *grad_dgms):
    #     # print(grad_dgms)
    #     X = ctx.X
    #     device = ctx.device
    #     retshape = ctx.retshape
    #     grad_ret = [gd.cpu() for gd in grad_dgms]
    #     grad_f = persistenceBackward(X, grad_ret)
    #     grad_f = grad_f.view(retshape).to(device)
    #     return None, grad_f, None, None
