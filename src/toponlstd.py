"""
a pytorch topo-nlstd layer.
"""

from __future__ import absolute_import
from __future__ import division
from __future__ import print_function

import os
import sys

import numpy as np
import math

import matplotlib.pyplot as plt

from topoloss import topoloss
from PIL import Image

import logging
import warnings

logging.basicConfig(format='%(asctime)s %(levelname)s %(message)s',
                    level=logging.INFO,
                    stream=sys.stdout)

try:
    import pyinn as P

    has_pyinn = True
except ImportError:
    #  PyInn is required to use our cuda based nonlocal_conv-passing implementation
    #  Torch 0.4 provides a im2col operation, which will be used instead.
    #  It is ~15% slower.
    has_pyinn = False
    pass

import torch
import torch.nn as nn
from torch.nn import functional as nnfun
from torch.autograd import Variable
from torch.nn.parameter import Parameter

import torch.nn.functional as F

import gc

import torch.optim as optim


class CustomOptimizer(optim.AdamW):
    def zero_grad(self, set_to_none=False):
        for group in self.param_groups:
            for p in group['params']:
                if p.grad is not None:
                    # 替换掉 in-place 的 detach_() 操作
                    p.grad = p.grad.detach()  # 使用 detach() 替代 detach_()
                    if set_to_none:
                        p.grad = None
                    else:
                        p.grad.zero_()



class nlstd_topo_layer(nn.Module):
    """ Implements std with hand-crafted features.

        It uses the more generic std class as basis and utilizes a config
        dict to easily set hyperparameters and follows the design choices of:
        Philipp Kraehenbuehl and Vladlen Koltun, "Efficient Inference in Fully
        "Connected stds with Gaussian Edge Pots" (arxiv.org/abs/1210.5644)
    """

    def __init__(self, conf, shape, nclasses=None):
        super(nlstd_topo_layer, self).__init__()

        self.conf = conf
        self.shape = shape
        self.nclasses = nclasses
        self.num_iter = conf['num_iter']
        self.topo_iter = conf['topo_iter']
        self.img_name = conf['img_name']
        self.topo_dim = conf['topo_dim']
        self.trainable = conf['trainable']

        if not conf['trainable_bias']:
            self.register_buffer('mesh', self._create_mesh())
            # print('i am here')
        else:
            self.register_parameter('mesh', Parameter(self._create_mesh()))

        if self.trainable:
            def register(name, tensor):
                self.register_parameter(name, Parameter(tensor))
        else:
            def register(name, tensor):
                self.register_buffer(name, Variable(tensor))

        register('pos_sdims', torch.Tensor([1 / conf['pos_feats']['sdims']]))

        if conf['col_feats']['use_bias']:
            register('col_sdims',
                     torch.Tensor([1 / conf['col_feats']['sdims']]))
            # print('i am here')
        else:
            self.col_sdims = None

        register('col_schan', torch.Tensor([1 / conf['col_feats']['schan']]))
        register('col_compat', torch.Tensor([conf['col_feats']['compat']]))
        register('pos_compat', torch.Tensor([conf['pos_feats']['compat']]))

        if conf['reg_lambda'] is None:
            reg_lambda = None
        elif conf['reg_lambda'] == 'scalar':
            val = conf['reg_lambda_init']
            reg_lambda = torch.Tensor([val])
        elif conf['reg_lambda'] == 'vector':
            val = conf['reg_lambda_init']
            reg_lambda = val * torch.ones(1, nclasses, 1, 1)

        self.std_compute = std(
            shape, nclasses, mode="col", conf=conf,
            use_gpu=True, neighborhood_size=conf['neighborhood_size'],
            norm=conf['norm'], blur=conf['blur'], trainable=conf['trainable'],
            reg_lambda=reg_lambda,
            final_softmax=conf['final_softmax'],
            pyinn=conf['pyinn'])

        return

    def forward(self, unary, img):
        """ Run a forward pass through std.

        Arguments:
            unary: torch.Tensor with shape [bs, num_classes, height, width].
                The unary predictions. Logsoftmax is applied to the unaries
                during iteration. When using CNNs don't apply softmax,
                use unnormalized output (logits) instead.

            img: torch.Tensor with shape [bs, 3, height, width]
                The input image. Default config assumes image
                data in [0, 255]. For normalized images adapt
                `schan`. Try schan = 0.1 for images in [-0.5, 0.5]
        """

        conf = self.conf

        bs, c, x, y = img.shape

        pos_feats = self.create_position_feats(sdims=self.pos_sdims, bs=bs)
        col_feats = self.create_colour_feats(
            img, sdims=self.col_sdims, schan=self.col_schan,
            bias=conf['col_feats']['use_bias'], bs=bs)

        compats = [self.pos_compat, self.col_compat]
        # print(compats)

        self.std_compute.nonlocal_integration([pos_feats, col_feats],
                                              compats, conf['merge'])

        prediction = self.std_compute.iteration(unary, num_iter=self.num_iter, topo_iter=self.topo_iter,
                                                topo_dim=self.topo_dim, img_name=self.img_name)

        self.std_compute.clean_filters()
        return prediction

    def _create_mesh(self, requires_grad=False):
        hcord_range = [range(s) for s in self.shape]
        mesh = np.array(np.meshgrid(*hcord_range, indexing='ij'),
                        dtype=np.float32)

        return torch.from_numpy(mesh)

    def create_colour_feats(self, img, schan, sdims=0.0, bias=True, bs=1):
        norm_img = img * schan

        if bias:
            # print('i am here')
            norm_mesh = self.create_position_feats(sdims=sdims, bs=bs)
            feats = torch.cat([norm_mesh, norm_img], dim=1)
        else:
            feats = norm_img
        return feats

    def create_position_feats(self, sdims, bs=1):
        if type(self.mesh) is Parameter:  # bug is not
            return torch.stack(bs * [self.mesh * sdims])
        else:
            # print(self.mesh*sdims)
            return torch.stack(bs * [Variable(self.mesh) * sdims])


def show_memusage(device=0, name=""):
    import gpustat
    gc.collect()
    gpu_stats = gpustat.GPUStatCollection.new_query()
    item = gpu_stats.jsonify()["gpus"][device]

    logging.info("{:>5}/{:>5} MB Usage at {}".format(
        item["memory.used"], item["memory.total"], name))


def _get_ind(dz):
    if dz == 0:
        return 0, 0
    if dz < 0:
        return 0, -dz
    if dz > 0:
        return dz, 0


def _negative(dz):
    """
    Computes -dz for numpy indexing. Goal is to use as in array[i:-dz].

    However, if dz=0 this indexing does not work.
    None needs to be used instead.
    """
    if dz == 0:
        return None
    else:
        return -dz


class spat_vary_conv():
    """ Perform the spatial varying convolution of std.
        referene: convCRF
    """

    def __init__(self, feat_list, compat_list, merge, npixels, nclasses,
                 norm="sym",
                 neighborhood_size=5, clip_edges=0, use_gpu=False,
                 blur=1, matmul=False, verbose=False, pyinn=False):

        assert (use_gpu)

        if not norm == "sym" and not norm == "none":
            raise NotImplementedError

        span = neighborhood_size // 2
        assert (neighborhood_size % 2 == 1)
        self.span = span
        self.neighborhood_size = neighborhood_size
        self.use_gpu = use_gpu
        self.verbose = verbose
        self.blur = blur
        self.pyinn = pyinn

        self.merge = merge

        self.npixels = npixels

        if not self.blur == 1 and self.blur % 2:
            raise NotImplementedError

        self.matmul = matmul

        self._gaus_list = []
        self._norm_list = []

        for feats, compat in zip(feat_list, compat_list):
            gaussian = self._create_convolutional_filters(feats)
            if not norm == "none":
                mynorm = self._get_norm(gaussian)
                self._norm_list.append(mynorm)
            else:
                self._norm_list.append(None)

            gaussian = compat * gaussian
            self._gaus_list.append(gaussian)

        if merge:
            self.gaussian = sum(self._gaus_list)
            if not norm == 'none':
                raise NotImplementedError

    def _get_norm(self, gaus):
        norm_tensor = torch.ones([1, 1, self.npixels[0], self.npixels[1]])
        normalization_feats = torch.autograd.Variable(norm_tensor)
        if self.use_gpu:
            normalization_feats = normalization_feats.cuda()

        norm_out = self._compute_gaussian(normalization_feats, gaussian=gaus)
        return 1 / torch.sqrt(norm_out + 1e-20)

    def _create_convolutional_filters(self, features):

        span = self.span

        bs = features.shape[0]

        if self.blur > 1:
            off_0 = (self.blur - self.npixels[0] % self.blur) % self.blur
            off_1 = (self.blur - self.npixels[1] % self.blur) % self.blur
            pad_0 = math.ceil(off_0 / 2)
            pad_1 = math.ceil(off_1 / 2)
            if self.blur == 2:
                assert (pad_0 == self.npixels[0] % 2)
                assert (pad_1 == self.npixels[1] % 2)

            features = torch.nn.functional.avg_pool2d(features,
                                                      kernel_size=self.blur,
                                                      padding=(pad_0, pad_1),
                                                      count_include_pad=False)

            npixels = [math.ceil(self.npixels[0] / self.blur),
                       math.ceil(self.npixels[1] / self.blur)]
            assert (npixels[0] == features.shape[2])
            assert (npixels[1] == features.shape[3])
        else:
            npixels = self.npixels

        gaussian_tensor = features.data.new(
            bs, self.neighborhood_size, self.neighborhood_size,
            npixels[0], npixels[1]).fill_(0)

        gaussian = Variable(gaussian_tensor)

        for dx in range(-span, span + 1):
            for dy in range(-span, span + 1):
                dx1, dx2 = _get_ind(dx)
                dy1, dy2 = _get_ind(dy)

                feat_t = features[:, :, dx1:_negative(dx2), dy1:_negative(dy2)]
                feat_t2 = features[:, :, dx2:_negative(dx1), dy2:_negative(dy1)]  # NOQA

                diff = feat_t - feat_t2
                diff_sq = diff * diff
                exp_diff = torch.exp(torch.sum(-0.5 * diff_sq, dim=1))

                gaussian[:, dx + span, dy + span,
                dx2:_negative(dx1), dy2:_negative(dy1)] = exp_diff

        return gaussian.view(
            bs, 1, self.neighborhood_size, self.neighborhood_size,
            npixels[0], npixels[1])

    def compute(self, input):
        if self.merge:
            pred = self._compute_gaussian(input, self.gaussian)
        else:
            assert (len(self._gaus_list) == len(self._norm_list))
            pred = 0
            for gaus, norm in zip(self._gaus_list, self._norm_list):
                pred += self._compute_gaussian(input, gaus, norm)

        return pred

    def _compute_gaussian(self, input, gaussian, norm=None):

        if norm is not None:
            input = input * norm

        shape = input.shape
        num_channels = shape[1]
        bs = shape[0]

        if self.blur > 1:
            off_0 = (self.blur - self.npixels[0] % self.blur) % self.blur
            off_1 = (self.blur - self.npixels[1] % self.blur) % self.blur
            pad_0 = int(math.ceil(off_0 / 2))
            pad_1 = int(math.ceil(off_1 / 2))
            input = torch.nn.functional.avg_pool2d(input,
                                                   kernel_size=self.blur,
                                                   padding=(pad_0, pad_1),
                                                   count_include_pad=False)
            npixels = [math.ceil(self.npixels[0] / self.blur),
                       math.ceil(self.npixels[1] / self.blur)]
            assert (npixels[0] == input.shape[2])
            assert (npixels[1] == input.shape[3])
        else:
            npixels = self.npixels

        if self.verbose:
            show_memusage(name="Init")

        if self.pyinn:
            input_col = P.im2col(input, self.neighborhood_size, 1, self.span)
        else:
            # An alternative implementation of num2col.
            #
            # This has implementation uses the torch 0.4 im2col operation.
            # This implementation was not avaible when we did the experiments
            # published in our paper. So less "testing" has been done.
            #
            # It is around ~20% slower then the pyinn implementation but
            # easier to use as it removes a dependency.
            input_unfold = F.unfold(input, self.neighborhood_size, 1, self.span)  # 滑动窗口,批量提取滑动局部区域块的张量为列向量
            input_unfold = input_unfold.view(
                bs, num_channels, self.neighborhood_size, self.neighborhood_size,
                npixels[0], npixels[1])
            input_col = input_unfold

        k_sqr = self.neighborhood_size * self.neighborhood_size

        if self.verbose:
            show_memusage(name="Im2Col")

        product = gaussian * input_col
        if self.verbose:
            show_memusage(name="Product")

        product = product.view([bs, num_channels,
                                k_sqr, npixels[0], npixels[1]])

        nonlocal_conv = product.sum(2)

        if self.verbose:
            show_memusage(name="FinalNorm")

        if self.blur > 1:
            in_0 = self.npixels[0]
            in_1 = self.npixels[1]
            nonlocal_conv = nonlocal_conv.view(bs, num_channels, npixels[0], npixels[1])
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                # Suppress warning regarding corner alignment
                nonlocal_conv = torch.nn.functional.upsample(nonlocal_conv,
                                                             scale_factor=self.blur,
                                                             mode='bilinear')

            nonlocal_conv = nonlocal_conv[:, :, pad_0:pad_0 + in_0, pad_1:in_1 + pad_1]
            nonlocal_conv = nonlocal_conv.contiguous()

            nonlocal_conv = nonlocal_conv.view(shape)
            assert (nonlocal_conv.shape == shape)

        if norm is not None:
            nonlocal_conv = norm * nonlocal_conv

        return nonlocal_conv


class std(nn.Module):
    """
    A class to build your own std based model.
    """

    def __init__(self, npixels, nclasses, conf,
                 mode="conv", neighborhood_size=5,
                 clip_edges=0, blur=1, use_gpu=False,
                 norm='sym', merge=False,
                 verbose=False, trainable=False,
                 reg_lambda=None,
                 final_softmax=True,
                 pyinn=False):

        super(std, self).__init__()
        self.nclasses = nclasses
        self.neighborhood_size = neighborhood_size
        self.clip_edges = clip_edges
        self.use_gpu = use_gpu
        self.mode = mode
        self.norm = norm
        self.merge = merge
        self.kernel = None
        self.verbose = verbose
        self.blur = blur
        self.final_softmax = final_softmax
        self.pyinn = pyinn
        self.conf = conf

        if self.use_gpu:
            if not torch.cuda.is_available():
                logging.error("GPU mode requested but not avaible.")
                logging.error("Please run using use_gpu=False.")
                raise ValueError

        self.npixels = npixels

        if type(npixels) is tuple or type(npixels) is list:
            self.height = npixels[0]
            self.width = npixels[1]
        else:
            self.npixels = npixels

        if trainable:
            def register(name, tensor):
                self.register_parameter(name, Parameter(tensor))
        else:
            def register(name, tensor):
                self.register_buffer(name, Variable(tensor))

        register('delta', torch.eye(nclasses, nclasses).unsqueeze(-1).unsqueeze(-1))
        register('entropy_eps', torch.FloatTensor([0.5]))
        register('eta', torch.FloatTensor([2]))
        if reg_lambda is None:
            self.reg_lambda = None
        else:
            register('reg_lambda', reg_lambda)

        self.topoenergy_fun = topoloss.TopoLoss((self.npixels[1], self.npixels[0]))

    def clean_filters(self):
        self.kernel = None

    def nonlocal_integration(self, feat_list, compat_list, merge):
        assert (len(feat_list) == len(compat_list))

        assert (self.use_gpu)

        self.kernel = spat_vary_conv(
            feat_list=feat_list,
            compat_list=compat_list,
            merge=merge,
            npixels=self.npixels,
            neighborhood_size=self.neighborhood_size,
            nclasses=self.nclasses,
            use_gpu=True,
            norm=self.norm,
            verbose=self.verbose,
            blur=self.blur,
            pyinn=self.pyinn)

    def iteration(self, unary, num_iter, topo_iter,topo_dim, img_name):
        # put data on log domain.
        topo_classID = 1

        if not os.path.exists("./" + img_name):
            os.mkdir("./" + img_name)

        if not self.conf['logsoftmax']:
            lg_unary = torch.log(unary)
            u = nn.functional.softmax(lg_unary, dim=1) * self.entropy_eps ** 2
        else:
            lg_unary = nnfun.log_softmax(unary, dim=1, _stacklevel=5)
            u = lg_unary * self.entropy_eps ** 2

            q = torch.zeros_like(u)

        for i in range(num_iter):
            if i <= 10:
                nonlocal_conv = self.kernel.compute(1.0 - 2.0 * u)
                nonlocal_conv = F.conv2d(nonlocal_conv, self.delta)
                if self.reg_lambda is None:
                    u = (lg_unary - nonlocal_conv) * self.entropy_eps ** 2
                else:
                    u = (lg_unary - self.reg_lambda * nonlocal_conv) * self.entropy_eps ** 2

            if i == 10:  # or self.final_softmax:
                w = u.clone()
                w = nn.functional.softmax(w*0.1, dim=1)

                for j in range(u.size()[0]):

                    w1 = nn.Parameter(w[j, topo_classID, :, :], requires_grad=True)
                    optimizer = optim.AdamW([w1], lr=3e-3)

                    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=100, gamma=0.9)
                    for k in range(topo_iter):

                        optimizer.zero_grad()
                        topoenergy = self.topoenergy_fun(w1, b=topo_dim)
                        topoenergy.requires_grad_(True)
                        topoenergy.backward()
                        optimizer.step()
                        scheduler.step()

                        print(k, topoenergy.item())
                        if k % 5 == 0:
                            plt.imshow(w[j, topo_classID, :, :].detach().cpu().numpy(),cmap='gray')
                            plt.savefig(f'./{img_name}/item{k}')

                        if k % 5 == 0:
                            img_array = (w[j, topo_classID, :, :].detach().cpu().numpy() > 0.5).astype(np.uint8) * 255

                            # 将numpy数组转换为PIL图像
                            img = Image.fromarray(img_array)  # 'L' 表示灰度模式

                            # 保存图像
                            img.save(f'./{img_name}/Bitem{k}.png')

                    w2 = torch.clamp(w1, 0, 1)

                    temp0 = w[j, :, :, :]
                    temp0[topo_classID, :, :] = 0
                    temp1 = (1.0 - w2) / temp0.sum(0, keepdim=True)
                    temp0 *= temp1

                    temp0[topo_classID, :, :] = w2
                    w[j, :, :, :] = temp0
                    # plt.imshow(u1.detach().cpu().numpy()>0.5,cmap='gray')
                    # plt.show()

            if i > 10:
                nonlocal_conv = self.kernel.compute(1.0 - 2.0 * u)
                nonlocal_conv = F.conv2d(nonlocal_conv, self.delta)
                for j in range(w.size()[0]):
                    q1 = q[j, topo_classID, :, :]

                    q1 = q1 + (w[j, topo_classID, :, :] - u[j, topo_classID, :, :])
                    q1 = torch.clamp(q1,-1,1)

                    q[j, topo_classID, :, :] = q1
                    for _ in range(1):

                        w1 = nn.Parameter(w[j, topo_classID, :, :], requires_grad=True)
                        optimizer = CustomOptimizer([w1], lr=3e-3)
                        scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=100, gamma=0.9)
                        topoenergy = self.topoenergy_fun(w1, b=topo_dim)
                        print(i, topoenergy.item())
                        topoenergy.requires_grad_(True)
                        topoenergy.backward()

                        w1.grad = w1.grad + self.eta * q1
                        optimizer.step()
                        scheduler.step()

                    # w2 = torch.clamp(w1, 0, 1)
                    #
                    # temp0 = w[j, :, :, :]
                    # temp0[topo_classID, :, :] = 0
                    # temp1 = (1.0 - w2) / temp0.sum(0, keepdim=True)
                    # temp0 *= temp1
                    #
                    # temp0[topo_classID, :, :] = w2
                    # w[j, :, :, :] = temp0

                if self.reg_lambda is None:
                    u = (lg_unary - nonlocal_conv + self.eta * q) * self.entropy_eps ** 2
                else:
                    u = (lg_unary - self.reg_lambda * nonlocal_conv + self.eta * q) * self.entropy_eps ** 2

            if not i == num_iter - 1 or self.final_softmax:
                u = nn.functional.softmax(u, dim=1)
                # if i % 10 == 0:
                #     plt.imshow(u[0, 1, ...].detach().cpu().numpy())
                #     plt.savefig(f'./{img_name}/item{i}')

            if i % 1 == 0:
                # plt.imshow(u[j, topo_classID, :, :].detach().cpu().numpy() > 0.5, cmap='gray')
                # plt.savefig(f'./{img_name}/Bitem{k}')
                # plt.pause(0.01)
                img_array = (u.argmax(1).squeeze(0).detach().cpu().numpy()).astype(np.uint8) * 255

                # 将numpy数组转换为PIL图像
                img = Image.fromarray(img_array)  # 'L' 表示灰度模式

                # 保存图像
                img.save(f'./{img_name}/u{i}.png')

            print('nsltd iter %d', i)
        return u