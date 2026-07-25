import torch
import torch.nn as nn
import torch.nn.functional as F
import matplotlib.pyplot as plt
from PIL import Image
import numpy as np
import sys
sys.path.append('../..')
from topologylayer.nn import LevelSetLayer2D, SumBarcodeLengths, PartialSumBarcodeLengths
import os
os.environ["CUDA_VISIBLE_DEVICES"] = "3"
import matplotlib.pyplot as plt
import numpy as np
import torch.optim as optim


class CustomOptimizer(optim.Adam):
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

class TopLoss(nn.Module):
    def __init__(self, size):
        super(TopLoss, self).__init__()
        self.pdfn = LevelSetLayer2D(size=size, maxdim=1, sublevel=False, complex='delaunay')  # delaunay freudenthal
        self.topfn1 = PartialSumBarcodeLengths(dim=0, skip=0)
        self.topfn2 = PartialSumBarcodeLengths(dim=0, skip=0)
        self.topfn3 = PartialSumBarcodeLengths(dim=1, skip=0)
        self.topfn4 = PartialSumBarcodeLengths(dim=1, skip=2)

    def forward(self, beta):
        a = 1
        b = 1
        dgminfo = self.pdfn(beta)
        topfn1 = self.topfn1(dgminfo)
        topfn2 = self.topfn2(dgminfo)
        topfn3 = self.topfn3(dgminfo)
        topfn4 = self.topfn4(dgminfo)
        topfn = a * (topfn2 + (topfn2 - topfn1)) + b * topfn4 + b * (topfn4 - topfn3)

        return topfn


# from skimage.draw import disk
# 创建空白画布
# n = 60
# m = 20
# a = np.zeros((m, n), dtype=np.float32)
# # 绘制第一个圆（左侧）
# center1 = (10, 10)  # (y, x) 格式
# radius1 = 5
# rr, cc = disk(center1, radius1, shape=a.shape)
# a[rr, cc] = 1.0
#
# # 绘制第二个圆（右侧）
# center2 = (10, 50)  # (y, x) 格式
# radius2 = 5
# rr, cc = disk(center2, radius2, shape=a.shape)
# a[rr, cc] = 1.0
# # a[8:13, 15:46] = 0.4
# a[10, 15:46] = 0.4


# n = 45
# m = 45
# a = np.zeros((m, n)).astype(np.float32)
# a[5:40, 5:40] = 1
# a[10:35, 10:35] = 0
# a[5:10, 10:35] = 0.4
# # a[7, 10:35] = 0.1
# # a[5:35, 22] = 0.1
# # a[5:35, 20:25] = 0.4
# a[20:25, 20:25] = 1
# a[25:35, 20:25] = 0.4
# a[20:25, 10:20] = 0.4

n = 45
m = 35
a = np.zeros((m, n)).astype(np.float32)
a[5:30, 5:40] = 1
a[8:25, 10:35] = 0
a[5:8, 10:35] = 0.4

a[15:25, 15:30] = 1
a[10:25, 18:27] = 0
a[25:30, 20:25] = 1
a[15:18, 18:27] = 0.4


# gauss = np.random.normal(0, 0.5, (m,n)).astype(np.float32)
# r = np.random.random((m,n)).astype(np.float32)
# a = a + gauss
# a = np.clip(a, 0, 1)
# print(a.shape)
# exit()
a = torch.from_numpy(a)
# plt.imshow(a>0.5,cmap='gray')
plt.imshow(a)
plt.show()

u = torch.autograd.Variable(a.cuda(), requires_grad=True)

loss_fun = TopLoss((n, m))

optimizer = torch.optim.AdamW([u], lr=1e-2)
# optimizer = CustomOptimizer([u], lr=1e-2)

scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=100, gamma=0.9)
os.makedirs(f"./result", exist_ok=True)
for i in range(500):

    optimizer.zero_grad()

    e = loss_fun(u)
    e.backward()
    optimizer.step()
    scheduler.step()

    if (i % 10) == 0:
        print('loss=', e.item())
        plt.imshow(u.squeeze(0).squeeze(0).detach().cpu().numpy() > 0.5, 'gray')
        plt.savefig(f'./result/{i}')
        plt.pause(0.01)
        plt.clf()

    if (i % 10) == 0:
        plt.imshow(u.squeeze(0).squeeze(0).detach().cpu().numpy(), cmap='gray')
        plt.savefig(f'./result/{i}_gray')
        plt.pause(0.01)
        plt.clf()

plt.close()
r = u.squeeze().detach().cpu().numpy()
plt.imshow(r > 0.5, 'gray')
plt.savefig(f'./result/00')

exit()

