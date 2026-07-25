from __future__ import print_function
# import gudhi
import matplotlib.pyplot as plt
import torch, torch.nn as nn
from topologylayer.nn import LevelSetLayer2D, SumBarcodeLengths, PartialSumBarcodeLengths


class TopoLoss(nn.Module):
    def __init__(self, size):
        super(TopoLoss, self).__init__()
        self.pdfn = LevelSetLayer2D(size=size, maxdim=1, sublevel=False, complex='delaunay')
        self.topfn1 = PartialSumBarcodeLengths(dim=0, skip=0)
        self.topfn2 = PartialSumBarcodeLengths(dim=0, skip=0)
        self.topfn3=PartialSumBarcodeLengths(dim=1, skip=0)
        self.topfn4=PartialSumBarcodeLengths(dim=1, skip=1)

    def forward(self, beta, b):
        dgminfo = self.pdfn(beta)
        topfn1=self.topfn1(dgminfo)
        topfn2=self.topfn2(dgminfo)
        if b == 1:
            topfn3=self.topfn3(dgminfo)
            topfn4=self.topfn4(dgminfo)
            topfn=topfn2+(topfn2-topfn1)+(topfn4+(topfn4-topfn3))
        elif b == 0:
            topfn=topfn2+(topfn2-topfn1)

        return topfn

