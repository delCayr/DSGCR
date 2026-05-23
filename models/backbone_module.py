# ------------------------------------------------------------------------
# BEAUTY DETR
# Copyright (c) 2022 Ayush Jain & Nikolaos Gkanatsios
# Licensed under CC-BY-NC [see LICENSE for details]
# All Rights Reserved
# ------------------------------------------------------------------------
# Parts adapted from Group-Free
# Copyright (c) 2021 Ze Liu. All Rights Reserved.
# Licensed under the MIT License.
# ------------------------------------------------------------------------
import torch
import torch.nn as nn
import sys
import os

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT_DIR = os.path.dirname(BASE_DIR)
sys.path.append(ROOT_DIR)
sys.path.append(os.path.join(ROOT_DIR, 'utils'))
sys.path.append(os.path.join(ROOT_DIR, 'pointnet2'))
sys.path.append(os.path.join(ROOT_DIR, 'ops', 'pt_custom_ops'))

from pointnet2_modules import PointnetSAModuleVotes


class Pointnet2Backbone(nn.Module):
    """
    Backbone network for point cloud feature learning.

    Based on Pointnet++ single-scale grouping network.

    Parameters
    ----------
    input_feature_dim: int
        Number of input channels in the feature descriptor for each point.
        e.g. 3 for RGB.
    """

    def __init__(self, input_feature_dim=0, width=1, depth=2, encoder=None,encoder_dim=288,pd_weight_usecolor=True):
        super().__init__()
        self.depth = depth
        self.width = width
 
        mlp_dims = [3 * int(pd_weight_usecolor), 64, 128, encoder_dim]
        self.pre_encoder = PointnetSAModuleVotes(
            radius=0.2,
            nsample=64,
            npoint=1024, #weight accord 2048
            mlp=mlp_dims,
            normalize_xyz=True,
        )
        self.encoder=encoder
    def _break_up_pc(self, pc):
        xyz = pc[..., 0:3].contiguous()
        features = (
            pc[..., 3:].transpose(1, 2).contiguous()
            if pc.size(-1) > 3 else None
        )

        return xyz, features

    def forward(self, pointcloud, text_feats,extend_text_masks=None,text_attention_mask_bool=None,end_points=None):
        """
        Forward pass of the network.

        Parameters
        ----------
        pointcloud: Variable(torch.cuda.FloatTensor)
            (B, N, 3 + input_feature_dim) tensor
            Point cloud to run predicts on
            Each point in the point-cloud MUST
            be formated as (x, y, z, features...)

        Returns
        ----------
        end_points: {XXX_xyz, XXX_features, XXX_inds}
            XXX_xyz: float32 Tensor of shape (B,K,3)
            XXX_features: float32 Tensor of shape (B,K,D)
            XXX-inds: int64 Tensor of shape (B,K) values in [0,N-1]
        """
        if not end_points:
            end_points = {}

        xyz, features = self._break_up_pc(pointcloud)       # ([B, 50000, 3]), [B, 3, 50000])

        b2_xyz,b2_features,b2_inds=self.pre_encoder(xyz,features=features) # (B,C,N) (12,384,2048)
        b2_features = b2_features.permute(0, 2 ,1) #B,N,C

        #pc input to have adapter encoder
        pc_out=self.encoder(b2_features,text_feats)

        end_points['fp2_features'] =  pc_out
        end_points['seed_inds']=b2_inds
        end_points['seed_xyz']=b2_xyz
        return end_points
