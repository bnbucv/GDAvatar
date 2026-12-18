# -*- coding: utf-8 -*-
#
# Max-Planck-Gesellschaft zur Förderung der Wissenschaften e.V. (MPG) is
# holder of all proprietary rights on this computer program.
# Using this computer program means that you agree to the terms 
# in the LICENSE file included with this software distribution. 
# Any use not explicitly granted by the LICENSE is prohibited.
#
# Copyright©2019 Max-Planck-Gesellschaft zur Förderung
# der Wissenschaften e.V. (MPG). acting on behalf of its Max Planck Institute
# for Intelligent Systems. All rights reserved.
#
# For comments or questions, please email us at deca@tue.mpg.de
# For commercial licensing contact, please contact ps-license@tuebingen.mpg.de

import torch
import torch.nn as nn
import numpy as np

from .lbs import *
import pickle
import os.path as osp

from pytorch3d.structures import Meshes
from pytorch3d.ops import SubdivideMeshes
from pytorch3d.io   import load_obj

def to_tensor(array, dtype=torch.float32):
    if 'torch.tensor' not in str(type(array)):
        return torch.tensor(array, dtype=dtype)
    
def to_np(array, dtype=np.float32):
    if 'scipy.sparse' in str(type(array)):
        array = array.todense()
    return np.array(array, dtype=dtype)

class Struct(object):
    def __init__(self, **kwargs):
        for key, val in kwargs.items():
            setattr(self, key, val)

class FLAME(nn.Module):
    """
    borrowed from https://github.com/soubhiksanyal/FLAME_PyTorch/blob/master/FLAME.py
    Given flame parameters this class generates a differentiable FLAME function
    which outputs the a mesh and 2D/3D facial landmarks
    """
    def __init__(
        self,
        flame_model_path:   str,
        lmk_embedding_path: str,
        flame_template_mesh_path: str,
        n_shape:            int,
        n_exp:              int,
        shape_params:       torch.Tensor,
        canonical_expression,
        canonical_pose:     int,
        device:             torch.device,
        factor:             int = 1
    ):
        super(FLAME, self).__init__()
        print("Setting up [FLAME]")
        print(f"Loading model from: {flame_model_path}")
        self.device = device
        self.dtype = torch.float32

        with open(flame_model_path, 'rb') as f:
            ss = pickle.load(f, encoding='latin1')
            flame_model = Struct(**ss)
        
        # begin: for plotting landmarks, to make sure that camera is correct. This is so hard to debug otherwise...
        lmk_embeddings = np.load(lmk_embedding_path, allow_pickle=True, encoding='latin1')
        lmk_embeddings = lmk_embeddings[()]

        parents = to_tensor(to_np(flame_model.kintree_table[0])).long()
        parents[0] = -1

        self.register_buffer('parents', parents)
        self.register_buffer('lmk_faces_idx', torch.from_numpy(lmk_embeddings['static_lmk_faces_idx']).long())
        self.register_buffer('dynamic_lmk_faces_idx', lmk_embeddings['dynamic_lmk_faces_idx'].long())
        self.register_buffer('dynamic_lmk_bary_coords', lmk_embeddings['dynamic_lmk_bary_coords'].to(self.dtype))
        self.register_buffer('full_lmk_faces_idx', torch.from_numpy(lmk_embeddings['full_lmk_faces_idx']).long())
        self.register_buffer(
            'lmk_bary_coords',
            torch.from_numpy(lmk_embeddings['static_lmk_bary_coords']).to(self.dtype)
        )
        self.register_buffer(
            'full_lmk_bary_coords',
            torch.from_numpy(lmk_embeddings['full_lmk_bary_coords']).to(self.dtype)
        )

        neck_kin_chain = []; NECK_IDX=1
        curr_idx = torch.tensor(NECK_IDX, dtype=torch.long)
        while curr_idx != -1:
            neck_kin_chain.append(curr_idx)
            curr_idx = self.parents[curr_idx]

        self.register_buffer('neck_kin_chain', torch.stack(neck_kin_chain))

        # add faces and uvs

        verts, faces, aux = load_obj(flame_template_mesh_path, load_textures=False)

        # vertex_uvs = aux.verts_uvs
        # face_uvs_idx = faces.textures_idx  # index into verts_uvs

        # # create uvcoords per face --> this is what you can use for uv map rendering
        # # range from -1 to 1 (-1, -1) = left top; (+1, +1) = right bottom
        # # pad 1 to the end
        # pad = torch.ones(vertex_uvs.shape[0], 1)
        # vertex_uvs = torch.cat([vertex_uvs, pad], dim=-1)
        # vertex_uvs = vertex_uvs * 2 - 1
        # vertex_uvs[..., 1] = -vertex_uvs[..., 1]

        # face_uv_coords = face_vertices(vertex_uvs[None], face_uvs_idx[None])[0]
        # self.register_buffer("face_uvcoords", face_uv_coords, persistent=False)
        self.register_buffer("faces", faces.verts_idx, persistent=False)

        # self.register_buffer("verts_uvs", aux.verts_uvs, persistent=False)
        # self.register_buffer("textures_idx", faces.textures_idx, persistent=False)
        # # Check our template mesh faces match those of FLAME:
        # assert (self.faces==torch.from_numpy(flame_model.f.astype('int64'))).all()


        self.register_buffer('faces_tensor', to_tensor(to_np(flame_model.f, dtype=np.int64), dtype=torch.long))
        # The vertices of the template model
        self.register_buffer('v_template', to_tensor(to_np(flame_model.v_template) * factor, dtype=self.dtype))
        # The shape components and expression
        shapedirs = to_tensor(to_np(flame_model.shapedirs), dtype=self.dtype)
        shapedirs = torch.cat([shapedirs[:,:,:n_shape], shapedirs[:,:,300:300+n_exp]], 2)
        self.register_buffer('shapedirs', shapedirs * factor)
        canonical_expression =canonical_expression[..., :n_exp]
        self.v_template = self.v_template + torch.einsum('bl,mkl->bmk', [shape_params.cpu(), self.shapedirs[:, :, :n_shape]]).squeeze(0)

        self.canonical_pose = torch.zeros(1, 15).float().to(self.device)
        self.canonical_pose[:, 6] = canonical_pose
        self.canonical_exp = canonical_expression.float().to(self.device)

        # The pose components
        num_pose_basis = flame_model.posedirs.shape[-1]
        posedirs = np.reshape(flame_model.posedirs, [-1, num_pose_basis]).T
        self.register_buffer('posedirs', to_tensor(to_np(posedirs) * factor, dtype=self.dtype))
        self.register_buffer('J_regressor', to_tensor(to_np(flame_model.J_regressor), dtype=self.dtype))
        parents = to_tensor(to_np(flame_model.kintree_table[0])).long(); parents[0] = -1
        self.register_buffer('parents', parents)
        self.register_buffer('lbs_weights', to_tensor(to_np(flame_model.weights), dtype=self.dtype))

        default_eyball_pose = torch.zeros([1, 6], dtype=self.dtype, requires_grad=False)
        self.register_parameter(
            'eye_pose',
            nn.Parameter(default_eyball_pose,requires_grad=False)
        )
        default_neck_pose = torch.zeros([1, 3], dtype=self.dtype, requires_grad=False)
        self.register_parameter(
            'neck_pose',
            nn.Parameter(default_neck_pose,requires_grad=False)
        )

        self.n_shape = n_shape
        self.n_exp = n_exp

        #添加代码
        self.vertex_num = self.v_template.shape[0]
        self.joint_num = self.J_regressor.shape[0]
        self.expr_vertex_idx = self.get_expr_vertex_idx(flame_model_path)

        # subdivider
        self.subdivider_list = self.get_subdivider(1)
        self.face_upsampled = self.subdivider_list[-1]._subdivided_faces.cpu().numpy()
        self.vertex_num_upsampled = int(np.max(self.face_upsampled)+1)        

    def get_expr_vertex_idx(self, flame_model_path):
        # FLAME 2020 has all vertices of expr_vertex_idx. use FLAME 2019
        flame_model_dir = osp.dirname(flame_model_path)
        with open(osp.join(flame_model_dir, '2019_generic_model.pkl'), 'rb') as f:
            flame_2019 = pickle.load(f, encoding='latin1')
        vertex_idxs = np.where((flame_2019['shapedirs'][:,:,300:300+self.n_exp] != 0).sum((1,2)) > 0)[0] # FLAME.SHAPE_SPACE_DIM == 300
        # exclude neck and eyeball regions
        flame_joints_name = ('Neck', 'Head', 'Jaw', 'L_Eye', 'R_Eye')
        expr_vertex_idx = []
        flame_vertex_num = flame_2019['v_template'].shape[0]
        is_neck_eye = torch.zeros((flame_vertex_num)).float()
        is_neck_eye[flame_2019['weights'].argmax(1)==flame_joints_name.index('Neck')] = 1
        is_neck_eye[flame_2019['weights'].argmax(1)==flame_joints_name.index('L_Eye')] = 1
        is_neck_eye[flame_2019['weights'].argmax(1)==flame_joints_name.index('R_Eye')] = 1
        for idx in vertex_idxs:
            if is_neck_eye[idx]:
                continue
            expr_vertex_idx.append(idx)

        expr_vertex_idx = np.array(expr_vertex_idx)
        return expr_vertex_idx       
    def get_subdivider(self, subdivide_num):
        vert = self.v_template.float().cuda()
        face = torch.LongTensor(self.faces).cuda()
        mesh = Meshes(vert[None,:,:], face[None,:,:])

        subdivider_list = [SubdivideMeshes(mesh)]
        for i in range(subdivide_num-1):
            mesh = subdivider_list[-1](mesh)
            subdivider_list.append(SubdivideMeshes(mesh))
        return subdivider_list
    
    def upsample_mesh(self, vert, feat_list=None):
        # face = torch.LongTensor(self.faces).cuda()
        face = torch.as_tensor(self.faces, dtype=torch.long, device=vert.device)
        mesh = Meshes(vert[None,:,:], face[None,:,:])
        if feat_list is None:
            for subdivider in self.subdivider_list:
                mesh = subdivider(mesh)
            vert = mesh.verts_list()[0]
            return vert
        else:
            feat_dims = [x.shape[1] for x in feat_list]
            feats = torch.cat(feat_list,1)
            for subdivider in self.subdivider_list:
                mesh, feats = subdivider(mesh, feats)
            vert = mesh.verts_list()[0]
            feats = feats[0]
            feat_list = torch.split(feats, feat_dims, dim=1)
            return vert, *feat_list  
        
    # def subdivide_mesh_and_uv(self, verts, faces, uvcoords, uvfaces, subdivide_num = 1):
    #     for _ in range(subdivide_num):
    #         mesh = Meshes(verts[None], faces[None])
    #         subdivider = SubdivideMeshes(mesh)
    #         mesh = subdivider(mesh)

    #         verts = mesh.verts_list()[0]
    #         faces = subdivider._subdivided_faces

    #         uvcoords, uvfaces = subdivide_uv(uvcoords, uvfaces)

    #     return verts, faces, uvcoords, uvfaces
    def subdivide_mesh_and_uv(self, uvcoords, uvfaces, subdivide_num = 1):
        for _ in range(subdivide_num):
            # mesh = Meshes(verts[None], faces[None])
            # subdivider = SubdivideMeshes(mesh)
            # mesh = subdivider(mesh)

            # verts = mesh.verts_list()[0]
            # faces = subdivider._subdivided_faces

            uvcoords, uvfaces = subdivide_uv(uvcoords, uvfaces)

        return uvcoords, uvfaces
    def forward(self, expression_params: torch.Tensor, full_pose: torch.Tensor):
        """
        FLAME mesh morphing

        Args:
            expression_params: torch.Size([bs, n_exp])
            full_pose:         torch.Size([bs, 15])

        Return:
            vertices:          torch.Size([bs, 5023, 3])
            pose_feature:      torch.Size([bs, 36]), flattening of the rotation metrices excluding the root
            transformations:   torch.Size([bs, 5, 4, 4]), rigid transformations for five nodes
        """
        batch_size = expression_params.shape[0]
        betas = torch.cat([torch.zeros(batch_size, self.n_shape).to(expression_params.device), expression_params[:, :self.n_exp]], dim=1)
        template_vertices = self.v_template.unsqueeze(0).expand(batch_size, -1, -1)
        vertices, pose_feature, transformations = lbs(
            betas, full_pose, template_vertices,
            self.shapedirs, self.posedirs,
            self.J_regressor, self.parents,
            self.lbs_weights, dtype=self.dtype
        )
        
        return vertices, pose_feature, transformations
    
    def forward_with_delta_blendshape(
            self,
            expression_params:  torch.Tensor,
            full_pose:          torch.Tensor,
            delta_shapedirs:    nn.Parameter = None,
            delta_posedirs:     nn.Parameter = None,
            delta_vertex:       nn.Parameter = None
        ):
        """
            FLAME mesh morphing with personalized blendshape and offset

            Args:
                expression_params: torch.Size([bs, n_exp])
                full_pose:         torch.Size([bs, 15])
                delta_shapedirs:   torch.Size([5023, 3, 400])
                delta_posedirs:    torch.Size([36, 5023 * 3])
                delta_vertex:      torch.Size([5023, 3])

            Return:
                vertices:          torch.Size([bs, 5023, 3])
                pose_feature:      torch.Size([bs, 36]), flattening of the rotation metrices excluding the root
                transformations:   torch.Size([bs, 5, 4, 4]), rigid transformations for five nodes
        """
        batch_size = expression_params.shape[0]
        betas = torch.cat([torch.zeros(batch_size, self.n_shape).to(expression_params.device), expression_params[:, :self.n_exp]], dim=1)
        
        if delta_vertex is None:
            verts = self.v_template.unsqueeze(0).expand(batch_size, -1, -1)
        else:
            verts = self.v_template.unsqueeze(0).expand(batch_size, -1, -1) + delta_vertex.unsqueeze(0).expand(batch_size, -1, -1)

        if delta_shapedirs is None:
            shapedirs = self.shapedirs
        else:
            shapedirs = self.shapedirs + delta_shapedirs

        if delta_posedirs is None:
            posedirs = self.posedirs
        else:
            posedirs = self.posedirs + delta_posedirs

        vertices, pose_feature, transformations = lbs(
            betas, full_pose, verts,
            shapedirs, posedirs,
            self.J_regressor, self.parents,
            self.lbs_weights, dtype=self.dtype
        )

        return vertices, pose_feature, transformations
    

    def forward_pts(self, pnts_c, betas, transformations, pose_feature, shapedirs, posedirs, lbs_weights, dtype=torch.float32, mask=None):
        """
            FLAME morphing for individual points, used in PointAvatar[1] and MonoGaussianAvatar[2]

            [1] PointAvatar, Zheng et al. https://arxiv.org/abs/2212.08377
            [2] MonoGaussianAvatar, Chen et al. https://dl.acm.org/doi/abs/10.1145/3641519.3657499
        """
        assert len(pnts_c.shape) == 2
        if mask is not None:
            pnts_c = pnts_c[mask]
            betas = betas[mask]
            transformations = transformations[mask]
            pose_feature = pose_feature[mask]
        num_points = pnts_c.shape[0]
        if shapedirs.shape[-1] > self.n_exp:
            canonical_exp = torch.cat([self.canonical_exp, torch.zeros(1, shapedirs.shape[-1] - self.n_exp).cuda()], dim=1)
        else:
            canonical_exp = self.canonical_exp
        pnts_c_original = inverse_pts(
            pnts_c, canonical_exp.expand(num_points, -1),
            self.canonical_transformations.expand(num_points, -1, -1, -1),
            self.canonical_pose_feature.expand(num_points, -1),
            shapedirs, posedirs, lbs_weights, dtype=dtype
        )
        pnts_p = forward_pts(
            pnts_c_original, betas,
            transformations,
            pose_feature,
            shapedirs, posedirs, lbs_weights, dtype=dtype
        )
        return pnts_p


# #UV细分
# def build_uv_edges(uvfaces: torch.Tensor):
#     """
#     uvfaces: (F, 3)
#     return: unique undirected edges (E, 2)
#     """
#     edges = torch.cat([
#         uvfaces[:, [0, 1]],
#         uvfaces[:, [1, 2]],
#         uvfaces[:, [2, 0]],
#     ], dim=0)

#     edges = torch.sort(edges, dim=1)[0]
#     edges = torch.unique(edges, dim=0)
#     return edges

# def subdivide_uv(uvcoords, uvfaces):

#     device = uvcoords.device
#     V = uvcoords.shape[0]
#     F = uvfaces.shape[0]

#     # =====================================================
#     # 1. FACE-LOCAL edges (DO NOT deduplicate)
#     # =====================================================
#     e01 = uvfaces[:, [0, 1]]
#     e12 = uvfaces[:, [1, 2]]
#     e20 = uvfaces[:, [2, 0]]

#     edges = torch.cat([e01, e12, e20], dim=0)  # (3F, 2)

#     # =====================================================
#     # 2. midpoint vertices (per-face-edge)
#     # =====================================================
#     uv_mid = (uvcoords[edges[:, 0]] + uvcoords[edges[:, 1]]) * 0.5

#     uvcoords_new = torch.cat([uvcoords, uv_mid], dim=0)

#     # =====================================================
#     # 3. deterministic indexing (NO dict, NO unique)
#     # =====================================================
#     idx_e01 = V + torch.arange(F, device=device)
#     idx_e12 = V + F + torch.arange(F, device=device)
#     idx_e20 = V + 2 * F + torch.arange(F, device=device)

#     # =====================================================
#     # 4. construct 4 faces per triangle
#     # =====================================================
#     f0 = torch.stack([uvfaces[:, 0], idx_e01, idx_e20], dim=1)
#     f1 = torch.stack([uvfaces[:, 1], idx_e12, idx_e01], dim=1)
#     f2 = torch.stack([uvfaces[:, 2], idx_e20, idx_e12], dim=1)
#     f3 = torch.stack([idx_e20, idx_e01, idx_e12], dim=1)

#     uvfaces_new = torch.cat([f0, f1, f2, f3], dim=0)

#     return uvcoords_new, uvfaces_new

# =========================================================
# 1. UV subdivision（严格对齐 3D SubdivideMeshes）
# =========================================================
def subdivide_uv(uvcoords: torch.Tensor, uvfaces: torch.Tensor):
    """
    Args:
        uvcoords: (V, 2)
        uvfaces : (F, 3)

    Returns:
        uvcoords_new: (V + 3F, 2)
        uvfaces_new : (4F, 3)
    """

    device = uvcoords.device
    V = uvcoords.shape[0]
    F = uvfaces.shape[0]

    # -------------------------------------------------
    # Step 1: face-local edges (IMPORTANT)
    # -------------------------------------------------
    v0 = uvfaces[:, 0]
    v1 = uvfaces[:, 1]
    v2 = uvfaces[:, 2]

    e01 = torch.stack([v0, v1], dim=1)
    e12 = torch.stack([v1, v2], dim=1)
    e20 = torch.stack([v2, v0], dim=1)

    edges = torch.cat([e01, e12, e20], dim=0)

    # -------------------------------------------------
    # Step 2: midpoint vertices
    # -------------------------------------------------
    uv_mid = (uvcoords[edges[:, 0]] + uvcoords[edges[:, 1]]) * 0.5
    uvcoords_new = torch.cat([uvcoords, uv_mid], dim=0)

    # -------------------------------------------------
    # Step 3: per-face edge index (NO dedup)
    # -------------------------------------------------
    idx_e01 = V + torch.arange(F, device=device)
    idx_e12 = V + F + torch.arange(F, device=device)
    idx_e20 = V + 2 * F + torch.arange(F, device=device)

    # -------------------------------------------------
    # Step 4: 4 subdivided faces per triangle
    # -------------------------------------------------
    f0 = torch.stack([v0, idx_e01, idx_e20], dim=1)
    f1 = torch.stack([v1, idx_e12, idx_e01], dim=1)
    f2 = torch.stack([v2, idx_e20, idx_e12], dim=1)
    f3 = torch.stack([idx_e20, idx_e01, idx_e12], dim=1)

    uvfaces_new = torch.cat([f0, f1, f2, f3], dim=0)

    return uvcoords_new, uvfaces_new


