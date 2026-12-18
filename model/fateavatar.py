import copy
import torch
import torch.nn as nn

from flame.FLAME            import FLAME

from pytorch3d.io   import load_obj
from pytorch3d.ops  import knn_points
from pytorch3d.transforms import (
    quaternion_to_axis_angle,
    matrix_to_quaternion,
    quaternion_multiply
)

from volume_rendering.camera_3dgs       import Camera
from volume_rendering.gaussian_model    import GaussianModel
from volume_rendering.render_3dgs       import render
from volume_rendering.mesh_sampling     import (
    uniform_sampling_barycoords,
    reweight_uvcoords_by_barycoords,
    reweight_verts_by_barycoords
)
from volume_rendering.mesh_compute      import (
    compute_face_orientation,
    compute_face_normals
)

from tools.util import get_bg_color
from tools.gs_utils.general_utils   import inverse_sigmoid
from tools.gs_utils.sh_utils        import RGB2SH

import warnings
warnings.filterwarnings("ignore", message="No mtl file provided")
warnings.filterwarnings("ignore", message="Mtl file does not exist")

from flame.lbs import *
from pytorch3d.transforms import matrix_to_rotation_6d, axis_angle_to_matrix

from tools.uv_utils import PositionMapGenerator, load_uv_region_masks
from networks.dual_branch import DualBranchUNet
#-------------------------------------------------------------------------------#

class FateAvatar(nn.Module):
    def __init__(
            self,
            shape_params,
            img_res,
            canonical_expression,
            canonical_pose,
            background_color,
            cfg_model,
            device
        ):
        super().__init__()

        self.uv_resolution = cfg_model.tex_size # UV纹理分辨率（用于贴图）
        self.shell_len     = cfg_model.normal_offset  # 法线偏移长度（用于法线外壳）
        self.rodriguez_rotation = True # 是否使用Rodriguez旋转表示
        self.max_sh_degree = 0  # SH (Spherical Harmonics) 最大阶数, 此处只使用0阶

        self.device = device  # 模型所在设备 (CPU / GPU)

        self.bg_color = get_bg_color(background_color).to(self.device)   # 背景颜色，tensor形式

        self.img_res = img_res    # 图像分辨率 [H, W]

        self.cfg_model = cfg_model  # 模型配置参数字典

        self.shape_params           = shape_params  # FLAME shape 参数
        self.canonical_expression   = canonical_expression  # canonical 表情
        self.canonical_pose         = canonical_pose  # canonical pose

        self._register_flame(  # 注册 FLAME 模型
            flame_path  = './weights/generic_model.pkl', # flame_path: 通用 FLAME 模型权重
            landmark_embedding_path = './weights/landmark_embedding.npy',  # landmark_embedding_path: landmark embedding 用于人脸关键点约束
            flame_template_mesh_path='./weights/head_template_mouth_close.obj'
        )

        # with torch.no_grad():
        #     new_template = shorten_flame_lower_neck(
        #         self.flame.v_template,
        #         # 只处理最低18%的区域
        #         neck_height_ratio=0.18,
        #         # 脖子缩短35%
        #         height_scale=0.60,
        #         # 底部缩小35%
        #         bottom_scale=0.60
        #     )

        #     self.flame.v_template.copy_(new_template)


        #插入细分信息
        verts_cano = self.flame.v_template.cuda()
        xyz = self.flame.upsample_mesh(verts_cano)
        # 2. 获取SMPLX的蒙皮权重和各种变换矩阵
        skinning_weight = self.flame.lbs_weights.float() # 线性混合蒙皮权重
        pose_dirs = self.flame.posedirs.permute(1,0).reshape(self.flame.vertex_num,3*(self.flame.joint_num-1)*9) # 姿态依赖的形变
        shape_dirs = self.flame.shapedirs.view(self.flame.vertex_num,3*(self.flame.n_shape + self.flame.n_exp))
        J_regressor = self.flame.J_regressor.T
        is_face_expr = torch.zeros((self.flame.v_template.shape[0],1)).float().cuda()
        is_face_expr[self.flame.expr_vertex_idx] = 1.0 
        is_face_expr_pre = is_face_expr[:,0] > 0  # 将掩码转换为布尔值
        _, skinning_weight, pose_dirs, shape_dirs, J_regressor, is_face_expr = self.flame.upsample_mesh(torch.ones((self.flame.vertex_num,3)).float().cuda(), [skinning_weight, pose_dirs, shape_dirs, J_regressor, is_face_expr])
        
        # 6. 重新组织上采样后的数据
        pose_dirs = pose_dirs.reshape(self.flame.vertex_num_upsampled*3,(self.flame.joint_num-1)*9).permute(1,0) 
        shape_dirs = shape_dirs.view(self.flame.vertex_num_upsampled,3,(self.flame.n_shape + self.flame.n_exp))
        J_regressor = J_regressor.T
        row_sums = J_regressor.sum(dim=1, keepdim=True)
        J_regressor = J_regressor / row_sums
        is_face_expr = is_face_expr[:,0] > 0  # 将掩码转换为布尔值

        self.register_buffer('xyz_cano', xyz)  # 位置编码网格
        self.register_buffer('skinning_weight', skinning_weight)  # 蒙皮权重
        self.register_buffer('pose_dirs', pose_dirs) # 姿态依赖形变
        self.register_buffer('shape_dirs', shape_dirs)
        self.register_buffer('J_regressor', J_regressor)
        self.register_buffer('is_face_expr', is_face_expr) # 表情区域掩码
        self.register_buffer('is_face_expr_pre', is_face_expr_pre) # 表情区域掩码

        # template_path='./weights/head_template_mouth_close.obj'
        # verts, faces, aux = load_obj(template_path)
        # verts = verts.cuda()
        # xyz = self.flame.upsample_mesh(verts)

        self._register_template_mesh(template_path='./weights/head_template_mouth_close.obj')   # 注册模板网格（头部 OBJ 模型）

        mean_scaling, max_scaling, scale_init = self.get_init_scale_by_knn(self.verts_sampling)  # 根据 KNN 采样初始化尺度

        self.register_buffer('mean_scaling', mean_scaling)
        self.register_buffer('max_scaling', max_scaling)
        self.register_buffer('scale_init', scale_init)

        # self._register_texture_map(tex_size=self.uv_resolution)
        self._register_init_gaussian()   # 初始化 Gaussian 结构

        _, face_scaling_canonical    = compute_face_orientation(self.canonical_verts.squeeze(0), self.faces, return_scale=True)   # 计算 canonical 头部的面部方向和尺度
        self.register_buffer('face_scaling_canonical', face_scaling_canonical)

        # 1. 三平面表示参数（用于几何和外观编码） # 三平面表示：三个正交的特征平面（XY、XZ、YZ）
        self.triplane_head = nn.Parameter(torch.zeros((3, 32, 128, 128), device='cuda', dtype=torch.float32))
        #第一阶段网络
        # 2. 几何网络：从三平面特征预测几何属性
        self.geo_net = self.make_linear_layers([3 * 32, 128, 128, 128],use_gn=True).cuda()
        self.mean_offset_net = self.make_linear_layers([128, 3], relu_final=False).cuda() # 均值偏移
        # # # 3. 几何偏移网络：考虑姿态依赖的几何变化 # 输入：三平面特征 + 关节旋转信息 (smpl_x.joint_num-1)*6 (旋转矩阵的6D表示)
        # self.geo_offset_net = self.make_linear_layers([3 * 32+(self.flame.joint_num-1)*6, 128, 128, 128], use_gn=True).cuda()
        # self.mean_offset_offset_net = self.make_linear_layers([128, 3], relu_final=False).cuda() # 额外的均值偏移

        self.stage_app_initialized = False




        # 可学习的 FLAME delta 参数
        self.delta_shapedirs    = torch.zeros_like(self.flame.shapedirs).to(self.device) # delta_shapedirs: 形状偏移（修正 FLAME shape）
        # self.delta_shapedirs    = nn.Parameter(self.delta_shapedirs.requires_grad_(True))
        self.delta_shapedirs    = nn.Parameter(self.delta_shapedirs)
        self.delta_shapedirs.requires_grad_(False)

        # #expr相关
        # self.delta_shapedirs = nn.Parameter(torch.zeros(self.is_face_expr_pre.sum(), 3, self.flame.n_exp, device=self.device))
        # self.delta_shapedirs.requires_grad_(False)

        self.delta_posedirs     = torch.zeros_like(self.flame.posedirs).to(self.device)  # delta_posedirs: 姿态偏移（修正 FLAME pose）
        # self.delta_posedirs     = nn.Parameter(self.delta_posedirs.requires_grad_(True))
        self.delta_posedirs     = nn.Parameter(self.delta_posedirs)
        self.delta_posedirs.requires_grad_(False)

        # #顶点偏移不要了
        # self.delta_vertex       = torch.zeros_like(self.flame.v_template).to(self.device)
        # self.delta_vertex       = nn.Parameter(self.delta_vertex.requires_grad_(True))   # delta_vertex: 顶点偏移（个性化头部几何）

        neighbor_idxs, neighbor_weights = build_laplacian_neighbors(
            vertex_num=self.flame.vertex_num_upsampled,
            face=self.flame.face_upsampled,
            neighbor_max_num=10
        )

        self.register_buffer('neighbor_idxs', neighbor_idxs)
        self.register_buffer('neighbor_weights', neighbor_weights)

        uv_mask = self.get_uv_mask()
        self.dual_branch_net = DualBranchUNet(
                    device="cuda",
                    uv_sample_coords=self.uvcoords,
                    uv_mask=uv_mask,
                    reference_image=None,
                    position_map=None,
                )
    
    def make_linear_layers(self, feat_dims, relu_final=True, use_gn=False):
        layers = []
        for i in range(len(feat_dims)-1):
            layers.append(nn.Linear(feat_dims[i], feat_dims[i+1]))

            # Do not use ReLU for final estimation
            if i < len(feat_dims)-2 or (i == len(feat_dims)-2 and relu_final):
                if use_gn:
                    layers.append(nn.GroupNorm(4, feat_dims[i+1]))
                layers.append(nn.ReLU(inplace=True))

        return nn.Sequential(*layers)
    
    def _register_flame(self, flame_path, landmark_embedding_path, flame_template_mesh_path): # 注册 FLAME 模型，并计算 canonical 头部顶点和 pose 特征

        self.flame = FLAME( # 1️⃣ 初始化 FLAME 模型
            flame_path,
            landmark_embedding_path,
            flame_template_mesh_path,
            n_shape              = self.cfg_model.n_shape,   # FLAME shape 参数维度
            n_exp                = self.cfg_model.n_exp,   # FLAME expression 参数维度
            shape_params         = self.shape_params,     # shape 参数
            canonical_expression = self.canonical_expression,    # canonical expression
            canonical_pose       = self.canonical_pose,     # canonical pose
            device               = self.device       # 模型所在设备
        ).to(self.device)
        
        canonical_verts, canonical_pose_feature, canonical_transformations = self.flame(   # 2️⃣ 前向计算 canonical 顶点和 pose 特征
            expression_params = self.flame.canonical_exp,
            full_pose         = self.flame.canonical_pose
        )
        
        # make sure call of FLAME is successful  # 3️⃣ 保存 canonical 信息到对象中
        self.canonical_verts                    = canonical_verts
        self.flame.canonical_verts              = canonical_verts.squeeze(0)
        self.flame.canonical_pose_feature       = canonical_pose_feature
        self.flame.canonical_transformations    = canonical_transformations
    
    def _register_template_mesh(self, template_path): #注册模板网格（head template OBJ），并生成 UV 采样点和顶点采样点

        #----------------   load head mesh & process UV ----------------#
        verts, faces, aux = load_obj(template_path)  # 1️⃣ 读取头部 OBJ 模型

        uvcoords    = aux.verts_uvs  # 顶点 UV 坐标
        uvfaces     = faces.textures_idx  # 面对应 UV 索引
        faces       = faces.verts_idx   # 面的顶点索引

        face_index, bary_coords = uniform_sampling_barycoords(   # 2️⃣ 在网格表面均匀采样 UV 坐标 - 使用 barycentric coordinates 对每个面进行均匀采样
            num_points    = self.uv_resolution * self.uv_resolution,  # 采样点数量
            tex_coord     = uvcoords,
            uv_faces      = uvfaces
        )#到这一步，知道了采样点在哪个三角面片上，在三角面片的哪个位置

        uvcoords_sample = reweight_uvcoords_by_barycoords( # 3️⃣ 根据 barycentric weights 重算 UV 坐标
            uvcoords    = uvcoords,
            uvfaces     = uvfaces,
            face_index  = face_index,
            bary_coords = bary_coords
        )#上一步函数得到了三角面片和在三角面片的位置，现在要算出这个点的UV坐标
        
        uvcoords_sample = uvcoords_sample[...,:2]  # 只保留 U、V 两个通道
        # 4️⃣ 将模板信息注册为 buffer
        self.register_buffer('uvcoords', uvcoords)  # 原始顶点 UV-每个顶点在贴图上的坐标（二维坐标 U,V）
        self.register_buffer('uvfaces', uvfaces)  # 面对应 UV 索引-每个三角面用哪几个 UV 顶点表示
        self.register_buffer('faces', faces)   # 面顶点索引-三角形面由哪些顶点组成（顶点索引）
        self.register_buffer('template_verts', verts)   # 模板顶点坐标-原始头模型的 3D 顶点坐标
        self.register_buffer('face_index', face_index)  # 采样点对应的面索引-从三角面上随机/均匀采样的点属于哪个面
        self.register_buffer('bary_coords', bary_coords)  # 采样点对应的 barycentric weights-采样点在三角形里的权重，用三角形的三个顶点坐标乘以这个权重就能得到点的真实位置
        self.register_buffer('uvcoords_sample', uvcoords_sample) # 采样点 UV 坐标-每个采样点在贴图上的 UV 坐标

        #----------------   sample points in template mesh  ----------------#
        verts_sampling = reweight_verts_by_barycoords(  # 5️⃣ 计算采样点实际3D坐标
            verts         = verts.unsqueeze(0),
            faces         = faces,
            face_index    = face_index,
            bary_coords   = bary_coords
        )
    
        self.register_buffer('verts_sampling', verts_sampling)  # 注册 verts_sampling buffer，用于初始化 Gaussian 点


        # #细分后
        # # verts = verts.cuda()
        # verts_upsample = self.flame.upsample_mesh(verts.cuda())
        # face_upsampled = self.flame.subdivider_list[-1]._subdivided_faces.cpu().numpy()
        # uvcoords_upsample, uvfaces_upsample = self.flame.subdivide_mesh_and_uv(uvcoords, uvfaces)

        # face_index_upsample, bary_coords_upsample = uniform_sampling_barycoords(   # 2️⃣ 在网格表面均匀采样 UV 坐标 - 使用 barycentric coordinates 对每个面进行均匀采样
        #     num_points    = self.uv_resolution * self.uv_resolution,  # 采样点数量
        #     tex_coord     = uvcoords_upsample,
        #     uv_faces      = uvfaces_upsample
        # )#到这一步，知道了采样点在哪个三角面片上，在三角面片的哪个位置

        # uvcoords_sample_upsample = reweight_uvcoords_by_barycoords( # 3️⃣ 根据 barycentric weights 重算 UV 坐标
        #     uvcoords    = uvcoords_upsample,
        #     uvfaces     = uvfaces_upsample,
        #     face_index  = face_index_upsample,
        #     bary_coords = bary_coords_upsample
        # )#上一步函数得到了三角面片和在三角面片的位置，现在要算出这个点的UV坐标
        
        # uvcoords_sample_upsample = uvcoords_sample_upsample[...,:2]  # 只保留 U、V 两个通道
        # # 4️⃣ 将模板信息注册为 buffer
        # self.register_buffer('uvcoords_upsample', uvcoords_upsample)  # 原始顶点 UV-每个顶点在贴图上的坐标（二维坐标 U,V）
        # self.register_buffer('uvfaces_upsample', uvfaces_upsample)  # 面对应 UV 索引-每个三角面用哪几个 UV 顶点表示
        # self.register_buffer('face_index_upsample', face_index_upsample)  # 采样点对应的面索引-从三角面上随机/均匀采样的点属于哪个面
        # self.register_buffer('bary_coords_upsample', bary_coords_upsample)  # 采样点对应的 barycentric weights-采样点在三角形里的权重，用三角形的三个顶点坐标乘以这个权重就能得到点的真实位置
        # self.register_buffer('uvcoords_sample_upsample', uvcoords_sample_upsample) # 采样点 UV 坐标-每个采样点在贴图上的 UV 坐标

        # #----------------   sample points in template mesh  ----------------#
        # verts_sampling_upsample = reweight_verts_by_barycoords(  # 5️⃣ 计算采样点实际3D坐标
        #     verts         = verts_upsample.unsqueeze(0).to(verts.device),
        #     faces         = torch.as_tensor(face_upsampled, device=verts.device),
        #     face_index    = face_index_upsample,
        #     bary_coords   = bary_coords_upsample
        # )
    
        # self.register_buffer('verts_sampling_upsample', verts_sampling_upsample)  # 注册 verts_sampling buffer，用于初始化 Gaussian 点


    
    # def _register_init_gaussian(self): #初始化 Gaussian 点的属性，用于 FateAvatar 的头部表示。-Gaussian 点直接绑定到 verts_sampling（顶点采样点）上。
    #     # 1️⃣ 点数量
    #     self.num_points = self.verts_sampling.shape[1]  # verts_sampling: [1, N, 3]
    #     # 2️⃣ 初始化 Gaussian 属性
    #     #--------- Gaussian attribute initialization ---------#
    #     init_rgb = inverse_sigmoid(torch.Tensor([0.5, 0.5, 0.5]))[None, ...].float()
    #     init_rgb = init_rgb.repeat_interleave(self.num_points, dim=0).to(self.device)
    #     features = torch.zeros((init_rgb.shape[0], 3, (self.max_sh_degree + 1) ** 2)).float().to(self.device)
    #     features[:, :3, 0 ] = init_rgb
    #     features[:, 3:, 1:] = 0.0
    #     scales      = self.scale_init[...,None].repeat(self.num_points, 3).to(self.device) # 尺度（scale）初始化，每个点用 scale_init
    #     rots        = torch.zeros((self.num_points, 4), device=self.device) # 旋转初始化: 单位四元数 [1,0,0,0] 表示无旋转
    #     rots[:, 0]  = 1
    #     # opacities = inverse_sigmoid(0.1 * torch.ones((self.num_points, 1), dtype=torch.float, device=self.device))  # 透明度初始化：小值 0.1（先 inverse sigmoid）
    #     opacities = torch.ones((self.num_points,1)).float().cuda() 
    #     offset = torch.zeros((self.num_points, 1), device=self.device) # 点偏移初始化为 0
    #     # 3️⃣ 注册为可训练参数
    #     self._offset        = nn.Parameter(offset.requires_grad_(True))
    #     # self._offset        = offset
    #     self._features_dc   = nn.Parameter(features[:,:,0:1].transpose(1, 2).contiguous().requires_grad_(True))
    #     self._features_rest = nn.Parameter(features[:,:,1:].transpose(1, 2).contiguous().requires_grad_(True))
    #     self._scaling       = nn.Parameter(scales.requires_grad_(True))
    #     # self._rotation      = nn.Parameter(rots.requires_grad_(True))
    #     # self._opacity       = nn.Parameter(opacities.requires_grad_(True))
    #     self._rotation      = rots
    #     self._opacity       = opacities

    #     # 4️⃣ 辅助张量
    #     self.max_radii2D        = torch.zeros((self.num_points), device=self.device)
    #     self.xyz_gradient_accum = torch.zeros((self.num_points, 1), device=self.device)
    #     self.denom              = torch.zeros((self.num_points, 1), device=self.device)
    #     # 5️⃣ 可视化 densification 的标志
    #     # to visualize densification points
    #     self.sample_flag        = torch.zeros((self.num_points), device=self.device)
    def _register_init_gaussian(self): #geo阶段init

        self.num_points_mesh = self.flame.vertex_num_upsampled  # verts_sampling: [1, N, 3]
        # 2️⃣ 初始化 Gaussian 属性
        #--------- Gaussian attribute initialization ---------#
        init_rgb = inverse_sigmoid(torch.Tensor([0.5, 0.5, 0.5]))[None, ...].float()
        init_rgb = init_rgb.repeat_interleave(self.num_points_mesh, dim=0).to(self.device)
        features_mesh = torch.zeros((init_rgb.shape[0], 3, (self.max_sh_degree + 1) ** 2)).float().to(self.device)
        features_mesh[:, :3, 0 ] = init_rgb
        features_mesh[:, 3:, 1:] = 0.0
        # scales      = self.scale_init[...,None].repeat(self.num_points, 3).to(self.device) # 尺度（scale）初始化，每个点用 scale_init
        scales_mesh      = self.scale_init[...,None].repeat(self.num_points_mesh, 1).to(self.device) # 尺度（scale）初始化，每个点用 scale_init
        # rots        = torch.zeros((self.num_points, 4), device=self.device) # 旋转初始化: 单位四元数 [1,0,0,0] 表示无旋转
        # rots[:, 0]  = 1
        # opacities = inverse_sigmoid(0.1 * torch.ones((self.num_points, 1), dtype=torch.float, device=self.device))  # 透明度初始化：小值 0.1（先 inverse sigmoid）
        # opacities = torch.ones((self.num_points,1)).float().cuda() 

        self._features_dc_mesh   = nn.Parameter(features_mesh[:,:,0:1].transpose(1, 2).contiguous().requires_grad_(True))
        self._features_rest_mesh = nn.Parameter(features_mesh[:,:,1:].transpose(1, 2).contiguous().requires_grad_(True))
        self._scaling_mesh       = nn.Parameter(scales_mesh.requires_grad_(True))

        
        self.num_points = self.verts_sampling.shape[1]  # verts_sampling: [1, N, 3]
        # 2️⃣ 初始化 Gaussian 属性
        #--------- Gaussian attribute initialization ---------#
        init_rgb = inverse_sigmoid(torch.Tensor([0.5, 0.5, 0.5]))[None, ...].float()
        init_rgb = init_rgb.repeat_interleave(self.num_points, dim=0).to(self.device)
        features = torch.zeros((init_rgb.shape[0], 3, (self.max_sh_degree + 1) ** 2)).float().to(self.device)
        features[:, :3, 0 ] = init_rgb
        features[:, 3:, 1:] = 0.0
        scales      = self.scale_init[...,None].repeat(self.num_points, 3).to(self.device) # 尺度（scale）初始化，每个点用 scale_init
        rots        = torch.zeros((self.num_points, 4), device=self.device) # 旋转初始化: 单位四元数 [1,0,0,0] 表示无旋转
        rots[:, 0]  = 1
        opacities = inverse_sigmoid(0.1 * torch.ones((self.num_points, 1), dtype=torch.float, device=self.device))  # 透明度初始化：小值 0.1（先 inverse sigmoid）
        offset = torch.zeros((self.num_points, 1), device=self.device) # 点偏移初始化为 0
        # 3️⃣ 注册为可训练参数
        # 先创建 Parameter（默认 requires_grad=True）
        self._offset = nn.Parameter(offset)
        self._features_dc = nn.Parameter(features[:,:,0:1].transpose(1, 2).contiguous())
        self._features_rest = nn.Parameter(features[:,:,1:].transpose(1, 2).contiguous())
        self._scaling = nn.Parameter(scales)
        self._rotation = nn.Parameter(rots)
        self._opacity = nn.Parameter(opacities)

        # 再统一设置 requires_grad=False
        self._offset.requires_grad_(False)
        self._features_dc.requires_grad_(False)
        self._features_rest.requires_grad_(False)
        self._scaling.requires_grad_(False)
        self._rotation.requires_grad_(False)
        self._opacity.requires_grad_(False)

    
    def training_setup_stage_app(self):
        template = self.xyz_cano  #template应该是[N,3]
        tri_feat = self.extract_tri_feature(self.xyz_cano) 
        geo_feat = self.geo_net(tri_feat)  # 几何特征
        mean_offset = self.mean_offset_net(geo_feat)  # 高斯均值偏移（相对于中性网格）# mean offset of Gaussians
        mean_3d = template + mean_offset 
        with torch.no_grad():
            self.flame.v_template.copy_(mean_3d[:self.flame.vertex_num, :])

        # 添加 辅助张量
        self.max_radii2D        = torch.zeros((self.num_points), device=self.device)
        self.xyz_gradient_accum = torch.zeros((self.num_points, 1), device=self.device)
        self.denom              = torch.zeros((self.num_points, 1), device=self.device)
        # 可视化 densification 的标志
        # to visualize densification points
        self.sample_flag        = torch.zeros((self.num_points), device=self.device)    

        # ===== 1. 冻结 Stage1 网络 =====
        geo_modules = [
            self.triplane_head,
            self.geo_net,
            self.mean_offset_net,
            # self.geo_offset_net,
            # self.mean_offset_offset_net,
            self._features_dc_mesh,
            self._features_rest_mesh,
            self._scaling_mesh,
            # self.delta_shapedirs,
            # self.delta_posedirs
        ]

        for p in geo_modules:
            if isinstance(p, torch.nn.Parameter):
                p.requires_grad_(False)
            elif isinstance(p, torch.nn.Module):
                for param in p.parameters():
                    param.requires_grad_(False)

        # ===== 1. 开启 Stage2 参数 =====
        app_modules = [
            self._offset,
            self._features_dc,
            self._features_rest,
            self._scaling,
            self._rotation,
            self._opacity,
            self.delta_shapedirs,
            self.delta_posedirs
        ]

        for p in app_modules:
            if isinstance(p, torch.nn.Parameter):
                p.requires_grad_(True)
            elif isinstance(p, torch.nn.Module):
                for param in p.parameters():
                    param.requires_grad_(True)



    def forward_geo(self, input):
        # 1️⃣ 提取相机信息
        cam_pose = input["cam_pose"].clone() # [B, 4, 4] 相机世界矩阵
        fovx = input["fovx"][0]  # x 方向 FOV
        fovy = input["fovy"][0]  # y 方向 FOV
        R = cam_pose[:, :3, :3]  # 相机旋转矩阵
        T = cam_pose[:, :3, 3]   # 相机平移向量

        camera = Camera(R=R, T=T, FoVx=fovx, FoVy=fovy, img_res=self.img_res)  # 构建 Camera 对象
        # 2️⃣ 提取 FLAME 参数
        flame_pose = input["flame_pose"]  # [B, num_joints*3] axis-angle
        expression = input["expression"]  # 表情参数
        bs = flame_pose.shape[0]    # 1, essentially   # batch size，通常为 1

        mean_3d, mean_offset, _, _ = self.forward_blendshape( # 3️⃣ 计算 FLAME 顶点位置（带 delta 修正）
            expression_params   = expression,
            full_pose           = flame_pose,
            delta_shapedirs     = self.delta_shapedirs if self.cfg_model.delta_blendshape_shape_geo else None,
            delta_posedirs      = self.delta_posedirs if self.cfg_model.delta_blendshape_pose_geo else None,
            # delta_vertex        = self.delta_vertex if self.cfg_model.delta_vertex else None
        )
     

        verts_orig, _, _ = self.flame.forward( # 原始 FLAME 顶点（未加 delta）
            expression_params   = expression,
            full_pose           = flame_pose
        )
        verts_orig = self.flame.upsample_mesh(verts_orig.squeeze(0).cuda())


        # 5️⃣ 渲染 Gaussian
        #-------------------------------    render gaussian     -------------------------------#

        gaussian = GaussianModel(sh_degree = 0) # 初始化 Gaussian 模型

        render_image = []
        viewspace_points = []
        visibility_filter = []
        radii = []

        # dummy loop # 遍历 batch（通常只有 1 个）
        for bs_ in range(bs):  # 更新 Gaussian 属性
            gaussian._features_dc   = self._features_dc_mesh
            gaussian._features_rest = self._features_rest_mesh
            gaussian._opacity       = torch.ones((self.num_points_mesh,1)).float().cuda()
            # gaussian._scaling       = (self._scaling + torch.log(flame_scaling_ratio[bs_])) if self.cfg_model.resize_scale else self._scaling
            # gaussian._rotation      = quaternion_multiply(flame_orien_quat[bs_], self._rotation)
            # gaussian._xyz           = pos_val[bs_] + flame_normals[bs_] * self.shell_len * torch.tanh(self._offset) #表面采样点位置 + 面法线方向*0.05*可学习偏移
            gaussian._scaling       = self._scaling_mesh.repeat(1,3)
            gaussian._rotation      = torch.tensor([1., 0., 0., 0.], device=self.device).repeat(self.num_points_mesh, 1)
            gaussian._xyz           = mean_3d.squeeze(0) #表面采样点位置 + 面法线方向*0.05*可学习偏移
            # 调用渲染函数
            render_out = render(
                camera,
                gaussian,
                self.bg_color.to(self.device),
                device=self.device,
                override_color=None
            )
            # 收集渲染输出
            render_image_       = render_out['render']
            viewspace_points_   = render_out['viewspace_points']
            visibility_filter_  = render_out['visibility_filter']
            radii_              = render_out['radii']

            render_image.append(render_image_)
            viewspace_points.append(viewspace_points_)
            visibility_filter.append(visibility_filter_)
            radii.append(radii_)
        # 将 list -> tensor
        render_image = torch.stack(render_image)

        # 6️⃣ 构建输出字典
        output = {
            'rgb_image': render_image,
            # 'scale': torch.exp(self._scaling),
            'scale': torch.exp(self._scaling_mesh.repeat(1,3)),
            # 'raw_rot': quaternion_to_axis_angle(self._rotation),
            # ----- gaussian maintainer ----- #
            'viewspace_points': viewspace_points,   # List
            'visibility_filter': visibility_filter, # List
            'radii': radii, # List
            'bs': bs,
            # ----- mesh loss ----- #
            'mean_3d': mean_3d,
            # 'mean_3d_refined': mean_3d_refined,
            'verts_orig': verts_orig,
            # 'faces': self.faces,
            'faces': torch.as_tensor(self.flame.face_upsampled, device=mean_3d.device),
            'neighbor_idxs': self.neighbor_idxs,
            'neighbor_weights': self.neighbor_weights,
            'mean_offset':  mean_offset,
            # 'mean_offset_offset':  mean_offset_offset,
            'verts_cano': self.xyz_cano,
            'is_face_expr': self.is_face_expr
        }

        return output
    
    def forward_blendshape(
            self,
            expression_params:  torch.Tensor,
            full_pose:          torch.Tensor,
            delta_shapedirs:    nn.Parameter = None,
            delta_posedirs:     nn.Parameter = None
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
        template = self.xyz_cano  #template应该是[N,3]
        tri_feat = self.extract_tri_feature(self.xyz_cano) 
        geo_feat = self.geo_net(tri_feat)  # 几何特征
        mean_offset = self.mean_offset_net(geo_feat)  # 高斯均值偏移（相对于中性网格）# mean offset of Gaussians
        mean_3d = template + mean_offset 

        batch_size = expression_params.shape[0]
        betas = torch.cat([torch.zeros(batch_size, self.flame.n_shape).to(expression_params.device), expression_params[:, :self.flame.n_exp]], dim=1)

        if delta_shapedirs is None:
            shapedirs = self.shape_dirs
        else:
            shapedirs = self.shape_dirs + delta_shapedirs

        if delta_posedirs is None:
            posedirs = self.pose_dirs
        else:
            posedirs = self.pose_dirs + delta_posedirs


        mean_3d, pose_feature, transformations = lbs(
            betas, full_pose, mean_3d.unsqueeze(0),
            shapedirs, posedirs,
            self.J_regressor, self.flame.parents,
            self.skinning_weight, dtype=self.flame.dtype
        )

        return mean_3d, mean_offset, pose_feature, transformations
    
    def forward_blendshape_app(
            self,
            expression_params:  torch.Tensor,
            full_pose:          torch.Tensor,
            delta_shapedirs:    nn.Parameter = None,
            delta_posedirs:     nn.Parameter = None
        ):

        batch_size = expression_params.shape[0]
        betas = torch.cat([torch.zeros(batch_size, self.flame.n_shape).to(expression_params.device), expression_params[:, :self.flame.n_exp]], dim=1)
        
        verts = self.flame.v_template.unsqueeze(0).expand(batch_size, -1, -1)
        
        if delta_shapedirs is None:
            shapedirs = self.flame.shapedirs
        else:
            shapedirs = self.flame.shapedirs + delta_shapedirs
            
            # #expr相关
            # shapedirs = self.flame.shapedirs.clone()
            # shapedirs[self.is_face_expr_pre, :, self.flame.n_shape:self.flame.n_shape+self.flame.n_exp] += delta_shapedirs

        if delta_posedirs is None:
            posedirs = self.flame.posedirs
        else:
            posedirs = self.flame.posedirs + delta_posedirs

        vertices, pose_feature, transformations = lbs(
            betas, full_pose, verts,
            shapedirs, posedirs,
            self.flame.J_regressor, self.flame.parents,
            self.flame.lbs_weights, dtype=self.flame.dtype
        )


        return vertices, pose_feature, transformations
    
    
    def extract_tri_feature(self, point):
    # def extract_tri_feature(self, point, is_face):
        ## 1. triplane features of all vertices
        # normalize coordinates to [-1,1]
        xyz = point
        xyz = xyz - torch.mean(xyz,0)[None,:]
        x = xyz[:,0] / 0.25
        y = xyz[:,1] / 0.25
        z = xyz[:,2] / 0.25
        
        # extract features from the triplane
        xy, xz, yz = torch.stack((x,y),1), torch.stack((x,z),1), torch.stack((y,z),1)
        feat_xy = F.grid_sample(self.triplane_head[0,None,:,:,:], xy[None,:,None,:],align_corners=False)[0,:,:,0] # cfg.triplane_shape[0], smpl_x.vertex_num_upsampled
        feat_xz = F.grid_sample(self.triplane_head[1,None,:,:,:], xz[None,:,None,:],align_corners=False)[0,:,:,0] # cfg.triplane_shape[0], smpl_x.vertex_num_upsampled
        feat_yz = F.grid_sample(self.triplane_head[2,None,:,:,:], yz[None,:,None,:],align_corners=False)[0,:,:,0] # cfg.triplane_shape[0], smpl_x.vertex_num_upsampled
        tri_feat = torch.cat((feat_xy, feat_xz, feat_yz)).permute(1,0) # smpl_x.vertex_num_upsampled, cfg.triplane_shape[0]*3

        return tri_feat
    
    # def forward_geo_network(self, tri_feat, full_pose):
    #     """
    #     FLAME 版 forward_geo_network，用于人头重建

    #     Args:
    #         tri_feat: triplane 特征，形状 [vertex_num, tri_feat_dim]
    #         flame_param: FLAME 参数字典，包括
    #             'shape', 'expr', 'rotation', 'neck_pose', 'jaw_pose', 'eyes_pose', 'translation'
    #         flame_vertex_num: 顶点数量
    #     Returns:
    #         mean_offset_offset: 高斯的姿态相关平均偏移
    #         scale_offset: 高斯的姿态相关尺度偏移
    #     """
    #     neck_pose = full_pose[:, 3:6]
    #     jaw_pose  = full_pose[:, 6:9]
    #     l_eye_pose = full_pose[:, 9:12]
    #     r_eye_pose = full_pose[:, 12:15]

    #     # 拼接 pose
    #     pose = torch.cat([neck_pose, jaw_pose, l_eye_pose, r_eye_pose], dim=0)

    #     # 转为旋转矩阵再转 6D 表示
    #     pose = matrix_to_rotation_6d(axis_angle_to_matrix(pose)).view(1,self.flame.joint_num-1,6).repeat(self.flame.vertex_num_upsampled,1,1) 
    #     pose = pose.view(self.flame.vertex_num_upsampled, (self.flame.joint_num-1)*6)
    #     feat = torch.cat((tri_feat, pose.detach()),1)

    #     # 前向网络
    #     geo_offset_feat = self.geo_offset_net(feat)
    #     mean_offset_offset = self.mean_offset_offset_net(geo_offset_feat)
     
    #     return mean_offset_offset
    
    # def get_mean_offset_offset(self, mean_offset_offset): #非脸区域的offset保留，表情的就不保留了，不属于额
    #     # for face , use flame offset
    #     mask = ((self.is_face_expr) > 0)[:,None].float()
    #     mean_offset_offset = mean_offset_offset * (1 - mask)
    #     return mean_offset_offset  

    

    def forward_app(self, input):
        # 1️⃣ 提取相机信息
        cam_pose = input["cam_pose"].clone() # [B, 4, 4] 相机世界矩阵
        fovx = input["fovx"][0]  # x 方向 FOV
        fovy = input["fovy"][0]  # y 方向 FOV
        R = cam_pose[:, :3, :3]  # 相机旋转矩阵
        T = cam_pose[:, :3, 3]   # 相机平移向量

        camera = Camera(R=R, T=T, FoVx=fovx, FoVy=fovy, img_res=self.img_res)  # 构建 Camera 对象
        # 2️⃣ 提取 FLAME 参数
        flame_pose = input["flame_pose"]  # [B, num_joints*3] axis-angle
        expression = input["expression"]  # 表情参数
        bs = flame_pose.shape[0]    # 1, essentially   # batch size，通常为 1

        #-------------------------------    prepare splats position     -------------------------------#

        verts, _, _ = self.forward_blendshape_app( # 3️⃣ 计算 FLAME 顶点位置（带 delta 修正）
            expression_params   = expression,
            full_pose           = flame_pose,
            delta_shapedirs     = self.delta_shapedirs if self.cfg_model.delta_blendshape_shape else None,
            delta_posedirs      = self.delta_posedirs if self.cfg_model.delta_blendshape_pose else None,
            # delta_vertex        = self.delta_vertex if self.cfg_model.delta_vertex else None
        )
        # self.flame.v_template.copy_(mean_3d[:self.flame.vertex_num, :])

        verts_orig, _, _ = self.flame.forward( # 原始 FLAME 顶点（未加 delta）
            expression_params   = expression,
            full_pose           = flame_pose
        )

        displacement_map = self.get_vertex_displace_map(verts_orig.detach().clone())
        offset = self.dual_branch_net(input, displacement_map)


        # 4️⃣ 计算面方向和法线
        face_orien_mat, face_scaling    = compute_face_orientation(verts, self.faces, return_scale=True)
        face_normals                    = compute_face_normals(verts, self.faces)
        # 根据 canonical 面尺度计算缩放比例
        scaling_ratio       = face_scaling / self.face_scaling_canonical
        flame_scaling_ratio = scaling_ratio[:, self.face_index] # 每个采样点对应面尺度比例

        flame_orien_mat     = face_orien_mat[:, self.face_index] # 采样点对应的面方向矩阵
        flame_orien_quat    = matrix_to_quaternion(flame_orien_mat) # 转四元数
        flame_normals       = face_normals[:, self.face_index]   # 采样点对应面法线

        pos_val = reweight_verts_by_barycoords( # 根据重心坐标计算采样点位置 3D空间的位置
            verts         = verts,
            faces         = self.faces,
            face_index    = self.face_index,
            bary_coords   = self.bary_coords
        )
        # 5️⃣ 渲染 Gaussian
        #-------------------------------    render gaussian     -------------------------------#

        gaussian = GaussianModel(sh_degree = 0) # 初始化 Gaussian 模型

        render_image = []
        viewspace_points = []
        visibility_filter = []
        radii = []

        # dummy loop # 遍历 batch（通常只有 1 个）
        for bs_ in range(bs):  # 更新 Gaussian 属性
            gaussian._features_dc   = self._features_dc
            gaussian._features_rest = self._features_rest
            gaussian._opacity       = self._opacity
            gaussian._scaling       = (self._scaling + torch.log(flame_scaling_ratio[bs_])) if self.cfg_model.resize_scale else self._scaling
            gaussian._rotation      = quaternion_multiply(flame_orien_quat[bs_], self._rotation)
            gaussian._xyz           = pos_val[bs_] + flame_normals[bs_] * self.shell_len * torch.tanh(self._offset) #表面采样点位置 + 面法线方向*0.05*可学习偏移
            # 调用渲染函数
            render_out = render(
                camera,
                gaussian,
                self.bg_color.to(self.device),
                offset=offset,
                device=self.device,
                override_color=None
            )
            # 收集渲染输出
            render_image_       = render_out['render']
            viewspace_points_   = render_out['viewspace_points']
            visibility_filter_  = render_out['visibility_filter']
            radii_              = render_out['radii']

            render_image.append(render_image_)
            viewspace_points.append(viewspace_points_)
            visibility_filter.append(visibility_filter_)
            radii.append(radii_)
        # 将 list -> tensor
        render_image = torch.stack(render_image)
        # 6️⃣ 构建输出字典
        output = {
            'rgb_image': render_image,
            'scale': torch.exp(self._scaling),
            'raw_rot': quaternion_to_axis_angle(self._rotation),
            # ----- gaussian maintainer ----- #
            'viewspace_points': viewspace_points,   # List
            'visibility_filter': visibility_filter, # List
            'radii': radii, # List
            'bs': bs,
            # ----- mesh loss ----- #
            'verts': verts,
            'verts_orig': verts_orig,
            'faces': self.faces,
            'offset': offset,
            'camera': camera
        }

        return output
    
    def inference(self, expression, flame_pose, camera):

        bs = flame_pose.shape[0]    # 1, essentially

        #-------------------------------    prepare splats position     -------------------------------#

        verts, _, _ = self.flame.forward_with_delta_blendshape(
            expression_params   = expression,
            full_pose           = flame_pose,
            delta_shapedirs     = self.delta_shapedirs if self.cfg_model.delta_blendshape_shape else None,
            delta_posedirs      = self.delta_posedirs if self.cfg_model.delta_blendshape_pose else None,
            delta_vertex        = self.delta_vertex if self.cfg_model.delta_vertex else None
        )

        face_orien_mat, face_scaling    = compute_face_orientation(verts, self.faces, return_scale=True)
        face_normals                    = compute_face_normals(verts, self.faces)

        scaling_ratio       = face_scaling / self.face_scaling_canonical
        flame_scaling_ratio = scaling_ratio[:, self.face_index]

        flame_orien_mat     = face_orien_mat[:, self.face_index]
        flame_orien_quat    = matrix_to_quaternion(flame_orien_mat)
        flame_normals       = face_normals[:, self.face_index]

        pos_val = reweight_verts_by_barycoords(
            verts         = verts,
            faces         = self.faces,
            face_index    = self.face_index,
            bary_coords   = self.bary_coords
        )

        #-------------------------------    render gaussian     -------------------------------#

        gaussian = GaussianModel(sh_degree = 0)

        render_image = []
        viewspace_points = []
        visibility_filter = []
        radii = []

        # dummy loop
        for bs_ in range(bs):
            gaussian._features_dc   = self._features_dc
            gaussian._features_rest = self._features_rest
            gaussian._opacity       = self._opacity
            gaussian._scaling       = (self._scaling + torch.log(flame_scaling_ratio[bs_])) if self.cfg_model.resize_scale else self._scaling
            gaussian._rotation      = quaternion_multiply(flame_orien_quat[bs_], self._rotation)
            gaussian._xyz           = pos_val[bs_] + flame_normals[bs_] * self.shell_len * torch.tanh(self._offset) #pos_val[bs_]:顶点位置

            render_out = render(
                camera,
                gaussian,
                self.bg_color.to(self.device),
                device=self.device,
                override_color=None
            )
            
            render_image_       = render_out['render']
            viewspace_points_   = render_out['viewspace_points']
            visibility_filter_  = render_out['visibility_filter']
            radii_              = render_out['radii']

            render_image.append(render_image_)
            viewspace_points.append(viewspace_points_)
            visibility_filter.append(visibility_filter_)
            radii.append(radii_)
        
        render_image = torch.stack(render_image)

        return render_image[0]
    
    @torch.no_grad()
    def visualization_geo(self, input):

        cam_pose = input["cam_pose"].clone()
        fovx = input["fovx"][0]
        fovy = input["fovy"][0]
        R = cam_pose[:, :3, :3]
        T = cam_pose[:, :3, 3]

        R_I = torch.tensor(
            [[[ 1.0,  0.0,  0.0],
            [ 0.0, -1.0,  0.0],
            [ 0.0,  0.0, -1.0]]]
        )

        R_cano = R_I.to(self.device)
        T_cano = copy.deepcopy(T);  T_cano[:, 0] = 0; T_cano[:, 1] = 0

        camera      = Camera(R=R, T=T, FoVx=fovx, FoVy=fovy, img_res=self.img_res)
        camera_cano = Camera(R=R_cano, T=T_cano, FoVx=fovx, FoVy=fovy, img_res=self.img_res)

        flame_pose = input["flame_pose"]
        expression = input["expression"]
        bs = flame_pose.shape[0]    # 1, essentially

        verts, mean_offset, _, _ = self.forward_blendshape( 
            expression_params   = expression,
            full_pose           = flame_pose,
            delta_shapedirs     = self.delta_shapedirs if self.cfg_model.delta_blendshape_shape_geo else None,
            delta_posedirs      = self.delta_posedirs if self.cfg_model.delta_blendshape_pose_geo else None,
            # delta_vertex        = self.delta_vertex if self.cfg_model.delta_vertex else None
        )

        verts_cano, _, _, _ = self.forward_blendshape( # 3️⃣ 计算 FLAME 顶点位置（带 delta 修正）
            expression_params   = self.flame.canonical_exp,
            full_pose           = self.flame.canonical_pose,
            delta_shapedirs     = self.delta_shapedirs if self.cfg_model.delta_blendshape_shape_geo else None,
            delta_posedirs      = self.delta_posedirs if self.cfg_model.delta_blendshape_pose_geo else None,
        )
        
        #-------------------------------    render gaussian     -------------------------------#

        gaussian        = GaussianModel(sh_degree = 0)
        cano_gaussian   = GaussianModel(sh_degree = 0)


        render_image = []
        render_image_cano = []


        # dummy loop
        for bs_ in range(bs):
            gaussian._features_dc   = self._features_dc_mesh
            gaussian._features_rest = self._features_rest_mesh
            gaussian._opacity      = torch.ones((self.num_points_mesh,1)).float().cuda()
            gaussian._scaling       = self._scaling_mesh.repeat(1,3)
            gaussian._rotation      = torch.tensor([1., 0., 0., 0.], device=self.device).repeat(self.num_points_mesh, 1)
            gaussian._xyz           = verts.squeeze(0) #表面采样点位置 + 面法线方向*0.05*可学习偏移


            render_out = render(
                camera,
                gaussian,
                self.bg_color.to(self.device),
                device=self.device,
                override_color=None
            )
            
            # render avatar in canoical space
            cano_gaussian._features_dc      = self._features_dc_mesh
            cano_gaussian._features_rest    = self._features_rest_mesh
            cano_gaussian._opacity          = torch.ones((self.num_points_mesh,1)).float().cuda()
            cano_gaussian._scaling       = self._scaling_mesh.repeat(1,3)
            cano_gaussian._rotation      = torch.tensor([1., 0., 0., 0.], device=self.device).repeat(self.num_points_mesh, 1)
            cano_gaussian._xyz           = verts_cano.squeeze(0) #表面采样点位置 + 面法线方向*0.05*可学习偏移

            render_out_cano = render(
                camera_cano,
                cano_gaussian,
                self.bg_color.to(self.device),
                device=self.device,
                override_color=None
            )
            

            render_image_       = render_out['render']
            render_image_cano_  = render_out_cano['render']
       

            render_image.append(render_image_)
            render_image_cano.append(render_image_cano_)


        
        render_image        = torch.stack(render_image)
        render_image_cano   = torch.stack(render_image_cano)


        output = {
            'rgb_image': render_image,
            'cano_image': render_image_cano,
            'scale': torch.exp(self._scaling_mesh),
            'raw_rot': quaternion_to_axis_angle(torch.tensor([1., 0., 0., 0.], device=self.device).repeat(self.num_points_mesh, 1)),
            # ----- nvidiffrast ----- #
            'verts': verts,
            # 'faces': self.faces,
            'faces': torch.as_tensor(self.flame.face_upsampled, device=verts.device),
            'camera': camera,
            # 'mean_offset':mean_offset,
            'cano': self.xyz_cano + mean_offset
        }

        return output

    @torch.no_grad()
    def visualization_app(self, input):

        cam_pose = input["cam_pose"].clone()
        fovx = input["fovx"][0]
        fovy = input["fovy"][0]
        R = cam_pose[:, :3, :3]
        T = cam_pose[:, :3, 3]

        R_I = torch.tensor(
            [[[ 1.0,  0.0,  0.0],
            [ 0.0, -1.0,  0.0],
            [ 0.0,  0.0, -1.0]]]
        )

        R_cano = R_I.to(self.device)
        T_cano = copy.deepcopy(T);  T_cano[:, 0] = 0; T_cano[:, 1] = 0

        camera      = Camera(R=R, T=T, FoVx=fovx, FoVy=fovy, img_res=self.img_res)
        camera_cano = Camera(R=R_cano, T=T_cano, FoVx=fovx, FoVy=fovy, img_res=self.img_res)

        flame_pose = input["flame_pose"]
        expression = input["expression"]
        bs = flame_pose.shape[0]    # 1, essentially

        #-------------------------------    prepare splats position     -------------------------------#

        # verts, _, _ = self.flame.forward_with_delta_blendshape(
        #     expression_params   = expression,
        #     full_pose           = flame_pose,
        #     delta_shapedirs     = self.delta_shapedirs if self.cfg_model.delta_blendshape_shape else None,
        #     delta_posedirs      = self.delta_posedirs if self.cfg_model.delta_blendshape_pose else None,
        #     delta_vertex        = self.delta_vertex if self.cfg_model.delta_vertex else None
        # )
        verts, _, _ = self.forward_blendshape_app( # 3️⃣ 计算 FLAME 顶点位置（带 delta 修正）
            expression_params   = expression,
            full_pose           = flame_pose,
            delta_shapedirs     = self.delta_shapedirs if self.cfg_model.delta_blendshape_shape else None,
            delta_posedirs      = self.delta_posedirs if self.cfg_model.delta_blendshape_pose else None,
            # delta_vertex        = self.delta_vertex if self.cfg_model.delta_vertex else None
        )

        verts_orig, _, _ = self.flame.forward(
            expression_params   = expression,
            full_pose           = flame_pose
        )
        displacement_map = self.get_vertex_displace_map(verts_orig.detach().clone())
        offset = self.dual_branch_net(input, displacement_map)
        
        face_orien_mat, _               = compute_face_orientation(verts, self.faces, return_scale=False)
        face_normals                    = compute_face_normals(verts, self.faces)

        _, face_scaling                 = compute_face_orientation(verts_orig, self.faces, return_scale=True)
        scaling_ratio       = face_scaling / self.face_scaling_canonical
        flame_scaling_ratio = scaling_ratio[:, self.face_index]

        flame_orien_mat     = face_orien_mat[:, self.face_index]
        flame_orien_quat    = matrix_to_quaternion(flame_orien_mat)
        flame_normals       = face_normals[:, self.face_index]

        pos_val = reweight_verts_by_barycoords(
                                            verts         = verts,
                                            faces         = self.faces,
                                            face_index    = self.face_index,
                                            bary_coords   = self.bary_coords
                                        )
        
        #-----------------------------------------------------#
        
        # verts_cano, _, _ = self.flame.forward_with_delta_blendshape(
        #     expression_params   = self.flame.canonical_exp,
        #     full_pose           = self.flame.canonical_pose,
        #     delta_shapedirs     = self.delta_shapedirs if self.cfg_model.delta_blendshape_shape else None,
        #     delta_posedirs      = self.delta_posedirs if self.cfg_model.delta_blendshape_pose else None,
        #     delta_vertex        = self.delta_vertex if self.cfg_model.delta_vertex else None
        # )
        verts_cano, _, _ = self.forward_blendshape_app( # 3️⃣ 计算 FLAME 顶点位置（带 delta 修正）
            expression_params   = self.flame.canonical_exp,
            full_pose           = self.flame.canonical_pose,
            delta_shapedirs     = self.delta_shapedirs if self.cfg_model.delta_blendshape_shape else None,
            delta_posedirs      = self.delta_posedirs if self.cfg_model.delta_blendshape_pose else None,
            # delta_vertex        = self.delta_vertex if self.cfg_model.delta_vertex else None
        )
        
        verts_cano_orig, _, _ = self.flame.forward(
            expression_params   = expression,
            full_pose           = flame_pose
        )
        displacement_map = self.get_vertex_displace_map(verts_cano_orig.detach().clone())
        offset_cano = self.dual_branch_net(input, displacement_map)


        face_orien_mat_cano, face_scaling_cano    = compute_face_orientation(verts_cano, self.faces, return_scale=True)
        face_normals_cano                         = compute_face_normals(verts_cano, self.faces)

        _, face_scaling_cano                    = compute_face_orientation(verts_cano_orig, self.faces, return_scale=True)
        scaling_ratio_cano                      = face_scaling_cano / self.face_scaling_canonical
        flame_scaling_ratio_cano                = scaling_ratio_cano[:, self.face_index]

        flame_orien_mat_cano        = face_orien_mat_cano[:, self.face_index]
        flame_orien_quat_cano       = matrix_to_quaternion(flame_orien_mat_cano)
        flame_normals_cano          = face_normals_cano[:, self.face_index]

        pos_val_cano = reweight_verts_by_barycoords(
            verts         = verts_cano,
            faces         = self.faces,
            face_index    = self.face_index,
            bary_coords   = self.bary_coords
        )
        
        #-------------------------------    render gaussian     -------------------------------#

        gaussian        = GaussianModel(sh_degree = 0)
        cano_gaussian   = GaussianModel(sh_degree = 0)
        point_gaussian  = GaussianModel(sh_degree = 0)
        grad_gaussian   = GaussianModel(sh_degree = 0)

        render_image = []
        render_image_point = []
        render_image_cano = []
        render_image_grad = []

        # dummy loop
        for bs_ in range(bs):
            gaussian._features_dc   = self._features_dc
            gaussian._features_rest = self._features_rest
            gaussian._opacity      = self._opacity
            gaussian._scaling      = (self._scaling + torch.log(flame_scaling_ratio[bs_])) if self.cfg_model.resize_scale else self._scaling
            gaussian._rotation     = quaternion_multiply(flame_orien_quat[bs_], self._rotation)
            gaussian._xyz          = pos_val[bs_] + flame_normals[bs_] * self.shell_len * torch.tanh(self._offset)

            render_out = render(
                camera,
                gaussian,
                self.bg_color.to(self.device),
                offset=offset,
                device=self.device,
                override_color=None
            )
            
            # render avatar in canoical space
            cano_gaussian._features_dc      = self._features_dc
            cano_gaussian._features_rest    = self._features_rest
            cano_gaussian._opacity          = self._opacity
            cano_gaussian._scaling          = (self._scaling + torch.log(flame_scaling_ratio_cano[bs_])) if self.cfg_model.resize_scale else self._scaling
            cano_gaussian._rotation         = quaternion_multiply(flame_orien_quat[bs_], self._rotation)
            cano_gaussian._xyz              = pos_val_cano[bs_] + flame_normals_cano[bs_] * self.shell_len * torch.tanh(self._offset)


            render_out_cano = render(
                camera_cano,
                cano_gaussian,
                self.bg_color.to(self.device),
                offset=offset_cano,
                device=self.device,
                override_color=None
            )
            
            # render grad
            gray_value   = torch.tensor([0.99, 0, 0], dtype=torch.float32).to(self.device)

            grad_accum = self.xyz_gradient_accum / self.denom
            grad_accum[grad_accum.isnan()] = 0.0

            threshold = torch.quantile(grad_accum, 0.95)

            # print(threshold)

            normalized_grad = torch.zeros_like(self.xyz_gradient_accum)

            mask = grad_accum <= threshold
            normalized_grad[mask] = grad_accum[mask] / torch.max(grad_accum[mask])

            normalized_grad[~mask] = 1.0

            grad_vis = normalized_grad * gray_value
            grad_sh  = RGB2SH(grad_vis).unsqueeze(1)

            grad_gaussian._features_dc      = grad_sh
            grad_gaussian._features_rest    = self._features_rest
            grad_gaussian._opacity          = self._opacity + 5
            grad_gaussian._scaling          = (self._scaling + torch.log(flame_scaling_ratio_cano[bs_])) if self.cfg_model.resize_scale else self._scaling
            grad_gaussian._rotation         = quaternion_multiply(flame_orien_quat[bs_], self._rotation)
            grad_gaussian._xyz              = pos_val_cano[bs_] + flame_normals_cano[bs_] * self.shell_len * torch.tanh(self._offset)

            render_out_grad = render(
                camera_cano,
                grad_gaussian,
                torch.tensor([0, 0, 0], dtype=torch.float32).to(self.device),
                device=self.device,
                override_color=None
            )
            
            # render sampled splat position
            point_gaussian._features_dc             = torch.zeros_like(gaussian._features_dc.data); point_gaussian._features_dc[:, 0, 2]    = (180 / 255 - 0.5) / 0.282    # C0 = 0.28209479177387814
            point_gaussian._features_rest           = self._features_rest
            point_gaussian._opacity                 = torch.ones_like(self._opacity.data) + 5
            point_gaussian._scaling                 = - torch.ones_like(self._scaling.data) * 8
            point_gaussian._rotation                = quaternion_multiply(flame_orien_quat[bs_], self._rotation)
            point_gaussian._xyz                     = pos_val_cano[bs_] + flame_normals_cano[bs_] * self.shell_len * torch.tanh(self._offset)

            sampled_mask    = torch.where(self.sample_flag == 1)

            point_gaussian._features_dc             = point_gaussian._features_dc[sampled_mask]
            # point_gaussian._features_rest           = point_gaussian._features_rest[sampled_mask]
            point_gaussian._opacity                 = point_gaussian._opacity[sampled_mask]
            point_gaussian._scaling                 = point_gaussian._scaling[sampled_mask]
            point_gaussian._rotation                = point_gaussian._rotation[sampled_mask]
            point_gaussian._xyz                     = point_gaussian._xyz[sampled_mask]

            render_out_point = render(
                camera_cano,
                point_gaussian,
                self.bg_color.to(self.device),
                device=self.device,
                override_color=None
            )

            render_image_       = render_out['render']
            render_image_cano_  = render_out_cano['render']
            render_image_point_ = render_out_point['render']
            render_image_grad_  = render_out_grad['render']

            render_image.append(render_image_)
            render_image_cano.append(render_image_cano_)
            render_image_point.append(render_image_point_)
            render_image_grad.append(render_image_grad_)

        
        render_image        = torch.stack(render_image)
        render_image_cano   = torch.stack(render_image_cano)
        render_image_point  = torch.stack(render_image_point)
        render_image_grad   = torch.stack(render_image_grad)

        output = {
            'rgb_image': render_image,
            'cano_image': render_image_cano,
            'point_image': render_image_point,
            'grad_image': render_image_grad,
            'scale': torch.exp(self._scaling),
            'raw_rot': quaternion_to_axis_angle(self._rotation),
            # ----- nvidiffrast ----- #
            'verts': verts,
            'verts_orig': verts_orig,
            'faces': self.faces,
            'camera': camera,
            'cano': self.flame.v_template
        }

        return output

    @staticmethod
    def get_init_scale_by_knn(points:torch.Tensor):
        """KNN in PyTorch3D"""
        knn_points_     = points.float().cuda()
        knn             = knn_points(knn_points_, knn_points_, K=6)
        dists           = torch.sqrt(knn.dists[..., 1])
        mean_scaling    = dists.mean()
        max_scaling     = 10 * mean_scaling
        scale_init      = torch.log(mean_scaling).cpu()

        del knn_points_

        return mean_scaling, max_scaling, scale_init
    
    def _uv_densify(
            self,
            gs_optimizer: torch.optim.Adam,
            increase_num = 1000
        ):
        # ======================== 1. 选择要“复制”的点 ======================== #
        xyz_gradient_accum = self.xyz_gradient_accum.squeeze(1) # xyz_gradient_accum：每个 Gaussian 的重要性（通常来自梯度/可见性累计）
        sampled_indices = xyz_gradient_accum.multinomial(increase_num, replacement=True)  # multinomial按权重随机采样（重要点更容易被选中） replacement=True → 可以重复采样（类似 clone 而不是 split）
        # ======================== 2. 确定新点的位置 ======================== #
        new_face_index  = self.face_index[sampled_indices] # 继承原点所在的 triangle
        uvw = torch.rand((new_face_index.shape[0], 3), device=self.device) # 在 triangle 内随机采样 barycentric 坐标
        new_bary_coords = uvw / uvw.sum(dim=-1, keepdim=True) # 归一化 → 保证在三角形内部
        # ======================== 3. 复制属性 ======================== #
        new_opacity     = self._opacity[sampled_indices] # 直接从原点复制（clone）
        new_offset      = self._offset[sampled_indices]
        new_features_dc = self._features_dc[sampled_indices]
        new_rotation    = self._rotation[sampled_indices]
        new_scaling     = torch.log(torch.exp(self._scaling[sampled_indices]) * 0.75) # ⚠️ scale 做缩小（关键！） 等价于：scale_new = scale_old * 0.75

        new_attribute = { # 整理所有属性
            "opacity": new_opacity,
            "offset": new_offset,
            "color": new_features_dc,
            "rotation": new_rotation,
            "scaling": new_scaling
        }
        # ======================== 4. 扩展 optimizer（和 add_default_points 一样） ======================== #
        optimizable_tensors = {}
        for group in gs_optimizer.param_groups:
            assert len(group["params"]) == 1
            extension_tensor = new_attribute[group["name"]]
            stored_state = gs_optimizer.state.get(group['params'][0], None)
            if stored_state is not None:

                stored_state["exp_avg"] = torch.cat((stored_state["exp_avg"], torch.zeros_like(extension_tensor)), dim=0)
                stored_state["exp_avg_sq"] = torch.cat((stored_state["exp_avg_sq"], torch.zeros_like(extension_tensor)), dim=0)

                del gs_optimizer.state[group['params'][0]]
                group["params"][0] = nn.Parameter(torch.cat((group["params"][0], extension_tensor), dim=0).requires_grad_(True))
                gs_optimizer.state[group['params'][0]] = stored_state

                optimizable_tensors[group["name"]] = group["params"][0]
            else:
                group["params"][0] = nn.Parameter(torch.cat((group["params"][0], extension_tensor), dim=0).requires_grad_(True))
                optimizable_tensors[group["name"]] = group["params"][0]
        # ======================== 5. 更新模型参数引用 ======================== #
        self._opacity       = optimizable_tensors["opacity"]
        self._offset        = optimizable_tensors["offset"]
        self._features_dc   = optimizable_tensors["color"]
        self._rotation      = optimizable_tensors["rotation"]
        self._scaling       = optimizable_tensors["scaling"]
        # ======================== 6. 更新拓扑绑定 ======================== #
        self.face_index     = torch.cat([self.face_index, new_face_index], dim=0)
        self.bary_coords    = torch.cat([self.bary_coords, new_bary_coords], dim=0)

        new_sample_flag     = torch.ones((increase_num), device=self.device) # 标记新点
        self.sample_flag    = torch.cat([self.sample_flag, new_sample_flag], dim=0)

        self.num_points     = self.bary_coords.shape[0]  # 更新点数
        # ======================== 7. 重置 densify 统计 ======================== #
        self.xyz_gradient_accum = torch.zeros((self.num_points, 1), device=self.device)
        self.denom = torch.zeros((self.num_points, 1), device=self.device)
        self.max_radii2D = torch.zeros((self.num_points), device=self.device)

    def _prune_low_opacity_points(
            self,
            gs_optimizer: torch.optim.Adam,
            min_opacity=0.05
        ):
        # 1️⃣ 找出需要删除的点
        prune_mask = (torch.sigmoid(self._opacity) < min_opacity).squeeze()
        valid_points_mask = ~prune_mask
        # 2️⃣ 更新 optimizer（非常关键）
        optimizable_tensors = {}
        for group in gs_optimizer.param_groups:
            stored_state = gs_optimizer.state.get(group['params'][0], None)
            if stored_state is not None: # 2.1 裁剪 Adam 的动量状态
                stored_state["exp_avg"] = stored_state["exp_avg"][valid_points_mask]
                stored_state["exp_avg_sq"] = stored_state["exp_avg_sq"][valid_points_mask]

                del gs_optimizer.state[group['params'][0]] # ⚠️ 删除旧 key（因为 tensor 变了）
                group["params"][0] = nn.Parameter((group["params"][0][valid_points_mask].requires_grad_(True))) # 2.2 裁剪参数本身
                gs_optimizer.state[group['params'][0]] = stored_state

                optimizable_tensors[group["name"]] = group["params"][0]
            else:
                group["params"][0] = nn.Parameter(group["params"][0][valid_points_mask].requires_grad_(True))
                optimizable_tensors[group["name"]] = group["params"][0]
        # 3️⃣ 更新模型内部参数引用
        self._opacity       = optimizable_tensors["opacity"]
        self._offset        = optimizable_tensors["offset"]
        self._features_dc   = optimizable_tensors["color"]
        self._rotation      = optimizable_tensors["rotation"]
        self._scaling       = optimizable_tensors["scaling"]

        self.xyz_gradient_accum = self.xyz_gradient_accum[valid_points_mask]
        self.denom              = self.denom[valid_points_mask]
        self.max_radii2D        = self.max_radii2D[valid_points_mask]
        self.sample_flag        = self.sample_flag[valid_points_mask]

        self.face_index     = self.face_index[valid_points_mask]
        self.bary_coords    = self.bary_coords[valid_points_mask]

        self.num_points         = self.bary_coords.shape[0]

    def _reset_opacity(self, gs_optimizer: torch.optim.Adam):
        cur_opacity = torch.sigmoid(self._opacity)
        opacities_new = inverse_sigmoid(torch.min(cur_opacity, torch.ones_like(cur_opacity)*0.01))

        optimizable_tensors = {}
        for group in gs_optimizer.param_groups:
            if group["name"] == "opacity":
                stored_state = gs_optimizer.state.get(group['params'][0], None)
                stored_state["exp_avg"] = torch.zeros_like(opacities_new)
                stored_state["exp_avg_sq"] = torch.zeros_like(opacities_new)

                del gs_optimizer.state[group['params'][0]]
                group["params"][0] = nn.Parameter(opacities_new.requires_grad_(True))
                gs_optimizer.state[group['params'][0]] = stored_state

                optimizable_tensors[group["name"]] = group["params"][0]

        self._opacity = optimizable_tensors["opacity"]

    def _add_densification_stats(self, viewspace_point_tensor, update_filter):

        self.xyz_gradient_accum[update_filter] += torch.norm(viewspace_point_tensor.grad[update_filter,:2], dim=-1, keepdim=True)
        self.denom[update_filter] += 1

    def add_default_points(self, gs_optimizer: torch.optim.Adam):
        """
        Add a set of default Gaussians, as points on the back of the head are pruned during monocular training.
        """
        # 添加一批默认Gaussian点。单目训练时头部背面几乎不可见 会被prune掉 需要补点
        default_number = self.verts_sampling.shape[1] # 默认要添加的点数量（通常是预定义的采样点数量） 这里等于65536

        init_rgb = inverse_sigmoid(torch.Tensor([0.5, 0.5, 0.5]))[None, ...].float() #初始化颜色 灰色
        init_rgb = init_rgb.repeat_interleave(default_number, dim=0).to(self.device) # 复制到每个新点
        features = torch.zeros((init_rgb.shape[0], 3, (self.max_sh_degree + 1) ** 2)).float().to(self.device)   # 构造 SH 特征（球谐）
        features[:, :3, 0 ] = init_rgb # DC 分量（第0阶）设为颜色
        features[:, 3:, 1:] = 0.0 # 高阶 SH 初始化为 0
        scales      = self.scale_init[...,None].repeat(default_number, 3).to(self.device) # 初始化尺度
        rots        = torch.zeros((default_number, 4), device=self.device) # rotation（四元数），初始化为单位旋转
        rots[:, 0]  = 1  # (1,0,0,0)
        opacities = inverse_sigmoid(0.1 * torch.ones((default_number, 1), dtype=torch.float, device=self.device)) # opacity 初始化为 0.1
        offset = torch.zeros((default_number, 1), device=self.device)  # offset（沿法线偏移）
        # ======================== 转为可训练参数 ======================== #
        new_offset        = nn.Parameter(offset.requires_grad_(True))
        new_features_dc   = nn.Parameter(features[:,:,0:1].transpose(1, 2).contiguous().requires_grad_(True))
        new_scaling       = nn.Parameter(scales.requires_grad_(True))
        new_rotation      = nn.Parameter(rots.requires_grad_(True))
        new_opacity       = nn.Parameter(opacities.requires_grad_(True))
        # ======================== 在 UV 上采样位置 ======================== #
        new_face_index, new_bary_coords = uniform_sampling_barycoords( # 在 mesh 的 UV 空间均匀采样点（关键！）
            num_points    = self.uv_resolution * self.uv_resolution,
            tex_coord     = self.uvcoords,
            uv_faces      = self.uvfaces
        )

        new_attribute = {  # 每种属性对应一个 tensor（方便后面拼接）
            "opacity": new_opacity,
            "offset": new_offset,
            "color": new_features_dc,
            "rotation": new_rotation,
            "scaling": new_scaling
        }
        # ======================== 扩展 optimizer（核心难点！） ======================== #
        optimizable_tensors = {}
        for group in gs_optimizer.param_groups:
            assert len(group["params"]) == 1 # 每个 group 只维护一个 tensor（比如所有 opacity）
            extension_tensor = new_attribute[group["name"]]  # 新增参数
            stored_state = gs_optimizer.state.get(group['params'][0], None) # 取 optimizer 的动量状态（Adam）
            if stored_state is not None:

                stored_state["exp_avg"] = torch.cat((stored_state["exp_avg"], torch.zeros_like(extension_tensor)), dim=0) # 扩展一阶动量
                stored_state["exp_avg_sq"] = torch.cat((stored_state["exp_avg_sq"], torch.zeros_like(extension_tensor)), dim=0) # 扩展二阶动量

                del gs_optimizer.state[group['params'][0]] # 删除旧参数
                group["params"][0] = nn.Parameter(torch.cat((group["params"][0], extension_tensor), dim=0).requires_grad_(True)) # 拼接新参数
                gs_optimizer.state[group['params'][0]] = stored_state  # 重新绑定 state

                optimizable_tensors[group["name"]] = group["params"][0]
            else: # 如果没有 state（比如第一次）
                group["params"][0] = nn.Parameter(torch.cat((group["params"][0], extension_tensor), dim=0).requires_grad_(True))
                optimizable_tensors[group["name"]] = group["params"][0]
        # ======================== 更新模型参数引用 ======================== #
        self._opacity       = optimizable_tensors["opacity"]
        self._offset        = optimizable_tensors["offset"]
        self._features_dc   = optimizable_tensors["color"]
        self._rotation      = optimizable_tensors["rotation"]
        self._scaling       = optimizable_tensors["scaling"]
        # ======================== 更新拓扑绑定 ======================== #
        self.face_index     = torch.cat([self.face_index, new_face_index], dim=0) # 每个 Gaussian 绑定到一个 triangle + barycentric
        self.bary_coords    = torch.cat([self.bary_coords, new_bary_coords], dim=0)

        new_sample_flag     = torch.ones((default_number), device=self.device)  # 标记这些是“新采样点”
        self.sample_flag    = torch.cat([self.sample_flag, new_sample_flag], dim=0)

        self.num_points     = self.bary_coords.shape[0] # 更新点数
        # ======================== densify统计缓存（重置） ======================== #
        self.xyz_gradient_accum = torch.zeros((self.num_points, 1), device=self.device)
        self.denom = torch.zeros((self.num_points, 1), device=self.device)
        self.max_radii2D = torch.zeros((self.num_points), device=self.device)


    def get_position_map(self, verts):
        self.map_generator = PositionMapGenerator( # 创建 PositionMapGenerator 对象，用于生成 UV 空间下的位置图（Position Map）
            verts = verts,  # 输入当前 mesh 的顶点坐标
            faces=self.faces.unsqueeze(0),   # mesh 三角面索引
            uvfaces=self.uvfaces.unsqueeze(0),  # UV 三角面索引
            uv_coords=self.uvcoords.unsqueeze(0),   # UV 顶点坐标
            image_size=256,   # 渲染时使用的图像分辨率
            uv_size=256,  # 输出 UV position map 的分辨率
            device="cuda",   # 指定所有计算在 GPU 上运行
        )
        return self.map_generator.generate_position_map()
    
    def get_uv_mask(self):
        self.uv_mask = load_uv_region_masks("weights/uv_region_masks.pkl")
        return self.uv_mask
    
    def get_uvcoords_sample(self):  # 在 UV 空间中进行采样 为每个绑定点（binding）找到对应的 UV 坐标
        # face_index, bary_coords = hybrid_sampling_by_binding(
        #     binding=self.binding,
        #     tex_coord=self.flame_model.verts_uvs.to("cuda"),
        #     uv_faces=self.flame_model.textures_idx.to("cuda"),
        #     uv_size=256,
        # )
        prior_uvcoords_sample = reweight_uvcoords_by_barycoords(
            uvcoords=self.uvcoords.to("cuda"),
            uvfaces=self.uvfaces.to("cuda"),
            face_index=self.face_index,
            bary_coords=self.bary_coords,
        )
        prior_uvcoords_sample = prior_uvcoords_sample[..., :2]
        # self.uvcoords_sample = prior_uvcoords_sample

        return prior_uvcoords_sample

    def get_vertex_displace_map(self, verts):
        return self.map_generator.displacement_map(verts)

import numpy as np        
def build_laplacian_neighbors(vertex_num, face, neighbor_max_num=10):
    adj = {i: set() for i in range(vertex_num)}
    for i in range(len(face)):
        for idx in face[i]:
            adj[idx] |= set(face[i]) - set([idx])

    neighbor_idxs = np.tile(np.arange(vertex_num)[:,None], (1, neighbor_max_num))
    neighbor_weights = np.zeros((vertex_num, neighbor_max_num), dtype=np.float32)
    for idx in range(vertex_num):
        neighbor_num = min(len(adj[idx]), neighbor_max_num)
        neighbor_idxs[idx,:neighbor_num] = np.array(list(adj[idx]))[:neighbor_num]
        neighbor_weights[idx,:neighbor_num] = -1.0 / neighbor_num
        
    neighbor_idxs, neighbor_weights = torch.from_numpy(neighbor_idxs).cuda(), torch.from_numpy(neighbor_weights).cuda()
    return neighbor_idxs, neighbor_weights




def shorten_flame_lower_neck(
        v_template,
        neck_height_ratio=0.18,
        height_scale=0.65,
        bottom_scale=0.65):

    """
    Only modify the lower neck region of FLAME head mesh.

    Args:
        v_template:
            [N,3] FLAME vertices

        neck_height_ratio:
            percentage of lowest vertices treated as neck.
            0.18 means bottom 18%.

        height_scale:
            vertical compression factor.
            0.65 -> shorten neck by 35%.

        bottom_scale:
            shrink factor of neck bottom radius.
            0.65 -> reduce bottom width by 35%.

    """

    v_new = v_template.clone()

    # -----------------------------------------
    # 1. find lower neck vertices
    # -----------------------------------------

    y = v_template[:,1]

    y_min = y.min()
    y_max = y.max()

    # neck starts from lower part only
    neck_start = y_min + (
        y_max - y_min
    ) * neck_height_ratio

    neck_mask = y < neck_start

    print(
        "neck vertices:",
        neck_mask.sum().item()
    )
    print(
        "neck y range:",
        y_min.item(),
        neck_start.item()
    )

    # -----------------------------------------
    # 2. shorten neck vertically
    # -----------------------------------------

    ids = torch.where(neck_mask)[0]

    for idx in ids:

        # move bottom vertices upward
        y_old = v_template[idx,1]

        v_new[idx,1] = (
            neck_start
            +
            (y_old-neck_start)
            *
            height_scale
        )

    # -----------------------------------------
    # 3. shrink bottom trumpet shape
    # -----------------------------------------

    center_x = v_template[:,0].mean()
    center_z = v_template[:,2].mean()


    for idx in ids:

        y_old = v_template[idx,1]

        # bottom = 1
        # top = 0
        t = (
            neck_start-y_old
        ) / (
            neck_start-y_min+1e-8
        )
        t = torch.clamp(t,0,1)

        # gradual shrink
        scale = (
            1 -
            (1-bottom_scale)*t
        )

        v_new[idx,0] = (
            center_x +
            (v_template[idx,0]-center_x)
            *
            scale
        )

        v_new[idx,2] = (
            center_z +
            (v_template[idx,2]-center_z)
            *
            scale
        )
    return v_new
