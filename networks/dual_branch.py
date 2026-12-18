import torch
import torch.nn as nn
import torch.nn.init as init
import torch.nn.functional as F
import torchvision.transforms as T
from pytorch3d.transforms import axis_angle_to_quaternion
from networks.modules import (
    DoubleConv,
    Down,
    Up,
    FourierEncoding3D
)



from torchvision.ops import deform_conv2d 
import math
import torch
import torch.nn as nn
import torchvision.models as models
import torchvision.transforms as T


class DetailBlock(nn.Module):
    def __init__(self, in_ch, expr_dim, hidden_ch=64, out_ch=128): 
        super().__init__()
        self.conv_in = nn.Conv2d(in_ch * 2, hidden_ch, kernel_size=3, padding=1)
        self.norm = nn.InstanceNorm2d(hidden_ch, affine=False)
        self.style_proj = nn.Linear(expr_dim, hidden_ch * 2)
        self.offset_mask_conv = nn.Conv2d(hidden_ch, 3 * 3 * 3, kernel_size=3, padding=1)
        self.deform_weight = nn.Parameter(torch.empty(hidden_ch, hidden_ch, 3, 3))
        self.deform_bias = nn.Parameter(torch.empty(hidden_ch))
        self.conv_out = nn.Sequential(
            nn.Conv2d(hidden_ch, hidden_ch, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden_ch, out_ch, kernel_size=1)
        )
        nn.init.kaiming_uniform_(self.deform_weight, a=math.sqrt(5))
        nn.init.zeros_(self.deform_bias)

    def forward(self, global_feat, disp_map, expr, mask=None):
        B, C, H, W = global_feat.shape
        x = torch.cat([global_feat, disp_map], dim=1)
        x = self.conv_in(x)
        style = self.style_proj(expr) 
        gamma, beta = style.chunk(2, dim=1)
        gamma = gamma.unsqueeze(-1).unsqueeze(-1) 
        beta = beta.unsqueeze(-1).unsqueeze(-1)   
        x = self.norm(x)
        x = x * (1.0 + gamma) + beta 
        out_offset_mask = self.offset_mask_conv(x)
        offset = out_offset_mask[:, :18, :, :]
        modulator = torch.sigmoid(out_offset_mask[:, 18:, :, :])
        x = deform_conv2d(x, offset=offset, weight=self.deform_weight, bias=self.deform_bias, padding=(1, 1), mask=modulator)
        return self.conv_out(x)


class DualBranchUNet(nn.Module): 
    def __init__(
        self,
        device,                 # 运行设备（cuda 或 cpu）
        uv_sample_coords,       # UV采样坐标
        uv_mask,                # 不同区域的UV mask
        reference_image=None,   # 参考图像
        position_map=None,      # 位置图
        condition_dim=118,      # 条件输入维度
        bilinear=True,          # 是否使用双线性插值
    ):
        super().__init__()  
        self.device = device   
        self.eye_mask = uv_mask["eye_region"]  
        self.nose_mask = uv_mask["nose"]  
        self.lips_mask = uv_mask["lips"]   
        self.forehead_mask = uv_mask["forehead"]  

        self.transform = T.Compose([T.Resize((256, 256), antialias=True), T.ToTensor()])   
        self.resize = T.Resize((256, 256), antialias=True)   

        # =========== 使用原生 VGG19 提取极致纹理 ===========
        # 提取 VGG19 的特征层，只取前 9 层 (即到 relu2_2 结束)
        # 这一层的输出通道数为 128，极其完美地保留了高频边缘和皮肤纹理
        vgg19 = models.vgg19(pretrained=True).features
        self.img_backbone = vgg19[:9] 
        
        # 将骨干网络彻底冻结，绝不参与梯度更新，节省显存
        for param in self.img_backbone.parameters():
            param.requires_grad = False
        self.img_backbone.eval()
        
        # # relu2_2 输出是 128 通道，用 1x1 卷积平滑对齐到原设计的 64 通道
        self.feat_align = nn.Conv2d(128, 64, kernel_size=1)
        with torch.no_grad():
            self.feat_align.weight.zero_()
            for i in range(64):
                # 将第 i 和第 i+64 个通道进行等权平均
                self.feat_align.weight[i, i, 0, 0] = 0.5
                self.feat_align.weight[i, i + 64, 0, 0] = 0.5
            self.feat_align.bias.zero_()

        for param in self.feat_align.parameters():
            param.requires_grad = False

        self.register_buffer("cached_d3", torch.zeros(1, 64, 256, 256))

        # 标准的 ImageNet 归一化参数，能让预训练的 VGG19 发挥最大实力
        self.normalize = T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])

        if reference_image is not None:  
            self.register_buffer("reference_image", self.transform(reference_image).unsqueeze(0).detach().to(device))  
            self.set_reference_image(reference_image)
        else:
            self.register_buffer("reference_image", torch.empty(1, 3, 256, 256)) 

        if position_map is not None:  
            self.register_buffer("position_map", position_map.detach().float().to(device))   
        else:
            self.register_buffer("position_map", torch.empty(1, 3, 256, 256)) 

        self.uv_sample_coords = uv_sample_coords.detach().float().to(device)  
        self.condition_dim = condition_dim  
        self.bilinear = bilinear   

        # =========== Process different features ===========
        self.fourier = FourierEncoding3D(num_bands=6, max_freq=10.0) # 假设外部定义
        self.uv_conv = nn.Sequential(nn.Conv2d(3 + 6 * 6, 64, kernel_size=3, padding=1), nn.ReLU(inplace=True))   
        self.disp_conv = nn.Sequential(nn.Conv2d(3 + 6 * 6, 64, kernel_size=3, padding=1), nn.ReLU(inplace=True))   
        self.expr_embed = nn.Sequential(nn.Linear(100, 96), nn.ReLU(inplace=True))   # insta
        # self.expr_embed = nn.Sequential(nn.Linear(50, 96), nn.ReLU(inplace=True))  #imavatar
        self.pose_embed = nn.Sequential(nn.Linear(15, 32), nn.ReLU(inplace=True)) 

        # =========== Global Decoder ============
        self.global_decoder = nn.Sequential(
            nn.Conv2d(256, 256, kernel_size=3, padding=1),  
            nn.ReLU(inplace=True),  
            nn.Conv2d(256, 128, kernel_size=3, padding=1), # 输出 128
            nn.ReLU(inplace=True),  
        )

        # =========== Local Decoder ============
        self.local_decoder = DetailBlock(in_ch=64, expr_dim=100, hidden_ch=64, out_ch=128) # insta
        # self.local_decoder = DetailBlock(in_ch=64, expr_dim=50, hidden_ch=64, out_ch=128) #imavatar

        # =========== Spatial Cross-Attention 融合层 ===========
        self.spatial_attention = nn.Sequential(
            nn.Conv2d(128 + 128, 64, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 1, kernel_size=1),
            nn.Sigmoid()
        )
        
        self.final_fuse = nn.Sequential(
            nn.Conv2d(128, 64, kernel_size=3, padding=1),  
            nn.ReLU(inplace=True),   
            nn.Conv2d(64, 13, kernel_size=1),    
        )

        self._initialize_weights() 

    # ================== 核心防坑：覆盖 train 方法，强制锁死 VGG 的 Dropout 等状态 ==================
    def train(self, mode=True):
        super().train(mode)
        if hasattr(self, 'img_backbone') and self.img_backbone is not None:
            self.img_backbone.eval()
            
    def set_reference_image(self, reference_image):
        self.img_backbone = self.img_backbone.to(self.device)
        self.feat_align = self.feat_align.to(self.device)
        
        self.img_backbone.eval() 
        with torch.no_grad():
            if not isinstance(reference_image, torch.Tensor):
                img_tensor = self.transform(reference_image).unsqueeze(0).to(self.device)
            else:
                img_tensor = reference_image.to(self.device)
                if img_tensor.dim() == 3:
                    img_tensor = img_tensor.unsqueeze(0)
                if img_tensor.shape[-2:] != (256, 256):
                    img_tensor = self.resize(img_tensor)

            # 关键修正：加入 VGG 所需的 ImageNet 标准归一化，能大幅提升特征提取的精确度
            img_tensor_norm = self.normalize(img_tensor)
            
            # 提取 VGG relu2_2 的高频特征
            feat = self.img_backbone(img_tensor_norm) 
            
            # 双线性插值缩放到 256x256 分辨率并对齐到 64 通道
            feat_resized = torch.nn.functional.interpolate(feat, size=(256, 256), mode='bilinear', align_corners=False)
            cached_d3 = self.feat_align(feat_resized)
            self.register_buffer("cached_d3", cached_d3)

    def forward(self, input, displacement_map):
        B = displacement_map.shape[0]
        expr = input["expression"]
        pose = input["flame_pose"]
            
        d3 = self.cached_d3.expand(B, -1, -1, -1)

        # ========== Global Decoder ==========
        pos_fourier = self.fourier(self.position_map.float())   
        uv_feat = self.uv_conv(pos_fourier)   
        expr_emb = self.expr_embed(expr)  
        expr_feat = (expr_emb.unsqueeze(-1).unsqueeze(-1).expand(-1, -1, d3.size(2), d3.size(3)))  
        pose_emb = self.pose_embed(pose)    
        pose_feat = (pose_emb.unsqueeze(-1).unsqueeze(-1).expand(-1, -1, d3.size(2), d3.size(3)))   

        global_feat = torch.cat([d3, uv_feat, expr_feat, pose_feat], dim=1) 
        offset_global = self.global_decoder(global_feat) 

        # ========== Local Decoder ==========
        disp_f = self.fourier(displacement_map.float())   
        disp = self.disp_conv(disp_f)   

        local_feat_adaptive = self.local_decoder(d3, disp, expr, self.eye_mask) 

        # ========= 智能像素级融合 (Spatial Gating) =========
        concat_feat = torch.concat([offset_global, local_feat_adaptive], dim=1) 
        alpha_mask = self.spatial_attention(concat_feat) 
        
        fused_feat = alpha_mask * local_feat_adaptive + (1.0 - alpha_mask) * offset_global

        offset_out = self.final_fuse(fused_feat)   
        
        # 调用原来的后处理接口 
        offset_final = self._offset_attr_process(offset_out, self.uv_sample_coords)    

        return offset_final

    def forward_once(self):
        # for testing, only calculate d3 once
        x1 = self.inc(self.reference_image)
        x2 = self.down1(x1)
        x3 = self.down2(x2)
        x4 = self.down3(x3)
        d1 = self.up1(x4, x3)
        d2 = self.up2(d1, x2)
        self.d3 = self.up3(d2, x1)
        pos_fourier = self.fourier(self.position_map.float())
        self.uv_feat = self.uv_conv(pos_fourier)


    def _decode(self, flame_param, timestep, displacement_map):
        expr = flame_param["expr"][timestep].unsqueeze(0)  # 1*100
        neck_pose = flame_param["neck_pose"][timestep].unsqueeze(0)  # 1*3
        jaw_pose = flame_param["jaw_pose"][timestep].unsqueeze(0)  # 1*3
        eyes_pose = flame_param["eyes_pose"][timestep].unsqueeze(0)  # 1*6
        rotation = flame_param["rotation"][timestep].unsqueeze(0)  # 1*3
        pose = torch.cat((neck_pose, jaw_pose, eyes_pose, rotation), dim=1)
        translation = flame_param["translation"][timestep].unsqueeze(0)  # 1*3

        #========= Global Decoder ===========
        H, W = self.d3.shape[2], self.d3.shape[3]
        pos_fourier = self.fourier(self.position_map.float())
        uv_feat = self.uv_conv(pos_fourier)
        expr_emb = self.expr_embed(expr)
        expr_feat = (
            expr_emb.unsqueeze(-1).unsqueeze(-1).expand(-1, -1, H, W)
        )
        pose_emb = self.pose_embed(pose)
        pose_feat = (
            pose_emb.unsqueeze(-1).unsqueeze(-1).expand(-1, -1, H, W)
        )
        trans_emb = self.tran_embed(translation)
        trans_feat = (
            trans_emb.unsqueeze(-1).unsqueeze(-1).expand(-1, -1, H, W)
        )
        global_feat = torch.cat([self.d3, uv_feat, expr_feat, pose_feat, trans_feat], dim=1)
        offset_global = self.global_decoder(global_feat)

        #========= Local Decoder ==========
        disp_f = self.fourier(displacement_map.float())
        disp = self.disp_conv(disp_f)

        local_eye = self.local_decoder(self.d3, disp, expr, self.eye_mask)
        local_nose = self.local_decoder(self.d3, disp, expr, self.nose_mask)
        local_lips = self.local_decoder(self.d3, disp, expr, self.lips_mask)
        local_forehead = self.local_decoder(self.d3, disp, expr, self.forehead_mask)

        #========= Fuse Layer ==========
        unified_feat = torch.concat(
            [offset_global, local_eye, local_nose, local_lips, local_forehead], dim=1
        )
        offset_out = self.final_fuse(unified_feat)
        offset_final = self._offset_attr_process(offset_out, self.uv_sample_coords)

        return offset_final

    def _initialize_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                init.normal_(m.weight, mean=0.0, std=0.01)
                if m.bias is not None:
                    init.constant_(m.bias, 0)
            elif isinstance(m, nn.Conv2d):
                init.normal_(m.weight, mean=0.0, std=0.01)
                if m.bias is not None:
                    init.constant_(m.bias, 0)

    def update_uv_coords(self, uv_sample_coords):
        self.uv_sample_coords = uv_sample_coords.detach().float().to(self.device)

    def _offset_attr_process(self, offset_map, uv_coords):
        """
        Args:
            offset_map: [B, 13, 512, 512]
            uv_coords:  [B, N, 2]
        Returns:
            offset:     [B, N, 13]
        """
        # sample per-point offset from the map
        offset = self._uv_look_up(texture=offset_map, uv_coords=uv_coords)

        # apply activations to individual channels
        return torch.cat(
            [
                self._offset_position_activation(offset[:, :, 0:3]),
                self._offset_scaling_activation(offset[:, :, 3:6]),
                self._rotation_activation(offset[:, :, 6:9]),  # (B, N, 4)
                self._offset_color_activation(offset[:, :, 9:12]),
                self._offset_opacity_activation(offset[:, :, 12:13]),
            ],
            dim=-1,
        )

    @staticmethod
    def _offset_position_activation(input):
        """
        Force the NN output serves as position to be between [-0.1, 0.1]
        """
        return torch.tanh(input) * 0.1

    @staticmethod
    def _offset_color_activation(input):
        """
        Force the NN output serves as color to be between [-0.7, 0.7].
        """
        return torch.tanh(input) * 0.7

    @staticmethod
    def _offset_scaling_activation(input):
        """
        Force the NN output serves as scaling within proper range [0, +inf].
        """
        return torch.exp(input)

    @staticmethod
    def _offset_opacity_activation(input):
        """
        Force the NN output serves as scaling within proper range [-0.5, 0.5].
        """
        return torch.tanh(input) * 0.5

    def _rotation_activation(self, input: torch.Tensor) -> torch.Tensor:
        """
        Convert NN output to quaternion rotation [r, x, y, z] with proper normalization.
        Supports only [B, N, 3]input.

        Args:
            input: Tensor of shape [B, N, 3] — axis-angle representation.
        Returns:
            Tensor of shape [B, N, 4] — quaternion in [r, x, y, z] format.
        """
        input = torch.tanh(input) * (torch.pi)  # scale to [-π, π]
        quat = axis_angle_to_quaternion(input)  # [B, N, 4] wxyz

        return quat.contiguous()

    
    def _uv_look_up(
        self, texture: torch.Tensor, uv_coords: torch.Tensor
    ) -> torch.Tensor:
        """Use sampling to get gs value
        Args:
            texture:    [B, C, H, W] texture color
            uv_coords:  [B, N, 2] texture uv
        Returns:
            values:     [B, N, C] texture sampling
        """
        # grid = uv_coords * 2.0 - 1.0  # [B, N, 2]
        uv_coords = uv_coords.clone()
        uv_coords[..., 1] = 1.0 - uv_coords[..., 1]   # ⭐关键修复
        grid = uv_coords * 2.0 - 1.0

        grid = grid.unsqueeze(2)  # [B, N, 1, 2]

        sampled = F.grid_sample(
            texture, grid, mode="bilinear", padding_mode="border", align_corners=True
        )

        sampled_value = sampled.squeeze(3).permute(0, 2, 1)  # [B, N, C]

        return sampled_value