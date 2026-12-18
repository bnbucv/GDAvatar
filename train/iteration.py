import torch

from tools.util import EasyDict

from model.fateavatar                   import FateAvatar
from model.baseline.flashavatar         import FlashAvatar
from model.baseline.gaussianavatars     import GaussianAvatars
from model.baseline.monogaussianavatar  import MonoGaussianAvatar
from model.baseline.splattingavatar     import SplattingAvatar

from train.loss                         import (
    FateAvatarLoss,
    FlashAvatarLoss,
    GaussianAvatarsLoss,
    MonoGaussianAvatarLoss,
    SplattingAvatarLoss
)

from networks.dual_branch import DualBranchUNet
from torchvision.transforms.functional import to_pil_image

#-------------------------------------------------------------------------------#

def iteration_step_fateavatar(input_data:       dict,
                              ground_truth:     dict,
                              model:            FateAvatar,
                              criterions:       FateAvatarLoss,
                              optimizers_group: dict,
                              cfg:              EasyDict,
                              global_step:      int,
                              cur_epoch:        int,
                              log = None,
                              **kwargs):
        
        if log is None:
            log = print  # 如果没有传入 log 函数，就用 print
        # ======================== 前向渲染 ======================== #
        # output_data  = model(input_data) # 输出
        
        if cur_epoch <= cfg.training.geo_adjust_epochs:
            if cur_epoch > 0.8 * cfg.training.geo_adjust_epochs:
                for param_group in optimizers_group['geo_mesh'].param_groups:
                    param_group['lr'] = cfg.training.mesh_lr / 10

            output_data  = model.forward_geo(input_data)
            render_image = output_data['rgb_image'] # 渲染图像（模型输出）
            gt_image     = ground_truth['rgb'] # GT 图像
            # ======================== 计算 loss ======================== #
            # loss_output = criterions(output_data, ground_truth)
            loss_output = criterions.accumulate_gradients_geo(output_data, ground_truth) 

            loss = loss_output['loss'] # 总 loss
            # ======================== 一些中间变量（关键！） ======================== #
            bs                  = output_data['bs'] # batch size
            viewspace_points    = output_data['viewspace_points'] # 投影到视空间的点（3D→2D）
            visibility_filter   = output_data['visibility_filter'] # 是否可见（被 rasterize 到）
            radii               = output_data['radii'] # 每个 Gaussian 的屏幕半径

            #------------------------ zero grad ------------------------#  # ======================== 梯度清零 ======================== #
            for name, optimizer in optimizers_group.items():
                if name.startswith("geo"):
                    optimizer.zero_grad(set_to_none=True)
            # ======================== 反向传播 ======================== #
            loss.backward() 

            for name, optimizer in optimizers_group.items():
                if name.startswith("geo"):
                    optimizer.step()
          

        if cur_epoch > cfg.training.geo_adjust_epochs:
            if model.stage_app_initialized == False:
                model.training_setup_stage_app()

                cano_position = model.flame.v_template.clone().unsqueeze(0)
                position_map = model.get_position_map(cano_position)
                uv_mask = model.get_uv_mask()
                uv_coords = model.get_uvcoords_sample()
                # reference_image = ground_truth['rgb']
                reference_image = to_pil_image(ground_truth['rgb'][0].detach().cpu())
                    #========== Initialize the network (DualBranchUNet) ==========
                model.dual_branch_net = DualBranchUNet(
                    device="cuda",
                    uv_sample_coords=uv_coords,
                    uv_mask=uv_mask,
                    reference_image=reference_image,
                    position_map=position_map,
                )
                model.dual_branch_net.to("cuda")
                model.dual_branch_net.train()
                model.optimizer_dual_branch_net = torch.optim.Adam(model.dual_branch_net.parameters(), lr=cfg.training.dual_branch_lr)

                model.stage_app_initialized = True

       
            progress_epoch = cur_epoch - cfg.training.geo_adjust_epochs
            total_epoch = cfg.training.epochs.insta - cfg.training.geo_adjust_epochs

            if progress_epoch > 0.9 * total_epoch:
                model.optimizer_dual_branch_net.param_groups[0]['lr'] = cfg.training.dual_branch_lr / 100
            elif progress_epoch > 0.8 * total_epoch:
                model.optimizer_dual_branch_net.param_groups[0]['lr'] = cfg.training.dual_branch_lr / 10


            output_data  = model.forward_app(input_data)
            render_image = output_data['rgb_image'] # 渲染图像（模型输出）
            gt_image     = ground_truth['rgb'] # GT 图像
            # ======================== 计算 loss ======================== #
            loss_output = criterions.accumulate_gradients_app(output_data, ground_truth) 

            loss = loss_output['loss'] # 总 loss
            # ======================== 一些中间变量（关键！） ======================== #
            bs                  = output_data['bs'] # batch size
            viewspace_points    = output_data['viewspace_points'] # 投影到视空间的点（3D→2D）
            visibility_filter   = output_data['visibility_filter'] # 是否可见（被 rasterize 到）
            radii               = output_data['radii'] # 每个 Gaussian 的屏幕半径

            #------------------------ zero grad ------------------------#  # ======================== 梯度清零 ======================== #
            for name, optimizer in optimizers_group.items():
                if name.startswith("app"):
                    optimizer.zero_grad(set_to_none=True) # set_to_none=True 可以减少显存占用（更高效）
                model.optimizer_dual_branch_net.zero_grad(set_to_none=True)
            # ======================== 反向传播 ======================== #
            loss.backward() 

            if model.delta_shapedirs.grad is not None:
                model.delta_shapedirs.grad[:, :, :model.flame.n_shape] = 0

            # ======================== densification 统计（非常关键） ======================== #
            #------------------------ do gaussian maintain ------------------------#
            for bs_ in range(bs):
                model._add_densification_stats(viewspace_points[bs_], visibility_filter[bs_]) # 当前 batch 的点投影 # 当前 batch 的可见性

            #------------------------ optimize ------------------------# # ======================== 参数更新 ======================== #
            for name, optimizer in optimizers_group.items():
                if name.startswith("app"):
                    optimizer.step()
                model.optimizer_dual_branch_net.step()
               

            # ------------------------ densify ------------------------ 
            if global_step % cfg.training.densify_interval == 0:
            
            #调试
            # if 1 == 1 :
                # do uv densification
                old_num = model.num_points  # 当前点数
                if old_num < cfg.training.max_points_num: # 没超过最大点数才允许增加
                    
                    model._uv_densify(optimizers_group['app_gs'],  # 专门优化 Gaussian 的 optimizer
                        increase_num = min(cfg.training.max_points_num - old_num, cfg.training.increase_num))  # 本次最多增加多少点
                    
                    uv_coords = model.get_uvcoords_sample()
                    model.dual_branch_net.update_uv_coords(uv_coords)

                    log(f"Do UV densification, Guassian splats: {old_num} --> {model.num_points}.")
                else:
                    log(f"Guassian splats: {old_num} has reached maximum number.")

            # ------------------------ prune ------------------------
            if global_step % cfg.training.prune_interval == 0:
                old_num = model.num_points
                model._prune_low_opacity_points(optimizers_group['app_gs'],
                                                    min_opacity = cfg.training.min_opacity)  # 删除低 opacity 的点（贡献小 / 无效点）
                
                uv_coords = model.get_uvcoords_sample()
                model.dual_branch_net.update_uv_coords(uv_coords)
                
                log(f"Prune low opacity points, Guassian splats: {old_num} --> {model.num_points}.")
            # ------------------------ reset opacity ------------------------
            if global_step % cfg.training.opacity_reset_interval == 0 and global_step != 0: # 重置透明度（避免训练后期“僵死”）
                model._reset_opacity(optimizers_group['app_gs'])

        return {'loss_output': loss_output,
                'render_image': render_image,
                'gt_image': gt_image}

#-------------------------------------------------------------------------------#

def iteration_step_flashavatar(input_data:       dict,
                              ground_truth:     dict,
                              model:            FlashAvatar,
                              criterions:       FlashAvatarLoss,
                              optimizers_group: dict,
                              cfg:              EasyDict,
                              global_step:      int,
                              cur_epoch:        int,
                              log = None,
                              **kwargs):
    
    output_data  = model(input_data)
    render_image = output_data['rgb_image']
    gt_image     = ground_truth['rgb']

    loss_output = criterions(output_data, ground_truth, global_step)

    loss = loss_output['loss']

    #------------------------ zero grad ------------------------#
    for name, optimizer in optimizers_group.items():
        optimizer.zero_grad(set_to_none=True)

    loss.backward()

    #------------------------ optimize ------------------------#
    for name, optimizer in optimizers_group.items():
        optimizer.step()

    return {'loss_output': loss_output,
            'render_image': render_image,
            'gt_image': gt_image}

#-------------------------------------------------------------------------------#

def iteration_step_gaussianavatars(input_data:       dict,
                                    ground_truth:     dict,
                                    model:            GaussianAvatars,
                                    criterions:       GaussianAvatarsLoss,
                                    optimizers_group: dict,
                                    cfg:              EasyDict,
                                    global_step:      int,
                                    cur_epoch:        int,
                                    log = None,
                                    **kwargs):

    output_data  = model(input_data)
    render_image = output_data['rgb_image']
    gt_image     = ground_truth['rgb']

    loss_output = criterions(output_data, ground_truth, global_step)

    loss = loss_output['loss']

    bs                  = output_data['bs']
    viewspace_points    = output_data['viewspace_points']
    visibility_filter   = output_data['visibility_filter']
    radii               = output_data['radii']

    #------------------------ zero grad ------------------------#
    for name, optimizer in optimizers_group.items():
        optimizer.zero_grad(set_to_none=True)

    loss.backward()

    #------------------------ do gaussian maintain ------------------------#
    for bs_ in range(bs):
        if global_step < cfg.training.densify_until_iter:
            model.max_radii2D[visibility_filter[bs_]] = torch.max(model.max_radii2D[visibility_filter[bs_]], radii[bs_][visibility_filter[bs_]])
            model._add_densification_stats(viewspace_points[bs_], visibility_filter[bs_])

            # ------------------------ densify ------------------------
            if global_step % cfg.training.densify_interval == 0:
                size_threshold = cfg.training.size_threshold if global_step > cfg.training.opacity_reset_interval else None
                model._densify_and_prune(
                    optimizers_group['gs'],
                    cfg.training.densify_grad_threshold,
                    cfg.training.min_opacity,
                    2.0,    # cameras_extent
                    size_threshold
                )

        if cfg.training.opacity_reset_interval > 0 and \
            (global_step - cfg.training.opacity_reset_start_iter) % cfg.training.opacity_reset_interval == 0:
            model._reset_opacity(optimizers_group['gs'])

    #------------------------ optimize ------------------------#
    for name, optimizer in optimizers_group.items():
        optimizer.step()

    #------------------------ increase sh degree ------------------------#
    if global_step % 1000 == 0:
        model._update_sh_degree()

     #------------------------ xyz lr scheduler ------------------------#
    if kwargs:
        xyz_scheduler_args  = kwargs['xyz_scheduler_args']

        for param_group in optimizers_group['gs'].param_groups:
            if param_group["name"] == "_xyz":
                lr = xyz_scheduler_args(global_step)
                param_group['lr'] = lr


    return {'loss_output': loss_output,
            'render_image': render_image,
            'gt_image': gt_image}

#-------------------------------------------------------------------------------#

def iteration_step_monogaussianavatar(input_data:       dict,
                                        ground_truth:     dict,
                                        model:            MonoGaussianAvatar,
                                        criterions:       MonoGaussianAvatarLoss,
                                        optimizers_group: dict,
                                        cfg:              EasyDict,
                                        global_step:      int,
                                        cur_epoch:        int,
                                        log = None,
                                        **kwargs):

    output_data  = model(input_data)
    render_image = output_data['rgb_image']
    gt_image     = ground_truth['rgb']

    loss_output = criterions(output_data, ground_truth, global_step, cur_epoch)

    loss = loss_output['loss']

    #------------------------ zero grad ------------------------#
    for name, optimizer in optimizers_group.items():
        optimizer.zero_grad(set_to_none=True)

    loss.backward()

    #------------------------ optimize ------------------------#
    for name, optimizer in optimizers_group.items():
        optimizer.step()

    return {'loss_output': loss_output,
            'render_image': render_image,
            'gt_image': gt_image}

#-------------------------------------------------------------------------------#

def iteration_step_splattingavatar(input_data:        dict,
                                    ground_truth:     dict,
                                    model:            SplattingAvatar,
                                    criterions:       SplattingAvatarLoss,
                                    optimizers_group: dict,
                                    cfg:              EasyDict,
                                    global_step:      int,
                                    cur_epoch:        int,
                                    log = None,
                                    **kwargs):
    
    output_data  = model(input_data)
    render_image = output_data['rgb_image']
    gt_image     = ground_truth['rgb']

    loss_output = criterions(output_data, ground_truth, global_step)

    loss = loss_output['loss']

    bs                  = output_data['bs']
    viewspace_points    = output_data['viewspace_points']
    visibility_filter   = output_data['visibility_filter']
    radii               = output_data['radii']

    #------------------------ zero grad ------------------------#
    for name, optimizer in optimizers_group.items():
        optimizer.zero_grad(set_to_none=True)

    loss.backward()

    #------------------------ do gaussian maintain ------------------------#
    for bs_ in range(bs):
        if global_step < cfg.training.densify_until_iter:
            model.max_radii2D[visibility_filter[bs_]] = torch.max(model.max_radii2D[visibility_filter[bs_]], radii[bs_][visibility_filter[bs_]])
            model._add_densification_stats(viewspace_points[bs_], visibility_filter[bs_])

            # ------------------------ densify ------------------------
            if global_step % cfg.training.densify_interval == 0:
                size_threshold = cfg.training.size_threshold if global_step > cfg.training.opacity_reset_interval else None
                model._densify_and_prune(
                    optimizers_group['gs'],
                    cfg.training.densify_grad_threshold,
                    cfg.training.min_opacity,
                    2.0,    # cameras_extent
                    size_threshold
                )

        if cfg.training.opacity_reset_interval > 0 and \
            (global_step - cfg.training.opacity_reset_start_iter) % cfg.training.opacity_reset_interval == 0:
            model._reset_opacity(optimizers_group['gs'])

    #------------------------ optimize ------------------------#
    for name, optimizer in optimizers_group.items():
        optimizer.step()

    #------------------------ walking on triangles ------------------------#
    if global_step % cfg.training.triangle_walk_interval == 0:
        model._walking_on_triangles(optimizers_group['gs'])

    return {'loss_output': loss_output,
            'render_image': render_image,
            'gt_image': gt_image}