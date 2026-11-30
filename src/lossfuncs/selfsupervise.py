"""
# Created: 2023-07-17 00:00
# Updated: 2025-08-07 00:01
# Copyright (C) 2023-now, RPL, KTH Royal Institute of Technology
# Author: Qingwen Zhang  (https://kin-zhang.github.io/)
# 
# This file is part of 
# * SeFlow (https://github.com/KTH-RPL/SeFlow)
# * HiMo (https://kin-zhang.github.io/HiMo)
#
# If you find this repo helpful, please cite the respective publication as 
# listed on the above website.
#
# Description: Self-supervised loss functions.
#
# All losses receive a unified dict from ssl_loss_calculator (trainer.py).
# Every frame is represented only as a List[Tensor] — no flat/offsets/sizes.
#
#   res_dict keys (per frame 'pc0', 'pc1', 'pch1', ...):
#     '{frame}_list'   : List[Tensor (N_i,3)]  one tensor per sample
#     '{frame}_labels' : List[Tensor (N_i,)]   one label vector per sample
#
#   'est_flow_list'    : List[Tensor (N_i,3)]
#   'batch_size'       : int
#   'loss_weights_dict': dict  (teflow* only)
#   'cluster_loss_args': dict  (teflowLoss only)
"""
import torch
import pytorch3d.ops as pytorch3d_ops
from assets.cuda.chamfer3D import nnChamferDis
from omegaconf.listconfig import ListConfig

MyCUDAChamferDis = nnChamferDis()

# NOTE(Qingwen 24/07/06): squared, so it's sqrt(4) = 2m, in 10Hz the vel = 20m/s ~ 72km/h
# If your scenario is different, may need adjust this TRUNCATED to 80-120km/h vel.
TRUNCATED_DIST = 4

def vote_refinement_module(pc0, 
                           pc1, 
                           clusters, 
                           flows_pd, 
                           num_stage=2, 
                           topk=[5,1], 
                           voting_size=256, 
                           inverse=False):

    if not inverse:
        assert pc0.shape[0] == clusters.shape[0]

        _, _, pc01_nn = pytorch3d_ops.knn_points(p1=(pc0+flows_pd).unsqueeze(0), p2=pc1.unsqueeze(0), K=1, return_nn=True) # [b, n, 1, 3]
        flows01_nn = (pc01_nn[0, :, :, :] - pc0[:, None, :]).contiguous() # [n, 1, 3]

        flows01_pseudo = flows01_nn
        # for i in range(num_stage):
        #     offsets01 = voting_topk(flows01_pseudo, clusters, topk[i], voting_size) # [n, k, 3]
        #     pc0_offset = pc0[:, None, :]+offsets01[clusters] # [n, k, 3]
        #     _, _, pc01_offset = pytorch3d_ops.knn_points(p1=pc0_offset.view(-1, 3).unsqueeze(0), p2=pc1.unsqueeze(0), K=1, return_nn=True)
        #     pc01_offset = pc01_offset[0].view(-1, topk[i], 3) # [n, k, 3]
        #     flows01_pseudo = pc01_offset - pc0[:, None, :]
        for i in range(num_stage-1):
            # print(topk[i], voting_size)
            # print('before:', flows01_pseudo.shape)
            offsets01 = voting_topk(flows01_pseudo, clusters, topk[i], voting_size) # [n, k, 3]
            pc0_offset = pc0[:, None, :]+offsets01[clusters] # [n, k, 3]
            _, _, pc01_offset = pytorch3d_ops.knn_points(p1=pc0_offset.view(-1, 3).unsqueeze(0), p2=pc1.unsqueeze(0), K=1, return_nn=True)
            pc01_offset = pc01_offset[0].view(-1, topk[i], 3) # [n, k, 3]
            flows01_pseudo = pc01_offset - pc0[:, None, :]
            # print('after:', flows01_pseudo.shape)

        offsets01_pseudo = voting_top1(flows01_pseudo, clusters, voting_size)
        offsets01_pseudo = offsets01_pseudo[clusters]
        _, _, pc01_nn = pytorch3d_ops.knn_points(p1=(pc0+offsets01_pseudo).unsqueeze(0), p2=pc1.unsqueeze(0), K=1, return_nn=True) # [b, n, 1, 3]
        pc01_nn = pc01_nn[0, :, 0, :]

        flow = flows_pd
        refine_flow = pc01_nn - pc0
        offsets = offsets01_pseudo
    else:
        assert pc1.shape[0] == clusters.shape[0]

        _, idxs10, _ = pytorch3d_ops.knn_points(p1=pc1.unsqueeze(0), p2=(pc0+flows_pd).unsqueeze(0), K=1, return_nn=True)
        idxs10 = idxs10[0] # [n, 1]
        pc0_inverse = pc0[idxs10.flatten()].view(idxs10.shape[0], idxs10.shape[1], 3) # [n, 1, 3]
        flows10_nn = pc1[:, None, :] - pc0_inverse
        
        flows10_pseudo = flows10_nn
        # for i in range(num_stage):
        #     offsets10 = voting_topk(flows10_pseudo, clusters, topk[i], voting_size) # [n, k, 3]
        #     pc1_offset = pc1[:, None, :]-offsets10[clusters] # [n, k, 3]
        #     _, _, pc10_offset = pytorch3d_ops.knn_points(p1=pc1_offset.view(-1, 3).unsqueeze(0), p2=pc0.unsqueeze(0), K=1, return_nn=True)
        #     pc10_offset = pc10_offset[0].view(-1, topk[i], 3) # [n, k, 3]
        #     flows10_pseudo = pc1[:, None, :] - pc10_offset
        
        for i in range(num_stage-1):
            offsets10 = voting_topk(flows10_pseudo, clusters, topk[i], voting_size) # [n, k, 3]
            pc1_offset = pc1[:, None, :]-offsets10[clusters] # [n, k, 3]
            _, _, pc10_offset = pytorch3d_ops.knn_points(p1=pc1_offset.view(-1, 3).unsqueeze(0), p2=pc0.unsqueeze(0), K=1, return_nn=True)
            pc10_offset = pc10_offset[0].view(-1, topk[i], 3) # [n, k, 3]
            flows10_pseudo = pc1[:, None, :] - pc10_offset

        offsets10_pseudo = voting_top1(flows10_pseudo, clusters, voting_size)
        offsets10_pseudo = offsets10_pseudo[clusters]
        _, idxs10, pc10_nn = pytorch3d_ops.knn_points(p1=(pc1-offsets10_pseudo).unsqueeze(0), p2=pc0.unsqueeze(0), K=1, return_nn=True)

        flow = flows_pd[idxs10].view(-1, 3)
        refine_flow = pc1 - pc10_nn[0, :, 0, :]
        offsets = offsets10_pseudo
        
    return flow, refine_flow, offsets

def calculate_bins(flows, step_min=0.01, steps_max=256):
    # set the minimal step to 2cm, i.e., the gap between two nearny bins is 2cm;
    # set the miximal number of bins to 64, i.e., the total number of intervals is 64;
    # a simple calculation: 36 km/h - [-1m, 1m] - 64 bins - 0.03125m
    valid = torch.linalg.norm(flows, dim=-1)<=TRUNCATED_DIST**0.5
    flows = flows[valid]
    # print('in calculate_bins:')
    # print('flows: ', flows.shape)
    x_min, x_max = flows[:, 0].min().item(), flows[:, 0].max().item()
    y_min, y_max = flows[:, 1].min().item(), flows[:, 1].max().item()
    # print('calculate bins: x /y min and max: ', x_min, x_max, y_min, y_max)
    if x_max > TRUNCATED_DIST ** 0.5: x_max = TRUNCATED_DIST ** 0.5
    if y_max > TRUNCATED_DIST ** 0.5: y_max = TRUNCATED_DIST ** 0.5
    if x_min < -TRUNCATED_DIST ** 0.5: x_min = -TRUNCATED_DIST ** 0.5
    if y_min < -TRUNCATED_DIST ** 0.5: y_min = -TRUNCATED_DIST ** 0.5

    steps_x = int((x_max - x_min) / step_min)
    steps_y = int((y_max - y_min) / step_min)
    if steps_x > steps_max: steps_x = steps_max
    if steps_y > steps_max: steps_y = steps_max

    bins_x = torch.linspace(x_min, x_max, steps_x, device=flows.device)
    bins_y = torch.linspace(y_min, y_max, steps_y, device=flows.device)

    # handle boudary conditition
    interval_x = bins_x[1] - bins_x[0]
    interval_y = bins_y[1] - bins_y[0]
    bins_x = torch.cat([bins_x, bins_x[-1:]+interval_x], dim=0)
    bins_y = torch.cat([bins_y, bins_y[-1:]+interval_y], dim=0)
    # print('bins_x: ', bins_x)
    # print('bins_y: ', bins_y)

    return bins_x, bins_y

# top 1 discrete flow per cluster over all offsets
def voting_top1(flows, labels, voting_size=256):
    assert flows.dim()==3 # [n, k, 3]
    assert len(flows)==len(labels)
    n, k, _ = flows.shape
    l = int(labels.max().item()+1)

    flows = flows.view(-1, 3) # [n*k, 3]
    l_idxs = labels.repeat_interleave(k).flatten() # cluster idx, [n*k]
    k_idxs = torch.arange(0, k, device=flows.device).repeat(n).flatten() # offset idx, [n*k] 

    bins_x, bins_y = calculate_bins(flows, steps_max=voting_size)
    h, w = len(bins_y), len(bins_x)
    voxels_x = torch.bucketize(flows[:, 0], boundaries=bins_x, right=True) 
    voxels_y = torch.bucketize(flows[:, 1], boundaries=bins_y, right=True) 
    voxels_x = voxels_x.flatten() - 1 # [n, k, kk]
    voxels_y = voxels_y.flatten() - 1
    # print('voxels_x: ', voxels_x)
    # print('voxels_y: ', voxels_y)
    valid = (voxels_x>=0) & (voxels_y>=0) & (voxels_x<w) & (voxels_y<h)
    assert valid.sum()>0
    # print('valid: ', valid.sum()/len(valid))

    flows = flows[valid]
    l_idxs = l_idxs[valid]
    k_idxs = k_idxs[valid]
    voxels_x = voxels_x[valid]
    voxels_y = voxels_y[valid]

    idxs = l_idxs * k * h * w + k_idxs * h * w + voxels_y * w + voxels_x

    votes = torch.zeros(size=(l * k * h * w,), device=flows.device)
    votes.scatter_add_(dim=0, index=idxs, src=torch.ones(size=(len(idxs),), device=votes.device))

    votes = votes.view(l, k, h, w)
    topk_vals, topk_idxs = votes.view(l, -1).max(1) # [l]
    offsets = torch.stack([bins_x[topk_idxs%w], bins_y[topk_idxs//w%h], torch.zeros([l], device=flows.device)], dim=-1) # [l, 3]
    offsets[:, 0] += (bins_x[1]-bins_x[0])/2
    offsets[:, 1] += (bins_y[1]-bins_y[0])/2
    offsets[topk_vals==0, :] = 0.0 
    # print('offsets: ', offsets[1])
    # print('topk vals: ', topk_vals.max(), topk_vals.min(), topk_vals)
    return offsets

# top k discrete flows per cluster
def voting_topk(flows, labels, topk, voting_size=256):
    assert flows.dim() == 3 # [n, k, 3]
    assert len(flows)==len(labels)
    n, k, _ = flows.shape
    l = int(labels.max().item()+1)
    unqs = torch.unique(labels)
    assert len(unqs)==l

    flows = flows.view(-1, 3).contiguous() # [n*k, 3]
    l_idxs = labels.repeat_interleave(k) # [n*k]

    bins_x, bins_y = calculate_bins(flows, steps_max = voting_size)
    h, w = len(bins_y), len(bins_x)
    voxels_x = torch.bucketize(flows[:, 0], boundaries=bins_x, right=True) 
    voxels_y = torch.bucketize(flows[:, 1], boundaries=bins_y, right=True) 
    voxels_x = voxels_x.flatten() - 1
    voxels_y = voxels_y.flatten() - 1

    valid = (voxels_x>=0) & (voxels_y>=0) & (voxels_x<w) & (voxels_y<h) 
    assert valid.sum()>0

    flows = flows[valid]
    l_idxs = l_idxs[valid]
    voxels_x = voxels_x[valid]
    voxels_y = voxels_y[valid]

    idxs = l_idxs * h *w + voxels_y * w + voxels_x
    votes = torch.zeros(size=(l * h * w,), device=flows.device)
    votes.scatter_add_(dim=0, index=idxs, src=torch.ones(size=(len(idxs),), device=votes.device))

    votes = votes.view(1, l, h, w)
    votes_pool = torch.nn.functional.max_pool2d(votes, kernel_size=3, stride=1, padding=1)
    mask = (votes == votes_pool).float().clamp(min=0.0)
    votes = votes * mask
    votes = votes[0]

    topk_vals, topk_idxs = torch.topk(votes.view(l, -1), k=topk, dim=1) # [l, k]
    offsets = torch.stack([bins_x[topk_idxs%w], bins_y[topk_idxs//w%h], torch.zeros([l, topk], device=flows.device)], dim=-1) # [l, k, 3]
    offsets[:, :, 0] += (bins_x[1]-bins_x[0])/2
    offsets[:, :, 1] += (bins_y[1]-bins_y[0])/2
    offsets[(topk_vals==0)[:, :, None].expand(-1, -1, 3)] = 0.0 
    # print('topk vals: ', topk_vals)
    # print('topk offsets: ', offsets)
    return offsets
def error_calculation_per_point(flows_pd, flows_gt, labels):
    valid_pd = torch.linalg.norm(flows_pd, dim=-1)<=TRUNCATED_DIST**0.5
    valid_gt = torch.linalg.norm(flows_gt, dim=-1)<=TRUNCATED_DIST**0.5
    valid = torch.logical_and(valid_pd, valid_gt)

    flows_pd = flows_pd[valid]
    flows_gt = flows_gt[valid]
    errors = torch.nn.functional.l1_loss(flows_pd, flows_gt, reduction='none') # [l, 3]
    errors = errors.mean(dim=-1)

    return errors.mean()

def histflowLoss(res_dict):

    pc0_list = res_dict['pc0_list']
    pc1_list = res_dict['pc1_list']
    flow_pd_list = res_dict['est_flow_list']
    label0_list = res_dict['pc0_labels_list']
    label1_list= res_dict['pc1_labels_list']

    assert 'num_stage' in res_dict and 'voting_size' in res_dict and 'topk' in res_dict, "num_stage, voting_size and topk should be provided in res_dict for histflowLoss"

    num_stage = res_dict['num_stage']
    voting_size = res_dict['voting_size']
    topk = res_dict['topk']
    loss_type = res_dict['loss_type']

    assert isinstance(topk, (list, ListConfig)) and len(topk)==num_stage, f"topk should be a list, but got {type(topk)}"
    assert len(topk)==num_stage, f"topk length should be equal to num_stage, but got {len(topk)} and {num_stage}"
    assert topk[-1] == 1, f"the last stage should be topk=1 for pseudo label generation, but got {topk[-1]}"

    error0_knn_point = torch.tensor(0.0, device=pc0_list[0].device)
    error1_knn_point = torch.tensor(0.0, device=pc0_list[0].device)
    error0_offsets_point = torch.tensor(0.0, device=pc0_list[0].device)
    error1_offsets_point = torch.tensor(0.0, device=pc0_list[0].device)

    for pc0, pc1, flow_pd, label0, label1 in zip(pc0_list, pc1_list, flow_pd_list, label0_list, label1_list):

        unqs0, clusters0, counts0 = torch.unique(label0, return_inverse=True, return_counts=True)
        assert len(unqs0)==int(clusters0.max().item()+1)
        unqs1, clusters1, counts1 = torch.unique(label1, return_inverse=True, return_counts=True)
        assert len(unqs1)==int(clusters1.max().item()+1)

        flows_pd, flows_refine, offsets_refine = vote_refinement_module(pc0, pc1, clusters0, flow_pd, num_stage=num_stage, topk=topk, voting_size=voting_size, inverse=False)
        flows_pd_inverse, flows_inverse_refine, offsets_inverse_refine = vote_refinement_module(pc0, pc1, clusters1, flow_pd, num_stage=num_stage, topk=topk, voting_size=voting_size, inverse=True)

        if loss_type == 'knn' or loss_type == 'offsets+knn':
            pseudo_flow01 = flows_refine
            pseudo_flow10 =  flows_inverse_refine

            error0_knn_point += error_calculation_per_point(flows_pd, pseudo_flow01, clusters0)
            error1_knn_point += error_calculation_per_point(flows_pd_inverse, pseudo_flow10, clusters1)
        else:
            error0_knn_point += 0
            error1_knn_point += 0

        if loss_type == 'offsets' or loss_type == 'offsets+knn':
            pseudo_flow01 = offsets_refine # flows_refine
            pseudo_flow10 = offsets_inverse_refine # flows_inverse_refine

            error0_offsets_point += error_calculation_per_point(flows_pd, pseudo_flow01, clusters0)
            error1_offsets_point += error_calculation_per_point(flows_pd_inverse, pseudo_flow10, clusters1)
        else:
            error0_offsets_point += 0
            error1_offsets_point += 0

    res_loss = {
        'loss01_knn': error0_knn_point,
        'loss10_knn': error1_knn_point,
        'loss01_offsets': error0_offsets_point,
        'loss10_offsets': error1_offsets_point,
        }
    return res_loss

def generate_pseudo_flow(flows_refine, offsets_refine):
    is_dynamic = torch.linalg.norm(offsets_refine, dim=1) > 0.1
    pseudo_flow = torch.where(
        is_dynamic.unsqueeze(-1),
        flows_refine,
        offsets_refine,
    )
    return pseudo_flow.detach()

# def histflowLoss(res_dict):
#     pc0 = res_dict['pc0']
#     pc1 = res_dict['pc1']
#     flow0_pd = res_dict['est_flow']
#     flow0_gt = res_dict['gt_flow']
#     label0 = res_dict['pc0_labels']
#     label1 = res_dict['pc1_labels']
#     # print('histflowLoss: ', res_dict.keys(), pc0.shape, pc1.shape, flow0_pd.shape, flow0_gt.shape, label0.shape, label1.shape)

#     error0_point, error1_point = chamfer_distance_flow(pc0, pc1, label0, label1, flow0_pd, flow0_gt)

#     res_loss = {
#         'loss': error0_point + error1_point,
#         }
#     return res_loss

# FIXME(Qingwen 25-07-21): hardcoded 10 Hz. Adjust for datasets with different timestamps.
DELTA_T = 0.1  # seconds


# ---- helpers -----------------------------------------------------------------

def get_time_delta(frame_id):
    """Return (time_delta, factor).
    pch1->(-0.1,1), pch2->(-0.2,2), pc1->(+0.1,1), pc2->(+0.2,2)
    """
    if frame_id.startswith('pch'):
        n = int(frame_id[3:]) if len(frame_id) > 3 else 1
        return -DELTA_T * n, n
    elif frame_id.startswith('pc'):
        n = int(frame_id[2:]) if len(frame_id) > 2 else 1
        return DELTA_T * n, n
    raise ValueError(f"Unknown frame ID: {frame_id}")


def _frame_keys(res_dict):
    """Auxiliary frame ids present in res_dict (e.g. ['pc1', 'pch1']), excluding pc0."""
    return [k.replace('_list', '') for k in res_dict
            if k.endswith('_list') \
                and k != 'pc0_list' and k != 'est_flow_list' and not k.endswith('_labels_list')]


# ---- helpers shared by teflow* -----------------------------------------------

def batched_chamfer_related(res_dict, timer=None):
    """Chamfer + dynamic-chamfer over all auxiliary frames via CUDA streams.

    Returns
    -------
    total_chamfer_dis, total_dynamic_chamfer_dis : scalar Tensors
    frame_keys : List[str]
    """
    pc0_list      = res_dict['pc0_list']
    flow_list     = res_dict['est_flow_list']
    pc0_lab_list  = res_dict['pc0_labels_list']
    frame_keys    = _frame_keys(res_dict)
    loss_w        = res_dict['loss_weights_dict']
    chamfer_w     = loss_w.get('chamfer_dis', 0.0)
    dyn_chamfer_w = loss_w.get('dynamic_chamfer_dis', 0.0)

    total_chamfer_dis       = torch.tensor(0.0, device=pc0_list[0].device)
    total_dynamic_chamfer_dis = torch.tensor(0.0, device=pc0_list[0].device)

    for frame_id in frame_keys:
        time_delta, factor = get_time_delta(frame_id)
        weight      = 1.0 if frame_id == 'pc1' else 1.0 / pow(2, factor)
        target_list = res_dict[f'{frame_id}_list']

        # Projected positions: list comprehension keeps everything per-sample
        proj_list = [p0 + (fv / DELTA_T) * time_delta
                     for p0, fv in zip(pc0_list, flow_list)]

        if chamfer_w > 0:
            total_chamfer_dis += MyCUDAChamferDis(
                proj_list, target_list, truncate_dist=TRUNCATED_DIST * factor
            ) * weight

        if dyn_chamfer_w <= 0:
            continue

        tgt_lab_list = res_dict[f'{frame_id}_labels_list']
        proj_dyn, tgt_dyn = [], []
        for proj_i, p0_lab_i, tgt_i, tgt_lab_i in zip(
                proj_list, pc0_lab_list, target_list, tgt_lab_list):
            dp = proj_i[p0_lab_i > 0]
            dt = tgt_i[tgt_lab_i > 0]
            if dp.shape[0] > 256 and dt.shape[0] > 256:
                proj_dyn.append(dp)
                tgt_dyn.append(dt)

        if len(proj_dyn) >= 1:
            total_dynamic_chamfer_dis += MyCUDAChamferDis(
                proj_dyn, tgt_dyn, truncate_dist=TRUNCATED_DIST * factor
            ) * weight

    n = len(frame_keys)
    if n > 0:
        total_chamfer_dis       /= n
        total_dynamic_chamfer_dis /= n

    return total_chamfer_dis, total_dynamic_chamfer_dis, frame_keys

# ---- multi-frame cluster loss (teflow) -------------------
# Based on TeFlow paper: https://arxiv.org/abs/2602.19053
def multi_frames_clusterLoss(
    pc0_list, pc0_lab_list, flow_list,
    frame_keys, frames_dists, frames_indices, res_dict, args={}
):
    """RANSAC-weighted cluster consistency loss across multiple temporal frames.

    frames_dists[frame_id]   : List[(N_i,)]  per-sample dist from batched_disid_res
    frames_indices[frame_id] : List[(N_i,)]  per-sample LOCAL idx into frame_list[i]
    """
    TOP_K         = int(args.get('top_k_candidates', 5))
    COS_THRESH    = args.get('ransac_cos_threshold', 0.7071)
    TIME_DECAY    = args.get('time_decay_factor', 0.9)
    NET_EST_W     = args.get('network_estimate_weight', 1.0)

    all_cluster_flows, all_target_flows, all_avg_losses = [], [], []

    for i, (p0, lab0, fv) in enumerate(zip(pc0_list, pc0_lab_list, flow_list)):
        for label in torch.unique(lab0):
            if label <= 1:
                continue

            cluster_mask  = (lab0 == label)
            cluster_flows = fv[cluster_mask]

            ext_flows, ext_dists, ext_tw = [], [], []
            for frame_id in frame_keys:
                dist_c = frames_dists[frame_id][i][cluster_mask]
                idx_c  = frames_indices[frame_id][i][cluster_mask]
                if dist_c.shape[0] <= TOP_K:
                    continue
                topk_dists, topk_local = torch.topk(dist_c, k=TOP_K)
                target_pts = res_dict[f'{frame_id}_list'][i][idx_c[topk_local]]
                src_pts    = p0[cluster_mask][topk_local]
                time_delta, factor = get_time_delta(frame_id)
                # Eq. 3 in the TeFlow paper, with time decay and directionality
                flows = (target_pts - src_pts) / factor * (-1 if time_delta < 0 else 1)
                ext_flows.append(flows)
                ext_dists.append(topk_dists)
                ext_tw.append(torch.full((TOP_K,), pow(TIME_DECAY, factor), device=p0.device))

            if not ext_flows:
                continue

            # Eq. 2 in the TeFlow paper
            net_avg = cluster_flows.mean(dim=0)
            net_mag = torch.linalg.norm(net_avg)
            # Eq. 4 in the TeFlow paper
            all_cands = torch.cat(ext_flows + [net_avg.unsqueeze(0)], dim=0)
            all_d     = torch.cat(ext_dists + [net_mag.unsqueeze(0)], dim=0)
            all_tw    = torch.cat(ext_tw, dim=0)
            if all_cands.shape[0] < 2:
                continue

            d_norm  = (all_d - all_d.min()) / (all_d.max() - all_d.min() + 1e-6)
            # Eq. 5
            cos_sim = torch.nn.functional.cosine_similarity(
                all_cands[:, None, :], all_cands[None, :, :], dim=-1)
            inlier  = cos_sim > COS_THRESH
            # Eq. 6
            weights = torch.cat([all_tw * (1 + d_norm[:-1]),
                                  (NET_EST_W * (1 + d_norm[-1])).unsqueeze(0)])
            # Eq. 7
            scores  = torch.matmul(inlier.float(), weights.unsqueeze(1)).squeeze()
            best    = torch.argmax(scores)

            # Eq. 8
            inlier_flows = all_cands[inlier[best]]
            inlier_w     = weights[inlier[best]]
            denom = inlier_w.sum()
            target_flow = (inlier_w.unsqueeze(1) * inlier_flows).sum(dim=0) / denom \
                          if denom > 1e-6 else all_cands[best]

            all_cluster_flows.append(cluster_flows)
            all_target_flows.append(target_flow.expand_as(cluster_flows))
            all_avg_losses.append(
                torch.linalg.vector_norm(cluster_flows - target_flow, dim=-1).mean()
            )

    # FIXME(Qingwen): maybe afterward we can have weight here to specific different weight on point/cluster etc.
    if not all_cluster_flows:
        return torch.tensor(0.0, device=flow_list[0].device)
    # Eq. 9 with two terms
    # NOTE(Qingwen): Point-level term
    loss  = torch.nn.functional.mse_loss(
        torch.cat(all_cluster_flows), torch.cat(all_target_flows)
    )
    # NOTE(Qingwen): Cluster-level term
    loss += torch.stack(all_avg_losses).mean()
    return loss


# ---- shared cluster loop (seflow / seflowpp) -------------------
# SeFlow Paper: https://arxiv.org/pdf/2407.01702
def _seflow_cluster_loop(pc0_list, pc1_list, pc0_lab_list, pc1_lab_list,
                          flow_list, dist0_list, idx0_list):
    """Per-sample seflow cluster loss (Eq. 6-11).

    dist0_list, idx0_list : output of batched_disid_res(pc0_list, pc1_list)
    idx0_list[i] is LOCAL into pc1_list[i].
    Returns (static_cluster_loss, moved_cluster_loss, have_any_dynamic).
    """
    dev = flow_list[0].device
    static_loss    = torch.tensor(0.0, device=dev)
    cluster_norms  = []
    fallback_dists = []
    have_any_dyn   = False

    for p0, p1, lab0, lab1, fv, dist0, idx0 in zip(
            pc0_list, pc1_list, pc0_lab_list, pc1_lab_list,
            flow_list, dist0_list, idx0_list):
        have_dyn = (lab0 > 0).sum() > 256 and (lab1 > 0).sum() > 256
        if have_dyn:
            have_any_dyn = True
            fallback_dists.append(dist0)

        for label in torch.unique(lab0):
            mask = (lab0 == label)
            if label == 0:
                # Eq. 6 in the paper
                static_loss += torch.linalg.vector_norm(fv[mask], dim=-1).mean()
            elif label > 1 and have_dyn:
                c_flow = fv[mask]
                c_idx0 = idx0[mask]
                # Eq. 8 in the paper
                sorted_local = torch.argsort(dist0[mask], descending=True)
                max_idx = torch.nonzero(lab1[c_idx0[sorted_local]] > 0).squeeze(1)
                if max_idx.shape[0] == 0:
                    continue
                best     = sorted_local[max_idx[0]]
                # Eq. 9 in the paper
                max_flow = p1[c_idx0[best]] - p0[mask][best]
                # Eq. 10 in the paper
                cluster_norms.append(torch.linalg.vector_norm(c_flow - max_flow, dim=-1))

    if cluster_norms:
        # Eq. 11
        moved_loss = torch.cat(cluster_norms).mean()
    elif have_any_dyn:
        all_d = torch.cat(fallback_dists)
        moved_loss = torch.mean(all_d[all_d <= TRUNCATED_DIST])
    else:
        moved_loss = torch.tensor(0.0, device=dev)

    return static_loss, moved_loss

# from paper: https://arxiv.org/abs/2602.19053
def teflowLoss(res_dict, timer=None):
    """Temporal seflow: chamfer over all frames + static + RANSAC cluster loss."""
    pc0_list     = res_dict['pc0_list']
    flow_list    = res_dict['est_flow_list']
    pc0_lab_list = res_dict['pc0_labels_list']

    chamfer_dis, dynamic_chamfer_dis, frame_keys = batched_chamfer_related(res_dict, timer)

    static_loss = torch.tensor(0.0, device=pc0_list[0].device)
    for fv, lab in zip(flow_list, pc0_lab_list):
        if (lab == 0).any():
            static_loss += torch.linalg.vector_norm(fv[lab == 0], dim=-1).mean()
    static_loss /= max(len(pc0_list), 1)

    cluster_weight = res_dict['loss_weights_dict'].get('cluster_based_pc0pc1', 0.0)
    if cluster_weight > 0:
        frames_dists, frames_indices = {}, {}
        for frame_id in frame_keys:
            d_list, i_list = MyCUDAChamferDis.batched_disid_res(
                pc0_list, res_dict[f'{frame_id}_list'],
            )
            frames_dists[frame_id]   = d_list
            frames_indices[frame_id] = i_list

        moved_cluster_loss = multi_frames_clusterLoss(
            pc0_list, pc0_lab_list, flow_list,
            frame_keys, frames_dists, frames_indices, res_dict,
            res_dict.get('cluster_loss_args', {}),
        )
    else:
        moved_cluster_loss = torch.tensor(0.0, device=pc0_list[0].device)

    return {
        'chamfer_dis':          chamfer_dis,
        'dynamic_chamfer_dis':  dynamic_chamfer_dis,
        'static_flow_loss':     static_loss,
        'cluster_based_pc0pc1': moved_cluster_loss,
    }

# from paper: https://arxiv.org/abs/2503.00803
def seflowppLoss(res_dict, timer=None):
    """seflow++ loss: bidirectional (pc1 + pch1) chamfer + cluster, B samples."""
    pc0_list      = res_dict['pc0_list']
    pc1_list      = res_dict['pc1_list']
    pch1_list     = res_dict['pch1_list']
    flow_list     = res_dict['est_flow_list']
    pc0_lab_list  = res_dict['pc0_labels_list']
    pc1_lab_list  = res_dict['pc1_labels_list']
    pch1_lab_list = res_dict['pch1_labels_list']
    dev           = pc0_list[0].device

    fwd_list  = [p0 + fv for p0, fv in zip(pc0_list, flow_list)]
    bwd_list  = [p0 - fv for p0, fv in zip(pc0_list, flow_list)]

    # Chamfer: both temporal directions concurrently
    chamfer_dis  = MyCUDAChamferDis(fwd_list, pc1_list,  truncate_dist=TRUNCATED_DIST)
    chamfer_dis += MyCUDAChamferDis(bwd_list, pch1_list, truncate_dist=TRUNCATED_DIST)

    # Dynamic chamfer
    dyn_fwd, dyn_pc1   = [], []
    dyn_bwd, dyn_pch1  = [], []
    for fwd_i, bwd_i, p1_i, ph1_i, lab0_i, lab1_i, labh1_i in zip(
            fwd_list, bwd_list, pc1_list, pch1_list,
            pc0_lab_list, pc1_lab_list, pch1_lab_list):
        dyn_mask = lab0_i > 0
        if dyn_mask.sum() > 256:
            dp1 = p1_i[lab1_i > 0]
            dph = ph1_i[labh1_i > 0]
            if dp1.shape[0]  > 256: dyn_fwd.append(fwd_i[dyn_mask]); dyn_pc1.append(dp1)
            if dph.shape[0]  > 256: dyn_bwd.append(bwd_i[dyn_mask]); dyn_pch1.append(dph)

    dynamic_chamfer_dis = torch.tensor(0.0, device=dev)
    if len(dyn_fwd) >= 1:
        dynamic_chamfer_dis += MyCUDAChamferDis(dyn_fwd, dyn_pc1, truncate_dist=TRUNCATED_DIST)
    if len(dyn_bwd) >= 1:
        dynamic_chamfer_dis += MyCUDAChamferDis(dyn_bwd, dyn_pch1, truncate_dist=TRUNCATED_DIST)

    dist0_list, idx0_list = MyCUDAChamferDis.batched_disid_res(pc0_list, pc1_list)
    static_loss, moved_cluster_loss = _seflow_cluster_loop(
        pc0_list, pc1_list, pc0_lab_list, pc1_lab_list,
        flow_list, dist0_list, idx0_list,
    )

    return {
        'chamfer_dis':          chamfer_dis / 2.0,
        'dynamic_chamfer_dis':  dynamic_chamfer_dis / 2.0,
        'static_flow_loss':     static_loss,
        'cluster_based_pc0pc1': moved_cluster_loss,
    }

# from paper: https://arxiv.org/abs/2407.01702
def seflowLoss(res_dict, timer=None):
    """seflow loss: single future frame (pc1), batched over B samples."""
    pc0_list     = res_dict['pc0_list']
    pc1_list     = res_dict['pc1_list']
    flow_list    = res_dict['est_flow_list']
    pc0_lab_list = res_dict['pc0_labels_list']
    pc1_lab_list = res_dict['pc1_labels_list']
    dev          = pc0_list[0].device

    fwd_list = [p0 + fv for p0, fv in zip(pc0_list, flow_list)]

    chamfer_dis = MyCUDAChamferDis(fwd_list, pc1_list, truncate_dist=TRUNCATED_DIST)

    # Dynamic chamfer
    dyn_fwd, dyn_pc1 = [], []
    for fwd_i, p1_i, lab0_i, lab1_i in zip(fwd_list, pc1_list, pc0_lab_list, pc1_lab_list):
        dp1 = p1_i[lab1_i > 0]
        if (lab0_i > 0).sum() > 256 and dp1.shape[0] > 256:
            dyn_fwd.append(fwd_i[lab0_i > 0])
            dyn_pc1.append(dp1)

    dynamic_chamfer_dis = torch.tensor(0.0, device=dev)
    if len(dyn_fwd) >= 1:
        dynamic_chamfer_dis = MyCUDAChamferDis(dyn_fwd, dyn_pc1, truncate_dist=TRUNCATED_DIST)

    dist0_list, idx0_list = MyCUDAChamferDis.batched_disid_res(pc0_list, pc1_list)
    static_loss, moved_cluster_loss = _seflow_cluster_loop(
        pc0_list, pc1_list, pc0_lab_list, pc1_lab_list,
        flow_list, dist0_list, idx0_list,
    )

    return {
        'chamfer_dis':          chamfer_dis,
        'dynamic_chamfer_dis':  dynamic_chamfer_dis,
        'static_flow_loss':     static_loss,
        'cluster_based_pc0pc1': moved_cluster_loss,
    }
