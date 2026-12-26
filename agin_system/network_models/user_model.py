import torch
import numpy as np
import math

from network_models.Parameters import *
from network_models import channel_RF_model as rf
from network_models import channel_FSO_model  as fso


def simulate_cluster_mobility(
    n_users: int,
    n_steps: int,
    n_uavs: int,
    map_center: float = map_center,
    ratio_mobile: float = 0.8,
    shape: str = "ellipse",         # "circle" (hình tròn/cầu) hoặc "ellipse" (hình elip)
    radius_x: float = 100.0,         # Bán kính theo trục dọc hướng di chuyển (m)
    radius_y: float = 100.0,         # Bán kính theo trục ngang (nếu shape="circle", sẽ lấy bằng radius_x)
    step_speed_mean: float = 20.0,   # Tốc độ di chuyển trung bình của cả đoàn (m/s)
    step_speed_std: float = 0.2,
    rw_radius: float = 5,         # Biên độ dao động cục bộ của từng xe bên trong khối
    delta_t: float = 1.0,
    device: str = "cuda",
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """
    Simulate Group Cluster Mobility (RPGM-style) where each group forms a
    circle or ellipse cluster and moves together toward a common direction.
    """
    limit_map = 2.0 * map_center
    dev = torch.device(device if (device == "cuda" and torch.cuda.is_available()) else "cpu")

    if shape == "circle":
        radius_y = radius_x

    positions = torch.zeros((n_users, n_steps, 3), device=dev, dtype=dtype)

    n_mobile = int(ratio_mobile * n_users)
    perm = torch.randperm(n_users, device=dev)
    mobile_idx = perm[:n_mobile]
    static_idx = perm[n_mobile:]

    group_ids = torch.arange(n_users, device=dev) % n_uavs
    margin = min(300.0, limit_map * 0.15)
    group_centers = torch.empty((n_uavs, 2), device=dev, dtype=dtype).uniform_(
        margin, limit_map - margin
    )

    # Khởi tạo độ lệch (offset) cục bộ của từng mobile user bên trong hình tròn/elip
    # Dùng sqrt(uniform(0, 1)) để phân bố ĐỀU diện tích (không bị dồn quá chặt ở tâm)
    if n_mobile > 0:
        m_group_ids = group_ids[mobile_idx]
        r_norm = torch.sqrt(torch.empty(n_mobile, device=dev, dtype=dtype).uniform_(0.0, 1.0))
        theta = torch.empty(n_mobile, device=dev, dtype=dtype).uniform_(0.0, 2.0 * math.pi)
        # Tọa độ cục bộ trong hệ trục gắn với đoàn:
        # local_x dọc theo hướng di chuyển, local_y vuông góc với hướng di chuyển
        local_x = r_norm * radius_x * torch.cos(theta)
        local_y = r_norm * radius_y * torch.sin(theta)
    else:
        return positions

    # Đặt vị trí ban đầu cho user đứng yên
    if static_idx.numel() > 0:
        static_noise = torch.randn((static_idx.numel(), 2), device=dev, dtype=dtype) * 100.0
        static_pos = (group_centers[group_ids[static_idx]] + static_noise).clamp_(0.0, limit_map)
        positions[static_idx, :, :2] = static_pos.unsqueeze(1)

    # Hướng di chuyển ban đầu của từng đoàn
    group_base_angle = torch.empty(n_uavs, device=dev, dtype=dtype).uniform_(0.0, 2.0 * math.pi)
    group_pos = group_centers.clone()

    # Lưu vị trí t = 0 cho các xe mobile
    cos_a = torch.cos(group_base_angle[m_group_ids])
    sin_a = torch.sin(group_base_angle[m_group_ids])
    init_offset_x = local_x * cos_a - local_y * sin_a
    init_offset_y = local_x * sin_a + local_y * cos_a
    positions[mobile_idx, 0, 0] = (group_pos[m_group_ids, 0] + init_offset_x).clamp_(0.0, limit_map)
    positions[mobile_idx, 0, 1] = (group_pos[m_group_ids, 1] + init_offset_y).clamp_(0.0, limit_map)

    # Vòng lặp mô phỏng theo thời gian
    for t in range(1, n_steps):
        # 1. Cập nhật vector tiến của tâm mỗi đoàn
        angle_noise = torch.empty(n_uavs, device=dev, dtype=dtype).uniform_(-0.15, 0.15)
        angles = group_base_angle + angle_noise

        dists = (torch.randn(n_uavs, device=dev, dtype=dtype) * step_speed_std + step_speed_mean) * delta_t
        dists.clamp_(min=0.1)

        dir_x = torch.cos(angles)
        dir_y = torch.sin(angles)
        adv_vec = torch.stack([dists * dir_x, dists * dir_y], dim=-1)

        new_group_pos = group_pos + adv_vec

        # 2. Phản xạ khi tâm đoàn chạm biên
        hit_left = new_group_pos[:, 0] < radius_x
        hit_right = new_group_pos[:, 0] > limit_map - radius_x
        hit_bot = new_group_pos[:, 1] < radius_x
        hit_top = new_group_pos[:, 1] > limit_map - radius_x

        group_base_angle = torch.where(hit_left | hit_right, math.pi - group_base_angle, group_base_angle)
        group_base_angle = torch.where(hit_bot | hit_top, -group_base_angle, group_base_angle)

        new_group_pos[:, 0].clamp_(radius_x, limit_map - radius_x)
        new_group_pos[:, 1].clamp_(radius_x, limit_map - radius_x)
        group_pos = new_group_pos

        # 3. Xoay đội hình hình khối (local_x, local_y) theo hướng đi hiện tại của đoàn
        c = dir_x[m_group_ids]
        s = dir_y[m_group_ids]
        ref_x = group_pos[m_group_ids, 0] + (local_x * c - local_y * s)
        ref_y = group_pos[m_group_ids, 1] + (local_x * s + local_y * c)

        # 4. Cộng nhiễu Random Walk cục bộ nhỏ cho từng xe bên trong khối
        rw_angles = torch.empty(n_mobile, device=dev, dtype=dtype).uniform_(0.0, 2.0 * math.pi)
        rw_dists = torch.empty(n_mobile, device=dev, dtype=dtype).uniform_(0.0, rw_radius)

        positions[mobile_idx, t, 0] = (ref_x + rw_dists * torch.cos(rw_angles)).clamp_(0.0, limit_map)
        positions[mobile_idx, t, 1] = (ref_y + rw_dists * torch.sin(rw_angles)).clamp_(0.0, limit_map)

    return positions


def simulate_user_mobility(
        n_users, n_steps, n_uavs,
        distribution='gaussian',  
        ratio_mobile = 0.2,
        device ="cuda", 
        dtype = torch.float32
        ):

    """
    Simulate user mobility with 20% of them will move, while the rest
    is standing (not moving) 

    Args: 
        n_users (int) : Number of users
        n_steps (int) : Number of time steps
        map_center (float): Half of the area size 
        distribution (str) : User mobility models
        n_uavs (int) : Number of hotspots 
        ratio_mobile (float) : Ratio of moving users and total one
    Returns:
        positions: np.ndarray of shape (n_users, n_steps, 2) 
    """

    positions = np.zeros((n_users, n_steps, 2))  
    n_mobile  = int(ratio_mobile * n_users)
    mobile_indices = np.random.choice(n_users, n_mobile, replace=False)
    static_indices = [i for i in range(n_users) if i not in mobile_indices]

    if distribution == 'gaussian':

        if n_uavs > 1 :
            spot_centers = []

            for _ in range(n_uavs):
                mean = np.random.uniform(300, map_center * 2 - 300,2)   
                spot_centers.append(mean)       
            spot_users = [0]

            while any(np.array(spot_users) <=0 ):
                nums = np.random.normal(n_users // n_uavs,20,size= n_uavs)
                spot_users = [int(num) for num in nums]
                spot_users[-1] = n_users - sum(spot_users[:-1])
            idx = 0

            for i in range(n_uavs):
                count = spot_users[i]          
                group = np.arange(idx, idx+ count)  
                init_pos = np.random.normal(spot_centers[i], 200, (count, 2)) 
                positions[group, 0, :] = init_pos 
                idx +=count 

        else:
            mean = np.random.uniform(300, map_center * 2 -300, 2)
            positions[:,0,:] = np.random.normal(mean, 300, (n_users,2))
    elif distribution == 'uniform':
        positions[:,0,:] = np.random.uniform(0,map_center*2, (n_users, 2))


    # Clip initial positions to boundaries in map 
    positions[:,0,:] = np.clip(positions[:,0,:], 0, map_center * 2)
    positions[static_indices,:,:] = positions[static_indices, 0, :][:,None,:]

    alpha = 0.75
    avg_speed = 1.358 #m/s Men who is (20-29) age years old.  
    delta_t = 1.0 
    speeds = np.zeros(n_users)
    directions = np.random.uniform(low=0, high=360,size=n_users)
    avg_direction = directions.copy()

    
    for t in range(1,n_steps):

        s_x = np.random.normal(0,1, size=n_mobile)
        d_x = np.random.normal(0,1, size=n_mobile)

        speeds[mobile_indices]     = (alpha * speeds[mobile_indices]     + (1-alpha)* avg_speed                     + np.sqrt((1-alpha**2))*s_x)
        directions[mobile_indices] = (alpha * directions[mobile_indices] + (1-alpha)* avg_direction[mobile_indices] + np.sqrt((1-alpha**2))*d_x)

        pre_x = positions[mobile_indices, t-1, 0]
        pre_y = positions[mobile_indices, t-1, 1]

        new_x = np.round(pre_x + speeds[mobile_indices]* np.cos(np.deg2rad(directions[mobile_indices])) * delta_t ,2)
        new_y = np.round(pre_y + speeds[mobile_indices]* np.sin(np.deg2rad(directions[mobile_indices])) * delta_t ,2)
        
        limit_map = map_center * 2
        out_right = new_x > limit_map
        out_left  = new_x < 0
        out_top   = new_y > limit_map
        out_bot   = new_y < 0

        corner_upper_right = out_right & out_top        
        avg_direction[mobile_indices[corner_upper_right]] = 225
        new_x[corner_upper_right], new_y[corner_upper_right] = limit_map, limit_map

        corner_upper_left = out_left & out_top
        avg_direction[mobile_indices[corner_upper_left]] = 315
        new_x[corner_upper_left], new_y[corner_upper_left] = 0, limit_map

        corner_lower_right = out_right & out_bot
        avg_direction[mobile_indices[corner_lower_right]] = 135
        new_x[corner_lower_right], new_y[corner_lower_right] = limit_map, 0

        corner_lower_left = out_left & out_bot
        avg_direction[mobile_indices[corner_lower_left]] = 45
        new_x[corner_lower_left], new_y[corner_lower_left] = 0, 0

        edge_right = out_right & ~out_top & ~out_bot
        avg_direction[mobile_indices[edge_right]] = 180
        new_x[edge_right] = limit_map

        edge_left = out_left & ~out_top & ~out_bot
        avg_direction[mobile_indices[edge_left]] = 0 
        new_x[edge_left] = 0

        edge_top = out_top & ~out_right & ~out_left
        avg_direction[mobile_indices[edge_top]] = 270
        new_y[edge_top] = limit_map

        edge_bot = out_bot & ~out_right & ~out_left
        avg_direction[mobile_indices[edge_bot]] = 90
        new_y[edge_bot] = 0


        positions[mobile_indices, t, 0] = new_x
        positions[mobile_indices, t, 1] = new_y

    postions_3d = np.zeros((n_users, n_steps, 3))
    postions_3d[:,:,:2] = positions

    return torch.tensor(postions_3d,dtype=dtype,device=device)

if __name__ == "__main__":
    from Parameters import *


    from network_models import channel_RF_model as rf
    from network_models import channel_FSO_model  as fso
    positions = simulate_user_mobility(100, 100,3)
    print(positions)

else: 
    
    from network_models import channel_RF_model as rf
    from network_models import channel_FSO_model  as fso

def build_user_heatmap(user_pos_t, device= "cuda"):
    """
    Build user heatmap from their position at time step t 

    Args:
        user_pos_t ((num_users, t, 2))
    
    Returns:
        User heatmap at specified time step ((n_cells, n_cells))
    """
    xy = user_pos_t[:,:2]
    indices = (xy / map_cell_size).long()
    indices = torch.clamp(indices, min =0, max=n_cells-1) 
    cols = indices[:,0]
    rows = indices[:,1] 
    flat_indices = rows * n_cells + cols  
    heatmap_1d = torch.bincount(flat_indices, minlength=n_cells*n_cells).float()
    heatmap = heatmap_1d.view(n_cells, n_cells)
    max_val = heatmap.max()

    if max_val > 0 :
        heatmap = heatmap / max_val
        
    return heatmap


def build_observation_vector(n_uavs,uav_pos, user_pos_t, cell_clwc_t, alpha, beta, device="cuda"):
    """
    Build the observation input vector (a.k.a Observation Space)

    Args: 
        uav_pos  (( num_uav, 3)) : Position of each UAV in 3 dimensions torch
        user_pos_t : Position of users in a specific time step
        cell_clwc_t (( n_cells, n_cells)): cell clwc value
        alpha    (( num_users, num_uav))
        beta     (num_uav) 
    Returns:
        Observation space vector with shape torch.Tensor ((3,130))
    """

    obs_list = []
    normalized_uav_xy = uav_pos[:,:2] / map_maximum_xy_axis

    if (n_uavs==1):
        served_mask = (alpha[:,0] ==1 ) | (beta ==1)   # | is OR operator   
        # print(served_mask.shape)     
        served_users_xy = user_pos_t[served_mask]
        user_heatmap = build_user_heatmap(served_users_xy) 
        # other_uav_pos = torch.cat([normalized_uav_xy[:i], normalized_uav_xy[i+1:]])
        obs_vector  = torch.concatenate([normalized_uav_xy.flatten(), user_heatmap.flatten(), cell_clwc_t.flatten()])
        obs_list.append(obs_vector)

        obs_batch = torch.stack(obs_list, axis=0)
    else :
        for i in range(n_uavs):
            served_mask = (alpha[:, i] ==1 ) | (beta ==1)   # | is OR operator        
            # print(served_mask.shape)     

            served_users_xy = user_pos_t[served_mask]
            user_heatmap = build_user_heatmap(served_users_xy) 
            other_uav_pos = torch.cat([normalized_uav_xy[:i], normalized_uav_xy[i+1:]])
            obs_vector  = torch.concatenate([normalized_uav_xy[i],other_uav_pos.flatten(), user_heatmap.flatten(), cell_clwc_t.flatten()])
            obs_list.append(obs_vector)
        obs_batch = torch.stack(obs_list, axis=0)

    return obs_batch


def perform_user_association(n_uavs, n_users,uav_pos, user_pos_t, region_t, HAP_position, device ="cuda"):
    """
    Perform user association based on valid UAV range and capacity.

    Args:
        uav_pos  tensor ((num_uav, 3))          # 3 stands for x,y,z value in coordinate origin
        user_pos_t tensor ((num_users, num_step, 3))  # 3 stands for x,y,z value in coordinate origin
        region_t tensor ((area, area))
        HAP_position tensor ((1 , 3))           # 3 stands for x,y,z value in coordinate origin

    Returns:
        alpha: UE/UAV association matrix ((num_users, num_uav))
        beta : UE/HAP association tensor (num_users)
        RUAV : Total Rate per UAV       (num_uav)    
        CFSO : FSO Capacity per UAV     (num_uav)
    """

    with torch.no_grad():
        x_idx = uav_pos[:, 0].long().clamp(0, region_t.shape[1]-1)
        y_idx = uav_pos[:, 1].long().clamp(0, region_t.shape[0]-1)
        Mc = region_t[y_idx, x_idx]
        CFSO = fso.Ergodic_Capacity_Trapz(
            x_higher_vehicle=HAP_position[0], y_higher_vehicle=HAP_position[1], z_higher_vehicle=HAP_position[2],
            x_lower_vehicle=uav_pos[:,0], y_lower_vehicle=uav_pos[:,1], z_lower_vehicle=uav_pos[:,2],
            Mc=Mc,link='HAP-UAV'
        )

        CFSO_remaining = CFSO.clone()
        dists = torch.linalg.norm(user_pos_t[:,:2].unsqueeze(1) - uav_pos[:,:2],dim=2) #([n_users, n_uavs])
        is_user_in_uav_range = dists <= uav_radius_coverage
        all_uav_rates = rf.cal_R_FP_batch(n_users,ue_pos_t=user_pos_t, fp_pos= uav_pos, base_station='uav')
        hap_rates     = rf.cal_R_FP_batch(n_users,ue_pos_t=user_pos_t, fp_pos= HAP_position, base_station='hap')
        is_uav_rate_better_than_hap = all_uav_rates > hap_rates
        valid = is_user_in_uav_range & is_uav_rate_better_than_hap  #([n_user, n_uav])
        alpha = torch.zeros((n_users,n_uavs), dtype=torch.bool,device=device)
        beta  = torch.ones(n_users, dtype=torch.bool,device=device)
        RUAV =  torch.zeros(n_uavs, dtype=torch.float32,device=device)
        valid_rates = valid * all_uav_rates
        sorted_rates, sorted_uav = torch.sort(valid_rates,dim=1,descending=True)

        for user_idx in range(n_users):
            for i in range(n_uavs):
                rate = sorted_rates[user_idx,i].item() #return float instead of tensor with one element

                if rate <=0 :
                    break

                uav_idx = sorted_uav[user_idx, i]

                if CFSO_remaining[uav_idx].item() >=rate :
                    alpha[user_idx,uav_idx] =True
                    beta[user_idx] = False
                    RUAV[uav_idx] +=rate
                    CFSO_remaining[uav_idx] -=rate
                    break # Next user 


        return alpha, beta, RUAV, CFSO


def calculate_rewards(RUAV, CFSO, uav_pos, Rthres=0.3e9, w=0.3 , p=0.5, device ="cuda"):
    """
    Reward Function: 
        Calculate rewards based on user association results. This stage is fundemental 
        in RL because it is the only feedback for the agent. Thanks to it, out agent knows
        if the action taken was good or not.

    Args:
        RUAV: Total rate per UAV (tensor)
        CFSO: FSO Capacity per UAV (tensor)
        uav_pos: Position of each UAV in 3 dimensions tensor (( num_uav, 3))
        Rthres: Rate threshold
        w: Global reward weight 
        p: overlap penalty

    Returns:
        rewards: List of rewards for each UAV
    """

    with torch.no_grad():
        num_uav = CFSO.shape[0]
        if not isinstance(Rthres, torch.Tensor):
            Rthres = torch.tensor(Rthres, device=device)

        # UAV overlaps
        delta = uav_pos[:,:2].unsqueeze(1) - uav_pos[:,:2].unsqueeze(0)
        dists_uav = torch.linalg.norm(delta, dim =2)
        overlaps = (dists_uav < 2* uav_radius_coverage) & (~torch.eye(n=num_uav, device=device, dtype=torch.bool))
        nc = overlaps.sum(dim=1)

        # global reward 
        total_rate = torch.sum(RUAV)
        total_capacity = torch.sum(CFSO)
        thres = num_uav * Rthres
        sqrt_sum = torch.sqrt((total_rate * total_capacity/ thres**2))
        g_reward = sqrt_sum - (0.0 if torch.all(RUAV > Rthres) else 1.0)

        # local reward 
        sqrt_term = torch.sqrt((RUAV / Rthres) * (CFSO/Rthres))
        l_reward  = torch.where(RUAV > Rthres, sqrt_term -nc*p, sqrt_term - nc*p -1) 

        #total reward
        total_reward = w * g_reward + (1-w) * l_reward

        return total_reward.tolist()


def user_association_and_calculate_reward(n_uavs, n_users, uav_pos, user_pos_t, region_t, HAP_position ,device ="cuda"):
    """
    Perform user association, then calculate reward (combining perform_user_association and calculating rewards functions) 

    Args:
        uav_pos: UAV position (tensor)
        user_pos_t: user position at time step t (tensor)
        region_t: clwc map at time step t 
        HAP_position: HAP position (tensor)

    Returns:
        rewards : 
        alpha: UE/UAV association matrix ((num_users, num_uav))
        beta : UE/HAP association tensor (num_users)
        RUAV : Total Rate per UAV       (num_uav)
        CFSO : FSO Capacity per UAV (num_uav)    
    """

    alpha, beta, RUAV, CFSO = perform_user_association(n_uavs, n_users,uav_pos, user_pos_t, region_t,HAP_position,device=device)
    rewards = calculate_rewards(RUAV, CFSO,uav_pos,device=device)

    return rewards, alpha, beta, RUAV, CFSO