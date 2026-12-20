# from network_models.Parameters import *
import torch
import torch.nn.functional as F

if  __name__ == "__main__":
    from Parameters import * 
else:
    from network_models.Parameters import *


def torch_get_full_cloud(clwc_range=[0.5, 7.5], device="cuda"):
    # 1. Tạo ma trận ngẫu nhiên siêu nhỏ: 6 ô dọc x 8 ô ngang
    small_noise = torch.rand((1, 1, 6, 8), device=device)
    
    # 2. Phóng to lên (1600x6400) bằng bicubic -> Mây tự mượt, không bị lốm đốm
    cloud = F.interpolate(small_noise, size=(1600, 6400), mode='bicubic', align_corners=False)
    
    # 3. Mũ 2 để đè các vùng mây mờ xuống -> Tạo thung lũng trời quang rộng lớn
    cloud = cloud ** 2
    
    # 4. Đưa về thang giá trị [0.5 -> 7.5]
    cloud_map = clwc_range[0] + cloud * (clwc_range[1] - clwc_range[0])
    cloud_map = torch.clamp(cloud_map, min=clwc_range[0], max=clwc_range[1])

    return cloud_map    

def get_cloudmap_t(t, cloud_map,device="cuda"):
    """
    Get cloud map at time step t in the coordinate origin (1600, 1600)

    Args:
        t (int) : time step 
        concentrated_cloud_map (area): the cloud map which is stack by a number of its copy

    Returns:
        region_t ((area, area)): cloud map at time step t 
        cell_clwc_t ((n_cells, n_cells)): clwc value calculated in cells  
    """
    shift = int(4 * t)
    region_t = cloud_map[0,0,:,shift:shift+map_maximum_xy_axis]
    region_t_4D = region_t.unsqueeze(0).unsqueeze(0)

    cell_clwcl_t = F.avg_pool2d(
        region_t_4D,
        kernel_size=map_cell_size,
        stride=map_cell_size)
    
    cell_clwcl_t = cell_clwcl_t.squeeze() / 7.5

    return region_t, cell_clwcl_t


def plot_cloud_map(cloud_map, x_max=6400, y_max=1600, cmap="gray_r", save_path=None):
    data = cloud_map.detach().float().cpu().squeeze().numpy()

    fig, ax = plt.subplots(figsize=(9, 2.8), dpi=150)
    im = ax.imshow(
        data,
        cmap=cmap,
        origin="lower",
        extent=[0, x_max, 0, y_max],
        aspect="auto",
        vmin=0.5,
        vmax=7.5,
    )

    ax.set_xlabel("x (m)")
    ax.set_ylabel("y (m)")
    ax.set_yticks([0, 400, 800 ,1200, 1600])
    ax.set_title("Cloud Map (CLWC)")

    cbar = fig.colorbar(im, ax=ax, fraction=0.025, pad=0.02)
    cbar.set_label("CLWC")
    cbar.set_ticks([1, 3, 5, 7])

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, bbox_inches="tight")
    plt.show()


if __name__ == "__main__":

    import matplotlib.pyplot as plt 
    device = "cuda" if torch.cuda.is_available() else "cpu"
    cloud_map = torch_get_full_cloud(clwc_range=[0.5, 7.5], device=device)
    plot_cloud_map(cloud_map, save_path=r"E:\NCKH\Mobility_Aware_AGIN\Mobility_Aware_for_AGIN\assets\cloud_map")
