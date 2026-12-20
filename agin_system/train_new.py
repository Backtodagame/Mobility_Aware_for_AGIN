import os
import time
import random
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from tqdm import trange

from model.UAV import DQN, move_uav
from network_models.Parameters import *
from network_models.cloud_model import torch_get_full_cloud, get_cloudmap_t
from network_models.user_model import (
    simulate_user_mobility,
    user_association_and_calculate_reward,
    build_observation_vector,
)

# ==========================================
# CẤU HÌNH CHUNG (ĐỒNG BỘ 100% SIÊU THAM SỐ)
# ==========================================
ALGO = "dueling"        # Chỉ đổi: "vanilla" hoặc "dueling"
USE_DOUBLE_DQN = False  # False: chỉ khác kiến trúc mạng (DQN vs DuelingDQN)
                        # True : bật thêm Double DQN cho cả 2 hoặc chỉ khi cần ablation
SEED = 42

n_uavs = 3
n_users = 200
action_size = 5         # 4: hover (đứng yên)
STEP = 20

n_episodes = 500
n_steps = 300
batch_size = 64
gamma = 0.99
tau = 0.005             # Dùng chung soft update cho cả 2 mô hình
learning_rate = 5e-4    # Dùng chung learning rate cho cả 2 mô hình

epsilon_start = 1.0
epsilon_min = 0.05
explore_fraction = 0.70
epsilon_decay = (epsilon_start - epsilon_min) / (n_episodes * n_steps * explore_fraction)

# Curriculum phạt năng lượng nhẹ sau giai đoạn khám phá (dùng chung)
USE_ENERGY_PENALTY = True
ENERGY_WARMUP_EP = 150
LAM_E = 0.03

SAVE_EVERY = 100
run_tag = f"{ALGO}_double" if USE_DOUBLE_DQN else ALGO
SAVE_DIR = f"/kaggle/working/save_models_{run_tag}"
os.makedirs(SAVE_DIR, exist_ok=True)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ==========================================
# 1. CỐ ĐỊNH SEED
# ==========================================
def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# ==========================================
# 2. MẠNG DUELING Q-NETWORK
# ==========================================
class DuelingDQN(nn.Module):
    def __init__(self, n_observations, n_actions):
        super().__init__()
        self.feature = nn.Sequential(
            nn.Linear(n_observations, 256),
            nn.ReLU(),
            nn.Linear(256, 128),
            nn.ReLU(),
        )
        self.value_stream = nn.Sequential(
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, 1),
        )
        self.adv_stream = nn.Sequential(
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, n_actions),
        )

    def forward(self, x):
        feat = self.feature(x)
        val = self.value_stream(feat)
        adv = self.adv_stream(feat)
        return val + adv - adv.mean(dim=-1, keepdim=True)


# ==========================================
# 3. FAST RING BUFFER (O(1) SAMPLING)
# ==========================================
class FastReplayBuffer:
    def __init__(self, capacity, obs_dim, device):
        self.capacity = capacity
        self.device = device
        self.ptr = 0
        self.size = 0

        self.states = torch.zeros((capacity, obs_dim), dtype=torch.float32)
        self.next_states = torch.zeros((capacity, obs_dim), dtype=torch.float32)
        self.actions = torch.zeros(capacity, dtype=torch.long)
        self.rewards = torch.zeros(capacity, dtype=torch.float32)
        self.dones = torch.zeros(capacity, dtype=torch.float32)

    def push(self, s, a, r, ns, done):
        idx = self.ptr
        self.states[idx].copy_(s.detach().cpu())
        self.next_states[idx].copy_(ns.detach().cpu())
        self.actions[idx] = int(a)
        self.rewards[idx] = float(r)
        self.dones[idx] = float(done)

        self.ptr = (self.ptr + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)

    def sample(self, batch_size):
        idxs = torch.randint(0, self.size, (batch_size,))
        return (
            self.states[idxs].to(self.device),
            self.actions[idxs].to(self.device),
            self.rewards[idxs].to(self.device),
            self.next_states[idxs].to(self.device),
            self.dones[idxs].to(self.device),
        )

    def __len__(self):
        return self.size


# ==========================================
# 4. HÀM TRAIN CHUNG (CHỈ KHÁC MÔ HÌNH)
# ==========================================
def build_q_net(algo, obs_dim, act_dim, device):
    if algo == "dueling":
        return DuelingDQN(obs_dim, act_dim).to(device)
    elif algo == "vanilla":
        return DQN(obs_dim, act_dim).to(device)
    else:
        raise ValueError(f"ALGO không hợp lệ: {algo}")


def train_uav(algo=ALGO, use_double=USE_DOUBLE_DQN, seed=SEED):
    set_seed(seed)
    print(
        f"=== TRAIN | ALGO: {algo.upper()} | DOUBLE: {use_double} | "
        f"LR: {learning_rate} | TAU: {tau} | EP: {n_episodes} | DEVICE: {device} ==="
    )

    total_cells = (map_maximum_xy_axis // map_cell_size) ** 2
    obs_dim = 2 * n_uavs + total_cells * 2

    Q_nets = [build_q_net(algo, obs_dim, action_size, device) for _ in range(n_uavs)]
    target_Q_nets = [build_q_net(algo, obs_dim, action_size, device) for _ in range(n_uavs)]
    for i in range(n_uavs):
        target_Q_nets[i].load_state_dict(Q_nets[i].state_dict())
        for p in target_Q_nets[i].parameters():
            p.requires_grad = False

    # Dùng chung optimizer và siêu tham số cho cả 2 mô hình
    optimizers = [
        optim.AdamW(Q_nets[i].parameters(), lr=learning_rate, amsgrad=True)
        for i in range(n_uavs)
    ]
    replay_buffers = [
        FastReplayBuffer(capacity=200_000, obs_dim=obs_dim, device=device)
        for _ in range(n_uavs)
    ]
    hap_pos = torch.tensor(
        [map_maximum_xy_axis / 2, map_maximum_xy_axis / 2, hap_z],
        dtype=torch.float32,
        device=device,
    )

    total_step = 0
    episode_returns = []
    episode_rates = []
    episode_move_pct = []
    episode_times = []

    for episode in trange(n_episodes):
        t_ep = time.perf_counter()
        cloud_map = torch_get_full_cloud()
        user_pos = simulate_user_mobility(n_users, n_steps, n_uavs, ratio_mobile=random.random())
        uav_pos = torch.randint(0, map_maximum_xy_axis, (n_uavs, 3), dtype=torch.float32, device=device)
        uav_pos[:, 2] = uav_z

        region_0, cell_clwc_0 = get_cloudmap_t(0, cloud_map)
        user_pos_0 = user_pos[:, 0, :]
        _, alpha0, beta0, RUAV_prev, _ = user_association_and_calculate_reward(
            n_uavs, n_users, uav_pos, user_pos_0, region_0, hap_pos, device
        )
        obs_vec = build_observation_vector(n_uavs, uav_pos, user_pos_0, cell_clwc_0, alpha0, beta0)

        total_rewards = np.zeros(n_uavs, dtype=np.float32)
        total_loss = np.zeros(n_uavs, dtype=np.float32)
        loss_counts = np.zeros(n_uavs, dtype=np.float32)
        step_total_rates = []
        move_steps = 0

        eff_lam_E = LAM_E if (USE_ENERGY_PENALTY and episode >= ENERGY_WARMUP_EP) else 0.0

        for t in range(n_steps):
            total_step += 1
            epsilon = max(epsilon_min, epsilon_start - total_step * epsilon_decay)

            actions = []
            for i in range(n_uavs):
                if random.random() < epsilon:
                    actions.append(random.randint(0, action_size - 1))
                else:
                    with torch.no_grad():
                        s_in = obs_vec[i].unsqueeze(0)
                        actions.append(int(Q_nets[i](s_in).argmax(dim=1).item()))

            move_steps += sum(1 for a in actions if a != 4)

            uav_pos = move_uav(uav_pos, actions, STEP)
            next_t = min(t + 1, n_steps - 1)
            next_region_t, next_cell_clwc_t = get_cloudmap_t(next_t, cloud_map)
            next_user_pos_t = user_pos[:, next_t, :]

            rewards, alpha, beta, RUAV_curr, _ = user_association_and_calculate_reward(
                n_uavs, n_users, uav_pos, next_user_pos_t, next_region_t, hap_pos, device
            )
            rewards = [float(r) for r in rewards]

            # Phạt năng lượng nhẹ sau giai đoạn warmup
            if eff_lam_E > 0.0:
                delta_r = (RUAV_curr.sum().item() - RUAV_prev.sum().item()) / 1e9
                for i in range(n_uavs):
                    if actions[i] != 4:
                        rewards[i] -= eff_lam_E * (1.0 if delta_r <= 0.01 else 0.2)

            next_obs_vec = build_observation_vector(
                n_uavs, uav_pos, next_user_pos_t, next_cell_clwc_t, alpha, beta
            )

            done = 1.0 if t == n_steps - 1 else 0.0
            for i in range(n_uavs):
                replay_buffers[i].push(obs_vec[i], actions[i], rewards[i], next_obs_vec[i], done)
                total_rewards[i] += rewards[i]

            step_total_rates.append(float(RUAV_curr.sum().item()))

            # Huấn luyện từng UAV (dùng chung toàn bộ quy trình cập nhật)
            for i in range(n_uavs):
                if len(replay_buffers[i]) >= batch_size:
                    states, actions_b, rewards_b, next_states, dones_b = replay_buffers[i].sample(batch_size)

                    with torch.no_grad():
                        if use_double:
                            next_actions = Q_nets[i](next_states).argmax(dim=1, keepdim=True)
                            max_next_q = target_Q_nets[i](next_states).gather(1, next_actions).squeeze(1)
                        else:
                            max_next_q = target_Q_nets[i](next_states).max(dim=1).values
                        y = (rewards_b + (1.0 - dones_b) * gamma * max_next_q).unsqueeze(1)

                    q_vals = Q_nets[i](states).gather(1, actions_b.unsqueeze(1))
                    loss = nn.SmoothL1Loss()(q_vals, y)

                    optimizers[i].zero_grad()
                    loss.backward()
                    torch.nn.utils.clip_grad_value_(Q_nets[i].parameters(), clip_value=1.0)
                    optimizers[i].step()

                    total_loss[i] += loss.item()
                    loss_counts[i] += 1.0

                    # Soft update dùng chung cho cả 2 mô hình
                    for tp, p in zip(target_Q_nets[i].parameters(), Q_nets[i].parameters()):
                        tp.data.copy_(tau * p.data + (1.0 - tau) * tp.data)

            obs_vec = next_obs_vec
            RUAV_prev = RUAV_curr

        ep_time = time.perf_counter() - t_ep
        episode_returns.append(total_rewards.copy())
        episode_rates.append(float(np.mean(step_total_rates)))
        episode_move_pct.append(100.0 * move_steps / (n_steps * n_uavs))
        episode_times.append(ep_time)

        if (episode + 1) % 50 == 0 or episode == 0:
            avg_r50 = np.mean(np.array(episode_returns[-50:]))
            avg_rate50 = np.mean(episode_rates[-50:])
            avg_mv50 = np.mean(episode_move_pct[-50:])
            avg_loss = float(np.mean(total_loss / (loss_counts + 1e-9)))
            print(
                f"Ep {episode+1:4d}/{n_episodes} | eps: {epsilon:.3f} | "
                f"AvgR(50): {avg_r50:7.2f} | Rate: {avg_rate50/1e9:.3f} | "
                f"Move: {avg_mv50:5.1f}% | Loss: {avg_loss:.4f} | Time: {ep_time:.2f}s"
            )

        if (episode + 1) % SAVE_EVERY == 0 or (episode + 1) == n_episodes:
            for i in range(n_uavs):
                torch.save(
                    Q_nets[i].state_dict(),
                    os.path.join(SAVE_DIR, f"q_net_uav{i}_ep{episode + 1}.pt"),
                )
            np.save(os.path.join(SAVE_DIR, "episode_returns.npy"), np.array(episode_returns))
            np.save(os.path.join(SAVE_DIR, "episode_rates.npy"), np.array(episode_rates))
            np.save(os.path.join(SAVE_DIR, "episode_move_pct.npy"), np.array(episode_move_pct))
            print(f"--> Saved checkpoint & logs at ep {episode + 1} to {SAVE_DIR}")

    print(f"\n=== HOÀN TẤT {run_tag.upper()} ({n_episodes} ep) ===")
    print(f"TB 50 ep cuối | Reward: {np.mean(episode_returns[-50:]):.2f} | "
          f"Move: {np.mean(episode_move_pct[-50:]):.2f}% | "
          f"Time/ep: {np.mean(episode_times[-50:]):.2f}s")
    return episode_returns, episode_rates, episode_move_pct


if __name__ == "__main__":
    train_uav(algo=ALGO, use_double=USE_DOUBLE_DQN, seed=SEED)