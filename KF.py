import torch
from torch.utils.data import DataLoader
from Filters.Linear_KF import KalmanFilter # 替换为你的文件路径
from DataSet import NCLTDataset
from DataSet import SimpleLinearDataset # 替换为你的数据集路径
import matplotlib.pyplot as plt
import pandas as pd
import torch.nn as nn
import numpy as np

import math

def test_kalman_filter(test_loader, m, n, F, H, Q, R, T):
    # ==================== 配置参数 ====================




    # ==================== 初始化 ====================
    # 创建卡尔曼滤波器实例
    kf = KalmanFilter(F=F, m=m, Q=Q, H=H, n=n, R=R, T=T, T_test=T, device=device)
    

    
    # ==================== 测试循环 ====================
    all_estimates = []
    all_true_states = []
    all_observations = []
    for i, (X, y) in enumerate(test_loader):
        # 准备数据 [batch_size, n, T]
        obs=X.transpose(1, 2).to('cuda')
        true = y.transpose(1, 2).to(device)

        observations=obs[:, [0,2,1,3], :]
        true_states=true[:, [0,2,1,3], :]#x,vx,y,dy

        # 初始化滤波器状态（使用第一个观测值作为初始估计）
        m1x_0 = observations[:, :, 0].unsqueeze(-1)  # [batch, m, 1]
        m2x_0 = torch.eye(m, device=device).expand(batch_size, -1, -1) * 0.1
        
        kf.Init_batched_sequence(m1x_0, m2x_0)
        
        # 运行卡尔曼滤波
        
        kf.GenerateBatch(observations)  # [batch, m, T]
        estimated_states= kf.x
        # 保存结果
        all_estimates.append(estimated_states.cpu())
        all_observations.append(observations.cpu())
        all_true_states.append(true_states.cpu())
        if i == 0:  # 只打印前 1 个 batch
                break
    
    # ==================== 结果评估 ====================
    estimates = torch.cat(all_estimates, dim=0)  # [total_samples, m, T]
    true_values = torch.cat(all_true_states, dim=0)
    obs_values = torch.cat(all_observations, dim=0)


    return estimates, true_values, obs_values
    


    
def save_kf_estimates(estimates, save_path):
    """
    保存KF估计值到CSV文件
    参数:
        estimates: 形状为 [batch_size, 2, T] 的张量,#x,vx,y,dy
        save_path: 保存路径 (如 "/path/to/estimates.csv")
    """
    # 转换维度 [batch, dim, timesteps] -> [timesteps, dim]
    estimates_np = estimates.squeeze(0).T.numpy()  # 假设batch_size=1
    
    # 创建DataFrame
    df = pd.DataFrame(estimates_np, columns=['x_estimate', 'dx_estimate', 'y_estimate', 'dy_estimate'])
    df.index.name = 'timestep'
    
    # 保存文件
    df.to_csv(save_path)
    print(f"估计值已保存至 {save_path}")


def plot_results(estimated, true, obs):
    """ 绘制真实状态与估计状态的对比图 """
    plt.figure(figsize=(6, 6))

    plt.subplot(1, 1, 1)

    plt.plot(true[0][start:n], true[2][start:n], 'r-', linewidth=1.5, label='truth')
    plt.plot(estimated[0][start:n], estimated[2][start:n], 'g--', linewidth=1.2, label='pred')
    #plt.scatter(pred_x[0:500], pred_y[start:500], c='g', marker='x', s=1, linewidth=1, label='量测轨迹')
    plt.scatter(obs[0][start:n], obs[2][start:n], c='b', s=1, linewidth=1, label='obs')
    plt.xlabel('X position', fontsize=12)
    plt.ylabel('Y position', fontsize=12)
    plt.title('轨迹', fontsize=14)
    plt.legend(fontsize=10)
    plt.grid(True, linestyle='--', alpha=0.6)



    # for dim in range(estimated.shape[0]):
    #     plt.subplot(2, 2, dim+1)
    #     plt.plot(true[dim], 'r-', label=f'True state dim{dim+1}')
    #     plt.plot(estimated[dim], 'b--', label=f'Estimated dim{dim+1}')
    #     plt.legend()
        
    #     plt.title(f"Dimension {dim+1} Comparison")
    plt.tight_layout()
    plt.show()

if __name__ == "__main__":
    
    criterion  = nn.MSELoss(reduction='mean')
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # ====================加载测试数据集====================  
    batch_size=1
    # r2_str='0*0625'
    # r2=0.0625
    test_dataset = NCLTDataset(root_dir='./Data/NCLT', split='test')
    test_dataloader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False, pin_memory=True,drop_last=True)
    # ======================定义模型====================  
    x_dim=4
    y_dim=4
    theta = 10 * 2 * math.pi/360
    
    dt = 1.
    F = torch.tensor([[1., dt],
                      [0., 1.],
                      ])
    
    H = torch.tensor([[1., 0. ],
                      [0., 1.]])
    x_dim = 4
    y_dim = 4

    q2_dB = 0
    r2_dB = 0
    q2 = torch.tensor(10**(q2_dB/10))
    r2 = torch.tensor(10**(r2_dB/10))
    cov_q = q2 * torch.tensor([[1/4*dt**4, 1/2*dt**3],
                               [1/2*dt**3, dt**2]
                               ])
    cov_r = r2 * torch.eye(y_dim)

    F     = torch.kron(torch.eye(2),F).to('cuda')
    H     = torch.kron(torch.eye(2),H).to('cuda')
    cov_q = torch.kron(torch.eye(2),cov_q)

    T = 100  # 序列长度（根据实际数据调整）
    start=0
    n=400
    # =============定义卡尔曼滤波器参数 (示例为2D状态+2D观测)====================
    [estimates, true_values, obs_values]=test_kalman_filter(test_dataloader, m=x_dim, n=y_dim, F=F, H=H, Q=cov_q, R=cov_r, T=T )
    
    # ==================== 保存结果 ======================
    # combined = np.column_stack((estimates, true_values, obs_values))
    # np.savetxt('KF_combined_data.csv', combined, delimiter=',', fmt='%f')
    save_kf_estimates(estimates,f'./KF_out.csv')
    save_kf_estimates(true_values,f'./KF_true_values.csv')
    save_kf_estimates(obs_values,f'./KF_obs_values.csv')
    
    # ==================== 计算RMSE ======================
    rmse = torch.sqrt(torch.mean((estimates - true_values)**2))
    pred_RMSE = torch.sqrt(criterion(estimates,true_values))
    obs_RMSE = torch.sqrt(criterion(obs_values,true_values))
    print(f"Average RMSE across all timesteps: {rmse.mean():.4f}")
    print('pred_RMSE is :', pred_RMSE)
    print('obs_RMSE is :', obs_RMSE)

    # ===================== 可视化 =======================
    for dim in range(estimates.shape[0]):
        plot_results(estimates[dim], true_values[dim], obs_values[dim])  # 可视化第一个样本

