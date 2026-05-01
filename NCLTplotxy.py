import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
from mpl_toolkits.axes_grid1.inset_locator import inset_axes, mark_inset


plt.rcParams['font.sans-serif']=['SimHei'] #用来正常显示中文标签


plt.rcParams['axes.unicode_minus']=False #用来正常显示负号


# 读取CSV文件（请替换为实际文件路径）
df = pd.read_csv('12345.csv').head(450)  # 直接加载时截取  # 修改为你的CSV文件名

# 创建图形
fig, ax = plt.subplots(figsize=(6,6))
df = df.head(450)



# 绘制GT轨迹
ax.plot(df['GTX'], df['GTY'], 'r', label='Ground Truth', linewidth=2)

# 绘制DP轨迹
ax.plot(df['DPX'], df['DPY'], 'g-.', label='DP-KalmanNet', linewidth=2)


# 绘制KF轨迹
ax.plot(df['KFX'], df['KFY'], 'm-.', label='KF', linewidth=2)

# 绘制KalmanNet轨迹
ax.plot(df['KNX'], df['KNY'], 'y-.', label='KalmanNet', linewidth=2)


# 绘制Z轨迹Measurement
ax.scatter(df['ZX'], df['ZY'], c='b', s=2, linewidth=1, label='Measurement')

# 绘制GT轨迹起点
ax.scatter(df['GTX'][0], df['GTY'][0], s=98, label='Start', marker='d',facecolor='none', edgecolor='g')


# 添加图例和标签
ax.legend(fontsize=12)
ax.set_title('Trajectory Comparison', fontsize=16, pad=20)  # 增大标题字号和间距
# 修改坐标轴标签
ax.set_xlabel('X[m]', fontsize=14, fontfamily='Arial')
ax.set_ylabel('Y[m]', fontsize=14, fontfamily='Arial')
ax.grid(True, linestyle='--', alpha=0.7)


# 修改图例（包含多属性设置）
legend = ax.legend(
    fontsize=12,                  # 增大字号
    # title='Legend',               # 添加图例标题（可选）
    title_fontsize=15,            # 图例标题字号
    framealpha=1,                 # 去除透明
    fancybox=True,                # 圆角边框
    shadow=True,                  # 添加阴影
    edgecolor='black',            # 边框颜色
    facecolor='white'             # 背景色
)

# # 创建插入图(局部放大图)
# # 选择要放大的区域范围 (根据你的数据调整这些值)
# x1, x2 = min(df['GTX']), max(df['GTX'])  # 默认使用整个X范围
# y1, y2 = min(df['GTY']), max(df['GTY'])  # 默认使用整个Y范围

# 选择一个有代表性的区域进行放大 (这里示例选择中间部分)
# zoom_x1, zoom_x2 = np.percentile(df['GTX'], [45, 53])
# zoom_y1, zoom_y2 = np.percentile(df['GTY'], [27, 31])
# zoom_x1, zoom_x2 = -17200, -16800
# zoom_y1, zoom_y2 = np.percentile(df['GTY'], [50, 65])

# zoom_x1, zoom_x2 = -18200, -17700
# zoom_y1, zoom_y2 = 16000,16300


# # 创建插入图
# axins = inset_axes(ax, width="80%", height="60%", loc='upper left',
#                    bbox_to_anchor=(0.1, 0.35, 0.6, 0.5),
#                    bbox_transform=ax.transAxes)

# # 在插入图中绘制相同的轨迹
# axins.plot(df['DPX'], df['DPY'], 'g-.', linewidth=1.5)
# axins.plot(df['GTX'], df['GTY'], 'r', linewidth=1.5)
# axins.plot(df['KNX'], df['KNY'], 'y-.', linewidth=1.5)
# axins.plot(df['KFX'], df['KFY'], 'm-.', linewidth=1.5)
# axins.scatter(df['ZX'], df['ZY'], c='b', s=1, linewidth=0.5)

# # 设置插入图的显示范围
# axins.set_xlim(zoom_x1, zoom_x2)
# axins.set_ylim(zoom_y1, zoom_y2)

# # 添加插入图的网格
# axins.grid(True, linestyle='--', alpha=0.5)

# # 在主图和插入图之间添加连接线
# mark_inset(ax, axins, loc1=3, loc2=4,fc="none", ec="0.5")

plt.tight_layout(pad=3, w_pad=5, h_pad=3)  # 增加水平间距
plt.show()
# 自动调整布局
output_filename = './Figure/0625NCLT_trajectory_comparison.png'
plt.savefig(output_filename, dpi=800, bbox_inches='tight')
print(f"轨迹图已保存为: {output_filename}")

# 计算RMSE的函数和剩余代码保持不变...

def calculate_rmse(true_x, true_y, est_x, est_y):
    return np.sqrt(np.mean((true_x - est_x)**2 + (true_y - est_y)**2))
import numpy as np

def calculate_errors(true_x, true_y, est_x, est_y):
    """
    计算预测值与真值之间的误差统计量
    
    参数:
        true_x, true_y: 真实坐标值 (数组)
        est_x, est_y: 估计坐标值 (数组)
    
    返回:
        rmse: 均方根误差 (标量)
        error_var_x: x方向误差的方差 (标量)
        error_var_y: y方向误差的方差 (标量)
        error_cov: 位置误差的协方差 (标量)
    """
    # 计算x和y方向的误差
    error_x = true_x - est_x
    error_y = true_y - est_y
    
    # 计算位置误差向量 (欧氏距离)
    position_errors = np.sqrt(error_x**2 + error_y**2)
    
    # 计算MSE
    mse = (np.mean(position_errors**2))
    
    # 计算x方向误差的方差
    error_var_x = np.var(error_x)
    
    # 计算y方向误差的方差
    error_var_y = np.var(error_y)
    
    # 计算位置误差的方差
    position_error_var = (np.var(position_errors)) # 协方差矩阵的非对角线元素
    

    return mse, error_var_x, error_var_y, position_error_var
# 计算各轨迹的RMSE
dp_rmse = calculate_rmse(df['GTX'], df['GTY'], df['DPX'], df['DPY'])
kn_rmse = calculate_rmse(df['GTX'], df['GTY'], df['KNX'], df['KNY'])
KF_rmse = calculate_rmse(df['GTX'], df['GTY'], df['KFX'], df['KFY'])
meas_rmse = calculate_rmse(df['GTX'], df['GTY'], df['ZX'], df['ZY'])
[dp_mse, dp_error_var_x, dp_error_var_y, dp_position_error_var]=calculate_errors(df['GTX'], df['GTY'], df['DPX'], df['DPY']);
[kn_mse, kn_error_var_x, kn_error_var_y, kn_position_error_var]=calculate_errors(df['GTX'], df['GTY'], df['KNX'], df['KNY']);
[KF_mse, KF_error_var_x, KF_error_var_y, KF_position_error_var]=calculate_errors(df['GTX'], df['GTY'], df['KFX'], df['KFY']);
[meas_mse, meas_error_var_x, meas_error_var_y, meas_position_error_var]=calculate_errors(df['GTX'], df['GTY'], df['ZX'], df['ZY']);


# 创建结果DataFrame
rmse_results = pd.DataFrame({
    'Method': ['DP-KalmanNet', 'KF', 'KalmanNet', 'Measurement'],#['DP-KalmanNet', 'KalmanNet', 'KF', 'Measurement']
    'RMSE': [dp_rmse, KF_rmse, kn_rmse, meas_rmse],#[dp_rmse, kn_rmse, kf_rmse, meas_rmse],
    'MSE':  [dp_mse, KF_mse, kn_mse, meas_mse],
    'Position Error Var': [dp_position_error_var, KF_position_error_var, kn_position_error_var, meas_position_error_var],
    'Color': ['green', 'gold', 'blue', 'magenta']#['green', 'gold', 'magenta', 'blue']
})

print(rmse_results)

# plt.figure(figsize=(10, 6))
# bars = plt.bar(rmse_results['Method'], rmse_results['RMSE'], 
#               color=rmse_results['Color'], alpha=0.7)

# # 添加数值标签
# for bar in bars:
#     height = bar.get_height()
#     plt.text(bar.get_x() + bar.get_width()/2., height,
#              f'{height:.2f}', ha='center', va='bottom')

# plt.title('RMSE Comparison with Ground Truth', fontsize=14)
# plt.ylabel('RMSE Value', fontsize=12)
# plt.xticks(rotation=15)
# plt.grid(True, axis='y', linestyle='--', alpha=0.7)
# plt.tight_layout()
# plt.savefig('./Figure/rmse_comparison.png', dpi=300)
# plt.show()