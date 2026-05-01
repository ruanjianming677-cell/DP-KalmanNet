# 在文件开头添加time模块
import time
import torch
import torch.nn as nn
import torch.nn.functional as func
import math
import torch.optim as optim
from torch.utils.data import DataLoader
import torch.nn.init as init
import numpy as np
from DataSet import CVCTdata
from DataSet import NCLTDataset
import pandas as pd
import matplotlib.pyplot as plt

device_My = torch.device("cuda" if torch.cuda.is_available() else "cpu")
class LinearKalmanNetNN(torch.nn.Module):
    ###################
    ### Constructor ###
    ###################
    def __init__(self, batch_size, state_dim, measurement_dim,H,input_size, GRU_hidden_size ,FC_hidden_size,batch_len, num_layers = 2):
        super().__init__()
        # linear
        self.batch_size = batch_size
        self.state_dim = state_dim
        self.measurement_dim = measurement_dim
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.H = H.reshape((1, self.measurement_dim, self.state_dim)).repeat(self.batch_size, 1, 1) # [batch_size, measurement_dim, measurement_dim]

        ######################################
        self.GRU_hidden_size = GRU_hidden_size
        self.FC_hidden_size = FC_hidden_size
        self.num_layers = num_layers
        self.input_size = input_size
        self.last_out = 16  
        self.depth_mc = 10
        self.batch_len = batch_size
        self.Subnet1_CNN  = nn.Conv2d(in_channels=1,out_channels=1,kernel_size=(6,3))
        self.Subnet1_CNN2 = nn.Conv2d(in_channels=1,out_channels=1,kernel_size=(3,3))
        self.Subnet1_Gru = nn.GRU(input_size= input_size, hidden_size=self.GRU_hidden_size,batch_first=True,num_layers=num_layers,bidirectional=False)
        ######################################
        self.MLP = nn.Sequential(
            nn.Tanh(),
            nn.Linear(17*28,48),
            nn.ReLU(),
            nn.Linear(48,24),
            nn.ReLU(),
            nn.Linear(24,16),
        )

    def NNBuild(self):
        self.InitSystemDynamics(self.state_dim, self.measurement_dim)
        self.InitKGainNet()
    
    def InitSystemDynamics(self, m, n):
        # Set State Evolution Function
        
        self.m = m

        # Set Observation Function
        
        self.n = n

    ######################################
    ### Initialize Kalman Gain Network ###
    ######################################
    def InitKGainNet(self):
        in_mult_KNet = 5
        out_mult_KNet = 40

        self.seq_len_input = 1 # KNet calculates time-step by time-step
        # self.batch_size = 1  Batch size

        self.prior_Q =torch.eye(self.m).to(self.device)
        self.prior_Sigma = torch.zeros((self.m, self.m)).to(self.device)
        self.prior_S =torch.eye(self.n).to(self.device)

        # GRU to track Q
        self.d_input_Q = self.m * in_mult_KNet # 15
        self.d_hidden_Q = self.m ** 2 # 9
        self.GRU_Q = nn.GRU(self.d_input_Q, self.d_hidden_Q).to(self.device)

        # GRU to track Sigma
        self.d_input_Sigma = self.d_hidden_Q + self.m * in_mult_KNet # 9+3*5=24
        self.d_hidden_Sigma = self.m ** 2 # 9
        self.GRU_Sigma = nn.GRU(self.d_input_Sigma, self.d_hidden_Sigma).to(self.device)

        # GRU to track S
        self.d_input_S = self.n ** 2 + 2 * self.n * in_mult_KNet # 9 + 2*3 *5=39
        self.d_hidden_S = self.n ** 2 # 9
        self.GRU_S = nn.GRU(self.d_input_S, self.d_hidden_S).to(self.device)

        # Fully connected 1
        self.d_input_FC1 = self.d_hidden_Sigma # 9
        self.d_output_FC1 = self.n ** 2 # 9
        self.FC1 = nn.Sequential(
                nn.Linear(self.d_input_FC1, self.d_output_FC1),
                nn.ReLU()).to(self.device)
        
        # Fully connected 2
        self.d_input_FC2 = self.d_hidden_S + self.d_hidden_Sigma # 9+9=18
        self.d_output_FC2 = self.n * self.m # 9
        self.d_hidden_FC2 = self.d_input_FC2 * out_mult_KNet # 18 * 40 
        self.FC2 = nn.Sequential(
                nn.Linear(self.d_input_FC2, self.d_hidden_FC2),
                nn.ReLU(),
                nn.Linear(self.d_hidden_FC2, self.d_output_FC2)).to(self.device)
        
        # Fully connected 3
        self.d_input_FC3 = self.d_hidden_S + self.d_output_FC2
        self.d_output_FC3 = self.m ** 2
        self.FC3 = nn.Sequential(
                nn.Linear(self.d_input_FC3, self.d_output_FC3),
                nn.ReLU()).to(self.device)

        # Fully connected 4
        self.d_input_FC4 = self.d_hidden_Sigma + self.d_output_FC3
        self.d_output_FC4 = self.d_hidden_Sigma
        self.FC4 = nn.Sequential(
                nn.Linear(self.d_input_FC4, self.d_output_FC4),
                nn.ReLU()).to(self.device)
        
        # Fully connected 5
        self.d_input_FC5 = self.m
        self.d_output_FC5 = self.m * in_mult_KNet
        self.FC5 = nn.Sequential(
                nn.Linear(self.d_input_FC5, self.d_output_FC5),
                nn.ReLU()).to(self.device)

        # Fully connected 6
        self.d_input_FC6 = self.m
        self.d_output_FC6 = self.m * in_mult_KNet
        self.FC6 = nn.Sequential(
                nn.Linear(self.d_input_FC6, self.d_output_FC6),
                nn.ReLU()).to(self.device)
        
        # Fully connected 7
        self.d_input_FC7 = 2 * self.n
        self.d_output_FC7 = 2 * self.n * in_mult_KNet
        self.FC7 = nn.Sequential(
                nn.Linear(self.d_input_FC7, self.d_output_FC7),
                nn.ReLU()).to(self.device)
        
    

    ###########################
    ### Initialize Sequence ###
    ###########################
    def InitSequence(self, M1_0, T):
        """
        input M1_0 (torch.tensor): 1st moment of x at time 0 [batch_size, m, 1]
        """
        self.T = T
        self.m1x_posterior = M1_0.to(self.device)
        self.m1x_posterior_previous = self.m1x_posterior
        self.m1x_prior_previous = self.m1x_posterior
        self.y_previous = torch.bmm(self.H, self.m1x_posterior)
        self.hidden_f = torch.rand((self.num_layers, self.batch_len, self.GRU_hidden_size)).to(device_My)
    ######################
    ### Compute Priors ###
    ######################
    def step_prior(self,F):
        # Predict the 1-st moment of x
        # self.m1x_prior = self.f(self.m1x_posterior)
        self.m1x_prior = torch.bmm(F, self.m1x_posterior) # output shape: (batch_size, state_dim, 1)

        # Predict the 1-st moment of y
        # self.m1y = self.h(self.m1x_prior)
        self.m1y = torch.bmm(self.H, self.m1x_prior)

    def F_compute(self,y2t):
        z1 = y2t.reshape((self.batch_len,24,4))
        Z2 = (z1 - z1.mean(dim=1, keepdim=True)) / z1.std(dim=1, keepdim=True)
        temp1,  self.hidden_f = self.Subnet1_Gru(Z2, self.hidden_f)
        temp1 = torch.unsqueeze(temp1,dim=1)
        temp1 = self.Subnet1_CNN(temp1)
        temp1 = self.Subnet1_CNN2(temp1)
        temp1 = torch.squeeze(temp1,dim = 1)
        temp1 = temp1.flatten(1)
        Ftemp = self.MLP(temp1)
        I = torch.eye(self.state_dim).to(self.device)
        Ftemp = Ftemp.reshape((self.batch_size, self.state_dim, self.state_dim))
        F = Ftemp*1.0 + I
        return F

    ##############################
    ### Kalman Gain Estimation ###
    ##############################
    def step_KGain_est(self, y):

        # both in size [batch_size, n]
        obs_diff = y - torch.squeeze(self.y_previous,2) 
        obs_innov_diff = y - torch.squeeze(self.m1y,2)

        # both in size [batch_size, m]
        fw_evol_diff = torch.squeeze(self.m1x_posterior,2) - torch.squeeze(self.m1x_posterior_previous,2)
        fw_update_diff = torch.squeeze(self.m1x_posterior,2) - torch.squeeze(self.m1x_prior_previous,2)

        obs_diff = func.normalize(obs_diff, p=2, dim=1, eps=1e-12, out=None)
        obs_innov_diff = func.normalize(obs_innov_diff, p=2, dim=1, eps=1e-12, out=None)
        fw_evol_diff = func.normalize(fw_evol_diff, p=2, dim=1, eps=1e-12, out=None)
        fw_update_diff = func.normalize(fw_update_diff, p=2, dim=1, eps=1e-12, out=None)

        # Kalman Gain Network Step
        KG = self.KGain_step(obs_diff, obs_innov_diff, fw_evol_diff, fw_update_diff)

        # Reshape Kalman Gain to a Matrix
        self.KGain = torch.reshape(KG, (self.batch_size, self.m, self.n))
    

    #######################
    ### Kalman Net Step ###
    #######################
    def KNet_step(self, y, y2t):
        F = self.F_compute(y2t)  
        self.step_prior(F)

        self.step_KGain_est(y)

        # Innovation
        dy = torch.reshape(y, (self.batch_size, -1, 1)) - self.m1y # [batch_size, n, 1]

        # Compute the 1-st posterior moment
        INOV = torch.bmm(self.KGain, dy)
        self.m1x_posterior_previous = self.m1x_posterior
        self.m1x_posterior = self.m1x_prior + INOV

        #self.state_process_posterior_0 = self.state_process_prior_0
        self.m1x_prior_previous = self.m1x_prior

        # update y_prev
        self.y_previous = torch.reshape(y, (self.batch_size, -1, 1))

        # return
        return self.m1x_posterior


    ########################
    ### Kalman Gain Step ###
    ########################
    def KGain_step(self, obs_diff, obs_innov_diff, fw_evol_diff, fw_update_diff):

        def expand_dim(x):
            expanded = torch.empty(self.seq_len_input, self.batch_size, x.shape[1]).to(self.device)
            expanded[0, :, :] = torch.squeeze(x)
            return expanded

        obs_diff = expand_dim(obs_diff)
        obs_innov_diff = expand_dim(obs_innov_diff)
        fw_evol_diff = expand_dim(fw_evol_diff)
        fw_update_diff = expand_dim(fw_update_diff)


        ####################
        ### Forward Flow ###
        ####################

        # FC 5
        in_FC5 = fw_evol_diff
        out_FC5 = self.FC5(in_FC5)

        # Q-GRU
        in_Q = out_FC5
        out_Q, self.h_Q = self.GRU_Q(in_Q, self.h_Q)

        # FC 6
        in_FC6 = fw_update_diff
        out_FC6 = self.FC6(in_FC6)

        # Sigma_GRU
        in_Sigma = torch.cat((out_Q, out_FC6), 2)
        out_Sigma, self.h_Sigma = self.GRU_Sigma(in_Sigma, self.h_Sigma)

        # FC 1
        in_FC1 = out_Sigma
        out_FC1 = self.FC1(in_FC1)

        # FC 7
        in_FC7 = torch.cat((obs_diff, obs_innov_diff), 2)
        out_FC7 = self.FC7(in_FC7)


        # S-GRU
        in_S = torch.cat((out_FC1, out_FC7), 2)
        out_S, self.h_S = self.GRU_S(in_S, self.h_S)


        # FC 2
        in_FC2 = torch.cat((out_Sigma, out_S), 2)
        out_FC2 = self.FC2(in_FC2)

        return out_FC2
    
    def forward(self, y,y2t):
        y = y.to(self.device)
        y2t = y2t.to(self.device)
        return self.KNet_step(y,y2t)


    #########################
    ### Init Hidden State ###
    #########################
    def init_hidden_KNet(self):
        weight = next(self.parameters()).data
        hidden = weight.new(self.seq_len_input, self.batch_size, self.d_hidden_S).zero_()
        self.h_S = hidden.data
        self.h_S = self.prior_S.flatten().reshape(1, 1, -1).repeat(self.seq_len_input,self.batch_size, 1) # batch size expansion
        hidden = weight.new(self.seq_len_input, self.batch_size, self.d_hidden_Sigma).zero_()
        self.h_Sigma = hidden.data
        self.h_Sigma = self.prior_Sigma.flatten().reshape(1,1, -1).repeat(self.seq_len_input,self.batch_size, 1) # batch size expansion
        hidden = weight.new(self.seq_len_input, self.batch_size, self.d_hidden_Q).zero_()
        self.h_Q = hidden.data
        self.h_Q = self.prior_Q.flatten().reshape(1,1, -1).repeat(self.seq_len_input,self.batch_size, 1) # batch size expansion

def Vx_vy_add(input_data:torch.Tensor):
    x = input_data[:,:,0]
    y = input_data[:,:,1]
    temp_X = x[:,1:]
    vx = temp_X - x[:,:-1]
    last_vx = vx[:,-1].reshape((-1,1))
    vx = torch.cat((vx,last_vx),dim=1)*10.0
    temp_Y = y[:,1:]
    vy = temp_Y - y[:,:-1]
    last_vy = vy[:,-1].reshape((-1,1))
    vy = torch.cat((vy,last_vy),dim=1)*10.0   
    out = torch.stack((x,y,vx,vy),dim=2)
    return out

def count_parameters(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)

if __name__=="__main__":
    ###################
    ###  Settings   ###
    ###################
    #train_data = CVCTdata(Train_bool=False)
        # 添加参数量统计

    
    test_data = NCLTDataset(root_dir='./Data/NCLT', split='test')
    GRU_layers = 2
    GRU_hidden_size = 32
    FC_hidden_size = 32
    input_size = 4
    # H = torch.eye(4).to('cuda')
    # H = torch.tensor([[1.0, 0, 0, 0], 
    #                   [0, 1, 0, 0]]).to('cuda')
    H = torch.eye(4).to(device_My)
    batch_size = 1
    model = LinearKalmanNetNN(batch_size=batch_size, state_dim=4, measurement_dim=4, H=H, input_size=input_size, GRU_hidden_size=GRU_hidden_size, FC_hidden_size=FC_hidden_size, batch_len=24, num_layers=GRU_layers)
    model.NNBuild()
    model.load_state_dict(torch.load('./Model_Saved/F_KalmanNet_best_0613.pth'))

    model.to('cuda')
    # 打印模型参数量
    total_params = count_parameters(model)
    print(f"Total trainable parameters: {total_params:,}")

    test_dataloader = DataLoader(test_data, batch_size=batch_size, shuffle=False, pin_memory=True,drop_last=True)
    epochs = 1500
    learning_rate = 1e-3
    weight_decay  = 1e-5
    # 定义优化器
    optimizer = optim.Adam(model.parameters(), lr=learning_rate, weight_decay=weight_decay)
    # 定义损失函数  
    criterion = nn.MSELoss(reduction='mean')
    best_val_loss = float('inf')
    loss_data = torch.zeros(size=(epochs,2)).to('cuda')  

    best_val_loss=1000000
    window_size = 24
    train_len = 2899

    total_loss = 0
    predictions = []
    ground_truth = []
    measurements=[]

    # 添加计时器
    start_time = time.time()

    with torch.no_grad():  
        model.eval()
        for batch, (X, y) in enumerate(test_dataloader):
            batch_start_time = time.time()            
            obs_xyvxvy = X.to('cuda')
            #X = Vx_vy_add(X)
            sate = y.to('cuda')
            M1_0 = sate[:, window_size-1, :]   
            M1_0 = torch.reshape(M1_0, (batch_size, -1, 1))
            model.InitSequence(M1_0=M1_0, T=window_size)
            model.init_hidden_KNet()
            loss = 0
            result = torch.zeros(1, 2900, 4).to('cuda')
            # 记录推理开始时间
            inference_start = time.time()
            for i in range(window_size,train_len):
                pred = model(obs_xyvxvy[:, i, :], obs_xyvxvy[:, i-window_size:i, :])
                #loss += criterion(torch.squeeze(pred, 2)[:, :], y[:, i, :])
                result[:, i, :] = torch.squeeze(pred, 2)[:, :]
            # 计算推理时间
            inference_time = time.time() - inference_start
            batch_time = time.time() - batch_start_time   

            #loss = loss / train_len
            #train_loss += loss.item()
            # 计算损失
            total_loss = criterion(result[window_size:train_len,:,:], sate[window_size:train_len,:,:])
            # loss.backward()
            # optimizer.step()  # 更新权重
            # optimizer.zero_grad()  # 清零梯度
            
            predictions=result[:,:,:].cpu().numpy()
            ground_truth=sate[:,:,:].cpu().numpy()
            measurements=obs_xyvxvy[:,:,:].cpu().numpy()
            # 打印每批次的处理时间
            print(f"Batch {batch} - Inference time: {inference_time:.4f}s, Total batch time: {batch_time:.4f}s")
    avg_loss = total_loss / train_len  #(result.shape[2])
    print(f'Test Loss: {avg_loss:.4f}')
    # 计算总时间
    total_time = time.time() - start_time    
    
    # 计算FPS (Frames Per Second)
    total_frames = len(test_dataloader) * (train_len - window_size)
    fps = total_frames / total_time
    print(f'Total testing time: {total_time:.2f} seconds')
    print(f'Frames processed: {total_frames}')
    print(f'FPS: {fps:.2f}')
    
    # 转换为numpy数组并提取x,y数据
    pred = np.squeeze(predictions, axis=0)  # [2000, 4]
    truth = np.squeeze(ground_truth, axis=0)
    obs = np.squeeze(measurements, axis=0)
    # dx=pred[200,0] - truth[200,0]
    # dy=pred[200,1] - truth[200,1]
    # pred[:,0] = pred[:,0] - dx
    # pred[:,1] = pred[:,1] - dy
    combined = np.column_stack((pred, truth, obs))
    np.savetxt('combined_data0819.csv', combined, delimiter=',', fmt='%f')

    start=0
    n=400 

    # 提取x(索引0)和y(索引3)坐标
    pred_x, pred_y = pred[:,0], pred[:,1]
    truth_x, truth_y = truth[:,0], truth[:,1]
    obs_x, obs_y = obs[:,0], obs[:,1]

    obs_tensor = torch.tensor(obs, dtype=torch.float32).to('cuda')
    pred_tensor = torch.tensor(pred, dtype=torch.float32).to('cuda')
    truth_tensor = torch.tensor(truth, dtype=torch.float32).to('cuda')
    OBS_RMSE=torch.sqrt(criterion(obs_tensor[start:n,[0,1]],truth_tensor[start:n,[0,1]]))
    print('OBS_RMSE is :', OBS_RMSE)
    PRED_RMSE=torch.sqrt(criterion(pred_tensor[start:n,[0,1]],truth_tensor[start:n,[0,1]]))
    print('PRED_RMSE is :', PRED_RMSE)

    
    # 创建画布

    
    plt.figure(figsize=(12, 6), dpi=100)

    # 绘制轨迹对比
    plt.subplot(1, 2, 1)
    plt.plot(truth_x[start:n], truth_y[start:n], 'r-', linewidth=1.5, label='真实轨迹')
    plt.plot(pred_x[start:n], pred_y[start:n], 'g--', linewidth=1.2, label='预测轨迹')
    # plt.scatter(pred_x[start:n], pred_y[start:n], c='g', s=1, linewidth=1, label='预测轨迹')
    #plt.scatter(pred_x[0:n], pred_y[0:n], c='g', marker='x', s=1, linewidth=1, label='量测轨迹')
    plt.scatter(obs_x[start:n], obs_y[start:n], c='b', s=1, linewidth=1, label='量测轨迹')


    plt.xlabel('X坐标', fontsize=12)
    plt.ylabel('Y坐标', fontsize=12)
    plt.title('轨迹对比图', fontsize=14)
    plt.legend(fontsize=10)
    plt.grid(True, linestyle='--', alpha=0.6)

    # 绘制坐标分量对比
    plt.subplot(1, 2, 2)
    time_steps = np.arange(n-start)
    plt.plot(time_steps, truth_x[start:n], 'r-', linewidth=1.2, label='真实位置X')
    plt.plot(time_steps, pred_x[start:n], 'g--', linewidth=1.2, label='预测位置X')
    plt.plot(time_steps, obs_x[start:n], 'b-', linewidth=1.2, label='量测位置X')
    plt.plot(time_steps, truth_y[start:n], 'r--', linewidth=1.2, label='真实位置Y')
    plt.plot(time_steps, pred_y[start:n], 'g--', linewidth=1.2, label='预测位置Y')
    plt.plot(time_steps, obs_y[start:n], 'b--', linewidth=1.2, label='量测位置Y')
    
    plt.xlabel('时间步', fontsize=12)
    plt.ylabel('坐标值', fontsize=12)
    plt.title('坐标分量对比', fontsize=14)
    plt.legend(fontsize=10)
    plt.grid(True, linestyle='--', alpha=0.6)

    # 调整布局并保存
    plt.tight_layout()
    plt.savefig('2D_FKALMANNET_XY0819.png', bbox_inches='tight', dpi=300)
    plt.show()

    


