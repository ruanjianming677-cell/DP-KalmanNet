import pickle as pkl
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
import torch
import torch.nn as nn
import math
import torch.nn.init as init
import torch.optim as optim
from torch.utils.data import DataLoader
from dataset import SimpleLinearDataset


class LinearOKF(nn.Module):
    def __init__(self, batch_size, state_dim, measurement_dim, F, H, 
                 s0) -> None:
        super().__init__()
        self.batch_size = batch_size
        self.state_dim = state_dim
        self.measurement_dim = measurement_dim
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        # self.device = 'cpu'

        self.s0 = s0
        self.s0.to(self.device)
        self.state = torch.empty_like(s0)
        self.state = self.s0.to(self.device) # shape: (batch_size, state_dim, 1)

        # lorenz P

        self.F = F.reshape((1, self.state_dim, self.state_dim)).repeat(self.batch_size, 1, 1) # [batch_size, state_dim, state_dim]
        self.H = H.reshape((1, self.measurement_dim, self.state_dim)).repeat(self.batch_size, 1, 1) # [batch_size, measurement_dim, measurement_dim]
        
        self.I = torch.eye(self.state_dim).to(self.device)

        self.P = torch.eye(self.state_dim).to(self.device)
        self.P = self.P.reshape(1, self.state_dim, self.state_dim).repeat(self.batch_size, 1, 1)
        # noise P


        self.Q_D = nn.Parameter(torch.rand(self.state_dim), requires_grad=True)
        self.R_D = nn.Parameter(torch.rand(self.measurement_dim), requires_grad=True)

        self.Q_L = nn.Parameter(torch.rand(self.state_dim * (self.state_dim-1) // 2), requires_grad=True)
        self.R_L = nn.Parameter(torch.rand(self.measurement_dim * (self.measurement_dim-1) // 2), requires_grad=True)


        # self.initialize_parameters()

    def forward(self, inputs):
        measurement = inputs
 
        # predict
        prior_state = torch.bmm(self.F, self.state)
        Q = self.get_SPD(self.Q_D, self.Q_L)
        batch_Q = Q.reshape((1, self.state_dim, self.state_dim)).repeat(self.batch_size, 1, 1) # [batch_size, state_dim, state_dim]
        F_T = torch.transpose(self.F, 1, 2)
        
        prior_P = torch.bmm(torch.bmm(self.F, self.P), F_T) + batch_Q

        # update
        R = self.get_SPD(self.R_D, self.R_L)
        batch_R = R.reshape((1, self.measurement_dim, self.measurement_dim)).repeat(self.batch_size, 1, 1) # [batch_size, state_dim, state_dim]

        K = torch.bmm(torch.bmm(prior_P, torch.transpose(self.H, 1, 2)), 
                      torch.inverse(torch.bmm(torch.bmm(self.H, prior_P), torch.transpose(self.H, 1, 2)) + batch_R)
                      )
        
        measurement = torch.reshape(measurement, (self.batch_size, -1, 1))
        posterior_state = prior_state + torch.bmm(K, (measurement - torch.bmm(self.H, prior_state)))

        batch_I = self.I.reshape(1, self.state_dim, self.state_dim).repeat(self.batch_size, 1, 1) # [batch_size, state_dim, state_dim]
        posterior_P = torch.bmm((batch_I - torch.bmm(K, self.H)), prior_P)
        return posterior_state, posterior_P


    def get_SPD(self, D, L):
        '''Convert log-diagonal entries [n] and below [n*(n-1)/2] into a SPD matrix [n^2].'''
        n = len(D)
        A = D.exp().diag() # fill diagonal
        ids = torch.tril_indices(n, n, -1)
        A[ids[0, :], ids[1, :]] = L # fill below-diagonal
        return torch.matmul(A, A.T)


    def initialize_parameters(self):
        # 使用 Xavier 均匀初始化模型中的所有参数
        for param in self.parameters():
            init.xavier_normal_(param)
            # init.xavier_uniform_(param)

    def refresh(self):
        self.state = self.s0.to(self.device)
        self.P = torch.eye(self.state_dim).to(self.device)
        self.P = self.P.reshape(1, self.state_dim, self.state_dim).repeat(self.batch_size, 1, 1)


if __name__ == "__main__":
    batch_size = 4
    s0 = torch.rand(batch_size, 2, 1).to('cuda')
    
    train_data = SimpleLinearDataset(num=20, T=100, state_dim=2, measurement_dim=2, state0=torch.tensor([[1.0], [1]]), q2=torch.tensor([1.0]), r2=torch.tensor([1.0]))
    val_data = SimpleLinearDataset(num=8, T=100, state_dim=2, measurement_dim=2, state0=torch.tensor([[1.0], [1]]), q2=torch.tensor([1.0]), r2=torch.tensor([1.0]))
    F = train_data.F.to('cuda')
    H = train_data.H.to('cuda')

    model = LinearOKF(batch_size=batch_size, state_dim=2, measurement_dim=2, F=F, H=H, 
                 s0=s0)
    model.to('cuda')
    
    train_dataloader = DataLoader(train_data, batch_size=batch_size, shuffle=True, pin_memory=True)
    val_dataloader = DataLoader(val_data, batch_size=batch_size, shuffle=False, pin_memory=True)
    epochs = 10000
    learning_rate = 1e-3
    weight_decay = 1e-5
    # 定义优化器
    optimizer = optim.Adam(model.parameters(), lr=learning_rate, weight_decay=weight_decay)
    # 定义损失函数  
    criterion = nn.MSELoss(reduction='mean')
    
    val_loss = 100000000000000000000000000

    for j in range(epochs):
        model.train()
        print('train epochs', j)
        sum_loss = 0
        for batch, (X, y) in enumerate(train_dataloader):
            model.state = s0
            model.P = torch.eye(2).to('cuda')
            model.P = model.P.reshape(1, 2, 2).repeat(batch_size, 1, 1)
            X = X.to('cuda')
            y = y.to('cuda')
            loss = 0
            for i in range(100):
                posterior_state, posterior_P = model(X[:, i, :])
                loss += criterion(torch.squeeze(posterior_state, 2), y[:, i, :])
                model.state = posterior_state
                model.P = posterior_P
            loss = loss / 100
            sum_loss += loss.item()
            loss.backward()
            optimizer.step()  # 更新权重
            optimizer.zero_grad()  # 清零梯度
            # print('loss: ', loss.item())
        # print('train epochs', j, 'sum_loss:', sum_loss/(20/batch_size))
        print('**********************************************************************')
        model.eval()
        print('val epochs', j)
        sum_loss = 0
        for batch, (X, y) in enumerate(val_dataloader):
            model.state = s0
            model.P = torch.eye(2).to('cuda')
            model.P = model.P.reshape(1, 2, 2).repeat(batch_size, 1, 1)
            X = X.to('cuda')
            y = y.to('cuda')
            loss = 0
            for i in range(100):
                posterior_state, posterior_P = model(X[:, i, :])
                loss += criterion(torch.squeeze(posterior_state, 2), y[:, i, :])
                model.state = posterior_state
                model.P = posterior_P
            loss = loss / 100
            sum_loss += loss.item()
        print('epochs', j, 'val_sum_loss:', sum_loss/(8/batch_size))
        # if (sum_loss/(5/batch_size)) < val_loss:
        #     torch.save(model, 'OKF/model_epoch' + str(j) + '_val_loss' + str(sum_loss/(5/batch_size)) + '.pth')
        #     print('model saved')
        #     val_loss = sum_loss/(5/batch_size)










