import torch
import torch.nn as nn
from torch.distributions.multivariate_normal import MultivariateNormal
import torch.utils.data as data
import matplotlib.pyplot as plt
import numpy as np


class CVCTdata(data.Dataset):
    def __init__(self, Train_bool):
        super().__init__()
        train_data_percent = 0.9

        train_file_path = './Data/Ct_meas.npy'
        target_file_path = './Data/Ct_gt.npy'

        self.data = torch.from_numpy(np.load(train_file_path)).float()
        self.label = torch.from_numpy(np.load(target_file_path)).float()

        self.data_num = self.data.shape[0]
        temp = int(self.data_num*train_data_percent)
        if(Train_bool):
            self.data  = self.data [:temp,:,:]
            self.label = self.label[:temp,:,:]
            self.len = temp
        
        else:
            self.data  = self.data [temp:,:,:]
            self.label = self.label[temp:,:,:]
            self.len = int(self.data_num - temp)
        
        data_ = torch.empty_like(self.data)
        for i in range(self.data.shape[0]):
            mm = self.data[i, :, :]
            for j in range(240):
                data_[i, j, 0] = (mm[j, 1] * torch.cos(mm[j, 0])) #Target X dirction position
                data_[i, j, 1] = (mm[j,1] * torch.sin(mm[j, 0])) #Target Y dirction position

        self.data = data_
    
    def __len__(self):
        return self.len
    
    def __getitem__(self, idx):
        train = self.data[idx,:,:]
        target = self.label[idx,:,:]
        return train,target

class NCLTDataset(data.Dataset):
    def __init__(self, root_dir, split='train'):
        super().__init__()
        train_data_percent = 0.9
        
        self.data = torch.load(f"{root_dir}/{split}/obs.pt")
        self.label = torch.load(f"{root_dir}/{split}/state.pt")
        
        assert len(self.data) == len(self.label), "obs and state must have the same length"
        self.data_num = self.data.shape[0]
        temp = int(self.data_num*train_data_percent)

        if(split=='train'):
            self.data  = self.data [:temp,:,:]
            self.label = self.label[:temp,:,:]
            self.len = temp
        
        else:
            self.data  = self.data [temp:,:,:]
            self.label = self.label[temp:,:,:]
            self.len = int(self.data_num - temp)


    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        train = self.data[idx,:,:]
        target = self.label[idx,:,:]    
        return train,target

class SimpleLinearDataset(data.Dataset):
    def __init__(self, root_dir, split='train', split_rr='1'):
        self.obs = torch.load(f"{root_dir}/{split}/2x2_rr{split_rr}_obs.pt")
        self.state = torch.load(f"{root_dir}/{split}/2x2_rr{split_rr}_state.pt")
        assert len(self.obs) == len(self.state), "obs and state must have the same length"

    def __len__(self):
        return len(self.obs)

    def __getitem__(self, idx):
        return {
            'obs': self.obs[idx],
            'state': self.state[idx]
        }


if __name__=="__main__":
    test_set = CVCTdata(Train_bool=True)
    train_data = NCLTDataset(root_dir='/home/rjm/pyworkspace/F_kalmannet/Data/NCLT', split='train')

    train = test_set.data
    target = test_set.label
    print(test_set.len)
    traindata=train_data.data
    targetdata = train_data.label
    print(train_data.len)


    ground_truth = targetdata[10, :, :]
    x = ground_truth[:, 0].numpy()
    y = ground_truth[:, 1].numpy()

    measurement = traindata[10, :, :]
    ob_x = measurement[:, 0].numpy()
    ob_y = measurement[:, 1].numpy()
    
    # d_x = np.zeros(240)
    # d_y = np.zeros(240)
    # for i in range(240):
    #     d_x[i] = (distance[i] * np.cos(direction[i])) #Target X dirction position
    #     d_y[i] = (distance[i] * np.sin(direction[i])) #Target Y dirction position


    # 创建轨迹图
    plt.figure()
    plt.plot(x, y, linestyle='-', color='b', label='gt')
    plt.plot(ob_x, ob_y, linestyle='-', color='r', label='measurement')
    # 添加标题和标签
    plt.title("物体运动轨迹图")
    plt.xlabel("X 轴")
    plt.ylabel("Y 轴")

    # 显示图例
    plt.legend()

    # 显示图像
    plt.grid(True)
    plt.show()
        
