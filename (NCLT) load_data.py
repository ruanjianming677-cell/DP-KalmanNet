import scipy.io as sio
import torch
import os

if not os.path.exists('./Data'):
    os.mkdir('./Data')
if not os.path.exists('./Data/NCLT'):
    os.mkdir('./Data/NCLT')
if not os.path.exists('./Data/NCLT/train'):
    os.mkdir('./Data/NCLT/train')
if not os.path.exists('./Data/NCLT/valid'):
    os.mkdir('./Data/NCLT/valid')
if not os.path.exists('./Data/NCLT/test'):
    os.mkdir('./Data/NCLT/test')

state_dim=4;
measurement_dim=4;

###### Training data ######
data_x = sio.loadmat('./(NCLT) data_preprocessing/odom_train_data_x(with-x-'+str(state_dim)+')'+'.mat')['data_x']
data_y = sio.loadmat('./(NCLT) data_preprocessing/odom_train_data_y(with-y-'+str(measurement_dim)+')'+'.mat')['data_y']


train_x = torch.tensor(data_x[0:80, :, [0,1,2,3]], dtype=torch.float32)
train_y = torch.tensor(data_y[0:80, :, [0,1,2,3]], dtype=torch.float32)
torch.save(train_x, './Data/NCLT/train/state.pt')
torch.save(train_y, './Data/NCLT/train/obs.pt')
print(train_x.shape)
print(train_y.shape)

###### Validation data ######
data_x = sio.loadmat('./(NCLT) data_preprocessing/odom_valid_data_x(with-x-'+str(state_dim)+')'+'.mat')['data_x']
data_y = sio.loadmat('./(NCLT) data_preprocessing/odom_valid_data_y(with-y-'+str(measurement_dim)+')'+'.mat')['data_y']


valid_x = torch.tensor(data_x[20:25, :,  [0,1,2,3]], dtype=torch.float32)
valid_y = torch.tensor(data_y[20:25, :,  [0,1,2,3]], dtype=torch.float32)
torch.save(valid_x, './Data/NCLT/valid/state.pt')
torch.save(valid_y, './Data/NCLT/valid/obs.pt')
print(valid_x.shape)
print(valid_y.shape)


###### Test data ######
### Long Test Data
data_x = sio.loadmat('./(NCLT) data_preprocessing/odom_test_data_x(with-x-'+str(state_dim)+')'+'.mat')['data_x']
data_y = sio.loadmat('./(NCLT) data_preprocessing/odom_test_data_y(with-y-'+str(measurement_dim)+')'+'.mat')['data_y']

test_x = torch.tensor(data_x[:2, :, [0,1,2,3]], dtype=torch.float32)
test_y = torch.tensor(data_y[:2, :,  [0,1,2,3]], dtype=torch.float32)
torch.save(test_x, './Data/NCLT/test/state.pt')
torch.save(test_y, './Data/NCLT/test/obs.pt')
print(test_x.shape)
print(test_y.shape)

# test_x = torch.tensor(data_x[17:, [0,2,4,1,3,5]], dtype=torch.float32)
# test_y = torch.tensor(data_y[17:], dtype=torch.float32)
# torch.save(test_x, './data/NCLT/test/state.pt')
# torch.save(test_y, './data/NCLT/test/obs.pt')
# print(test_x.shape)
# print(test_y.shape)
