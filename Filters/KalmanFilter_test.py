import torch
import torch.nn as nn
import time
from Filters.Linear_KF import KalmanFilter

if __name__=="__main__":
    # LOSS



    N_T=1000
    T_test=1000

    F = torch.tensor([[1, T - 0.5 * c * T **2, 0.5 * T ** 2],
                  [0, 1 - c*T + 0.5* (c**2-tau) * (T**2), T - 0.5 * c * (T ** 2)],
                  [0, -tau+0.5*c*tau*T**2, 1-0.5*tau*T**2]])
    H = torch.tensor([1., 0., 0.])


    x_dim = 6
    y_dim = 2

    q2_dB = 0
    r2_dB = 0
    q2 = torch.tensor(10**(q2_dB/10))
    r2 = torch.tensor(10**(r2_dB/10))
    cov_q = q2 * torch.tensor([[1/4*dt**4, 1/2*dt**3, 1/2*dt**2],
                               [1/2*dt**3, dt**2,     dt],
                               [1/2*dt**2, dt,        1.]])
    cov_r = r2 * torch.eye(y_dim)

    F     = torch.kron(torch.eye(2),F).to('cuda')
    H     = torch.kron(torch.eye(2),H).to('cuda')
    cov_q = torch.kron(torch.eye(2),cov_q)
    SysModel={
        'm'=2,
        'F'=torch.tensor([[1, T - 0.5 * c * T **2, 0.5 * T ** 2],
                  [0, 1 - c*T + 0.5* (c**2-tau) * (T**2), T - 0.5 * c * (T ** 2)],
                  [0, -tau+0.5*c*tau*T**2, 1-0.5*tau*T**2]]),


    }

    allStates=True

    args=[
        'use_cuda'=
    ]


    loss_fn = nn.MSELoss(reduction='mean')

    # MSE [Linear]
    MSE_KF_linear_arr = torch.zeros(N_T)
    # allocate memory for KF output
    KF_out = torch.zeros(N_T, SysModel.m, T_test)
    if not allStates:
        loc = torch.tensor([True,False,False]) # for position only
        if SysModel.m == 2: 
            loc = torch.tensor([True,False]) # for position only

    start = time.time()

    KF = KalmanFilter(SysModel, args)
    # Init and Forward Computation 
    if(randomInit):
        KF.Init_batched_sequence(test_init, SysModel.m2x_0.view(1,SysModel.m,SysModel.m).expand(N_T,-1,-1))        
    else:
        KF.Init_batched_sequence(SysModel.m1x_0.view(1,SysModel.m,1).expand(N_T,-1,-1), SysModel.m2x_0.view(1,SysModel.m,SysModel.m).expand(N_T,-1,-1))           
    KF.GenerateBatch(test_input)
    
    end = time.time()
    t = end - start
    KF_out = KF.x
    # MSE loss
    for j in range(N_T):# cannot use batch due to different length and std computation   
        if(allStates):
            if randomLength:
                MSE_KF_linear_arr[j] = loss_fn(KF.x[j,:,test_lengthMask[j]], test_target[j,:,test_lengthMask[j]]).item()
            else:      
                MSE_KF_linear_arr[j] = loss_fn(KF.x[j,:,:], test_target[j,:,:]).item()
        else: # mask on state
            if randomLength:
                MSE_KF_linear_arr[j] = loss_fn(KF.x[j,loc,test_lengthMask[j]], test_target[j,loc,test_lengthMask[j]]).item()
            else:           
                MSE_KF_linear_arr[j] = loss_fn(KF.x[j,loc,:], test_target[j,loc,:]).item()

    MSE_KF_linear_avg = torch.mean(MSE_KF_linear_arr)
    MSE_KF_dB_avg = 10 * torch.log10(MSE_KF_linear_avg)

    # Standard deviation
    MSE_KF_linear_std = torch.std(MSE_KF_linear_arr, unbiased=True)

    # Confidence interval
    KF_std_dB = 10 * torch.log10(MSE_KF_linear_std + MSE_KF_linear_avg) - MSE_KF_dB_avg

    print("Kalman Filter - MSE LOSS:", MSE_KF_dB_avg, "[dB]")
    print("Kalman Filter - STD:", KF_std_dB, "[dB]")
    # Print Run Time
    print("Inference Time:", t)
    return [MSE_KF_linear_arr, MSE_KF_linear_avg, MSE_KF_dB_avg, KF_out]



