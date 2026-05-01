clc; clear; close all;

UTIME_Hz = 1e6;


state_dim=6;
measurement_dim=2;

%mode = 'train';
mode = 'valid';
%mode = 'test';

switch mode
    case 'train'
        seq_len = 50;
        gt = load('2012-01-22/groundtruth_2012-01-22.csv');
        cov = load('2012-01-22/cov_2012-01-22.csv');
        odometry_mu = load("2012-01-22/odometry_mu_100hz_2012-01-22.csv");
        gps_rtk = load("2012-01-22/gps_rtk.csv");
        x_name = 'odom_train_data_x';
        y_name = 'odom_train_data_y';
    case 'valid'
        seq_len = 100;
        gt = load('2012-01-22/groundtruth_2012-01-22.csv');
        cov = load('2012-01-22/cov_2012-01-22.csv');
        odometry_mu = load("2012-01-22/odometry_mu_100hz_2012-01-22.csv");
        gps_rtk = load("2012-01-22/gps_rtk.csv");
        x_name = 'odom_valid_data_x';
        y_name = 'odom_valid_data_y';
    case 'test'
        seq_len = 2000;
        gt = load('2012-02-02/groundtruth_2012-02-02.csv');
        cov = load('2012-02-02/cov_2012-02-02.csv');
        odometry_mu = load("2012-02-02/odometry_mu_100hz_2012-02-02.csv");
        gps_rtk = load("2012-02-02/gps_rtk.csv");
        x_name = 'odom_test_data_x';
        y_name = 'odom_test_data_y';
end


get_gt = @(v) interp1(gt(2:end, 1), gt(2:end, 2:end), v, 'nearest');
get_odom = @(v) interp1(odometry_mu(2:end, 1), odometry_mu(2:end, 2:end), v, 'nearest');
get_gps_rtk = @(v) interp1(gps_rtk(2:end, 1), gps_rtk(2:end, 2:end), v, 'nearest');


t_cov = cov(2:end, 1);


t_init = t_cov(1);
t_end = t_cov(end);
t_sample = (t_init:UTIME_Hz/1:t_end).';
t_sec = (t_sample - t_sample(1)) / (UTIME_Hz/1);
dt = t_sec(2:end) - t_sec(1:end-1);

pose_gt = get_gt(t_sample);


x_real = pose_gt(:, 1);
y_real = pose_gt(:, 2);

x0 =x_real(1);
y0 =y_real(1);
x=x_real-x0;
y=y_real-y0;

vx = zeros(length(dt)+1, 1);
vy = zeros(length(dt)+1, 1);
vx(2:end) = (x(2:end) - x(1:end-1)) ./ dt;
vy(2:end) = (y(2:end) - y(1:end-1)) ./ dt;
accx = zeros(length(dt)+1, 1);
accy = zeros(length(dt)+1, 1);
accx(2:end-1) = (vx(3:end) - vx(2:end-1)) ./ dt(2:end);
accy(2:end-1) = (vy(3:end) - vy(2:end-1)) ./ dt(2:end);

%%
%里程计数据处理

odom_data = get_odom(t_sample);
odom_x_real = odom_data(:, 1);
odom_y_real = odom_data(:, 2);
x0 = odom_x_real(1);
y0 = odom_y_real(1);
odom_x =odom_x_real-x0;
odom_y =odom_y_real-y0;

odom_vx = zeros(length(dt)+1, 1);
odom_vy = zeros(length(dt)+1, 1);
odom_vx(2:end) = (odom_data(2:end, 1) - odom_data(1:end-1, 1)) ./ dt;
odom_vy(2:end) = (odom_data(2:end, 2) - odom_data(1:end-1, 2)) ./ dt;

%%
%gpsrtk数据处理
gps_rtk_data = get_gps_rtk(t_sample);
gps_rtk_lat  = gps_rtk_data(:, 3);
gps_rtk_lon = gps_rtk_data(:, 4);

lon0 = gps_rtk_lon(1,1);  % 原点经度
lat0  = gps_rtk_lat(1,1);   % 原点纬度

[gps_x, gps_y] = lonlat2xy(gps_rtk_lon, gps_rtk_lat, lon0, lat0);

gps_vx =zeros(length(dt)+1, 1);
gps_vy =zeros(length(dt)+1, 1);
gps_vx(2:end) = (gps_x(2:end) - gps_x(1:end-1)) ./ dt;
gps_vy(2:end) = (gps_y(2:end) - gps_y(1:end-1)) ./ dt;


size(gps_x);
size(gps_vx);


%%
switch state_dim
    case 2
        data_x_tmp = zeros(length(t_sample), 2);
        data_x_tmp(:,1) = x.';
        data_x_tmp(:,2) = y.';

    case 4
        data_x_tmp = zeros(length(t_sample), 4);
        data_x_tmp(:,1) = x.';
        data_x_tmp(:,2) = y.';
        data_x_tmp(:,3) = vx.';
        data_x_tmp(:,4) = vy.';

    case 6
        data_x_tmp = zeros(length(t_sample), 6);
        data_x_tmp(:,1) = x.';
        data_x_tmp(:,2) = y.';
        data_x_tmp(:,3) = vx.';
        data_x_tmp(:,4) = vy.';
        data_x_tmp(:,5) = accx.';
        data_x_tmp(:,6) = accy.';
end

switch measurement_dim
    case 2
        data_y_tmp = zeros(length(t_sample), 2);
        data_y_tmp(:,1) = odom_vx.';
        data_y_tmp(:,2) = odom_vy.';

    case 4
        data_y_tmp = zeros(length(t_sample), 4);

        data_y_tmp(:,1) = gps_y.';
        data_y_tmp(:,2) = gps_x.';
        data_y_tmp(:,3) = gps_vy.';
        data_y_tmp(:,4) = gps_vx.';



    case 6
        data_y_tmp = zeros(length(t_sample), 6);
        data_y_tmp(:,1) = gps_y.';
        data_y_tmp(:,2) = gps_x.';
        data_y_tmp(:,3) = gps_vy.';
        data_y_tmp(:,4) = gps_vx.';
        data_y_tmp(:,5) = odom_x.';
        data_y_tmp(:,6) = odom_y.';

end






total_len = length(t_sample);
test_data_num = floor(total_len / seq_len);

% data_x = zeros(test_data_num, 4, test_seq_len);
data_x = zeros(test_data_num, seq_len, state_dim);
data_y = zeros(test_data_num, seq_len, measurement_dim);


for i = 1:test_data_num
    data_x(i,:,:) = data_x_tmp(1:seq_len, : );
    data_y(i,:,:) = data_y_tmp(1:seq_len, :);
    data_x_tmp = data_x_tmp(seq_len+1:end, :);
    data_y_tmp = data_y_tmp(seq_len+1:end, :);
end


x_fileName = [x_name, '(with-x-', num2str(state_dim), ')'];
y_fileName = [y_name, '(with-y-', num2str(measurement_dim), ')'];
save(x_fileName, 'data_x')
save(y_fileName, 'data_y')

size(data_x)
size(data_y)
size(data_y,1)


%%
%%%%绘图%%%%

figure;
data_plot_num=test_data_num;
for i = 1:2 % 显示前5个序列
   
    %plot(squeeze(data_y(i, :, 1)), squeeze(data_y(i, :, 2)), '-', 'LineWidth', 1.5, 'Color', 'g');
    plot(squeeze(data_y(i, :, 1)), '-', 'LineWidth', 1.5, 'Color', 'g');
    
    hold on;
    plot(squeeze(data_x(i, :, 3)), '-', 'LineWidth', 1.5, 'Color', 'r');
    %plot(squeeze(data_y(i,:,5)), squeeze(data_y(i,:,6)), '-', 'LineWidth', 1.5, 'Color', 'b');

    %plot(squeeze(data_x(i, :, 1)), squeeze(data_x(i, :, 2)), '-', 'LineWidth', 1.5, 'Color', 'r' );


end
xlabel('Timestep');
ylabel('x方向速度');
%plot(gps_y, gps_x, '-', 'LineWidth', 1.5, 'Color', 'g' );
legend( 'odom',  'gt')
title('前'+string(2)+'条轨迹');
grid on;



%%
function [x, y] = lonlat2xy(lon, lat, origin_lon, origin_lat)
% LONLAT2XY 将经纬度坐标转换为笛卡尔坐标系下的xy坐标（单位：米）
%   输入：
%       lon: 经度数组（一维，单位：度）
%       lat: 纬度数组（一维，单位：度）
%       origin_lon: 原点经度（单位：度）
%       origin_lat: 原点纬度（单位：度）
%   输出：
%       x: 东方向坐标（单位：米）
%       y: 北方向坐标（单位：米）
%
% 使用Haversine公式计算大圆距离，适用于短距离投影（<100km）

% 地球半径（米）
R = 6378200; % 平均半径

% 将角度转换为弧度
lon_rad = deg2rad(lon);
lat_rad = deg2rad(lat);
origin_lon_rad = deg2rad(origin_lon);
origin_lat_rad = deg2rad(origin_lat);

% 计算经度和纬度的差值
delta_lon = lon - origin_lon;
delta_lat = lat - origin_lat;

% 使用小角度近似计算x和y
% x方向（东方向）
x = R * cos(origin_lat) .* delta_lon;

% y方向（北方向）
y = R * delta_lat;

% 对于更精确的长距离计算，可以使用以下Haversine公式实现：
% a = sin(delta_lat/2).^2 + cos(origin_lat_rad) .* cos(lat_rad) .* sin(delta_lon/2).^2;
% c = 2 * atan2(sqrt(a), sqrt(1-a));
% distance = R * c;
% 但需要额外的角度计算来确定方向
end
