%% 主程序 - 分数阶微分方程版本（带高斯脉冲扰动）
% 参数设置
n = 10;              % 向量维度
tspan = [0 500];      % 时间区间
alpha = 0.8;          % 分数阶阶数

% 扰动参数设置
t_disturb = 200;      % 扰动发生时刻（注意：需要小于 tspan 的结束时间）
disturb_duration = 5;  % 脉冲持续时间（秒），越短越接近瞬时突变
disturb_magnitude = -4.60517;  % 脉冲强度，使状态减少到原来的约 exp(-强度) ≈ 0.01

% 给定的参数
mu1 = [1.7, 1.5, 1.5, 1.6, 1.7, 1.8, 1.5, 1.6, 1.7, 1.8] * 0.04;
mu2 = mu1;

k = [
    19489.3311;
    19521.0421;
    19499.3178;
    19493.1244;
    19472.8895;
    19539.9761;
    19452.6033;
    19466.1572;
    19573.4590;
    19510.4730
];
A = [
    1.0000, 0.9940, 0.9902, 0.9882, 0.9809, 0.9939, 0.9779, 0.9844, 0.9910, 0.9854;
    0.9940, 1.0000, 0.9914, 0.9848, 0.9847, 0.9884, 0.9833, 0.9897, 0.9923, 0.9915;
    0.9902, 0.9914, 1.0000, 0.9901, 0.9859, 0.9909, 0.9851, 0.9825, 0.9918, 0.9871;
    0.9882, 0.9848, 0.9901, 1.0000, 0.9885, 0.9953, 0.9864, 0.9803, 0.9911, 0.9847;
    0.9809, 0.9847, 0.9859, 0.9885, 1.0000, 0.9917, 0.9826, 0.9851, 0.9921, 0.9864;
    0.9939, 0.9884, 0.9909, 0.9953, 0.9917, 1.0000, 0.9868, 0.9883, 0.9932, 0.9866;
    0.9779, 0.9833, 0.9851, 0.9864, 0.9826, 0.9868, 1.0000, 0.9879, 0.9912, 0.9892;
    0.9844, 0.9897, 0.9825, 0.9803, 0.9851, 0.9883, 0.9879, 1.0000, 0.9908, 0.9887;
    0.9910, 0.9923, 0.9918, 0.9911, 0.9921, 0.9932, 0.9912, 0.9908, 1.0000, 0.9942;
    0.9854, 0.9915, 0.9871, 0.9847, 0.9864, 0.9866, 0.9892, 0.9887, 0.9942, 1.0000
];

rng('shuffle');  % 固定随机种子，保证结果可重复

x_end = inv(A) * k;

x0 = (x_end .* (0.8 + rand(10, 1) * 0.4)) * 1;

tmp = [];
for i = 1 : n
    tmp = [tmp, mu1(i) / k(i)];
end

D_k1 = diag(tmp);

tmp = [];
for i = 1 : n
    tmp = [tmp; mu2(i) / k(i)];
end
D_k2 = diag(tmp);

D_mu1 = diag(mu1);
D_mu2 = diag(mu2);

plotVectorBar(x_end, 'Title', '稳定解', 'ShowValue', true);

%% 定义分数阶微分方程（带高斯脉冲扰动）
% 方程: D^alpha x = D_mu * x - D_k * (x .* (A * x)) + 扰动项
f = @(t, x) calc_with_perturbation(t, x, D_mu1, D_mu2, D_k1, D_k2, A, ...
                                     t_disturb, disturb_duration, disturb_magnitude);

%% 使用 FDE12 求解分数阶微分方程
h = 0.001;  % 固定步长
t_final = 400;

disp(['开始求解分数阶微分方程 (α = ', num2str(alpha), ')']);
disp(['扰动时刻: t = ', num2str(t_disturb), ', 持续时间: ', num2str(disturb_duration)]);
disp(['扰动强度: ', num2str(disturb_magnitude)]);

[t, X] = FDE12(alpha, f, 0, t_final, x0, h);

X = X';

% 确保 X 的格式正确（每列是一个状态变量）
% if size(X, 2) == n && size(X, 1) ~= n
%     X = X';
% end

%% 验证扰动效果
% 计算扰动前后状态的变化
[~, idx_before] = min(abs(t - (t_disturb - disturb_duration)));
[~, idx_after] = min(abs(t - (t_disturb + disturb_duration)));

disp('========== 扰动效果验证 ==========');
disp(['扰动前 (t≈', num2str(t(idx_before)), '):']);
disp(['  x 范数: ', num2str(norm(X(idx_before, :)))]);
disp(['扰动后 (t≈', num2str(t(idx_after)), '):']);
disp(['  x 范数: ', num2str(norm(X(idx_after, :)))]);
disp(['衰减比例: ', num2str(norm(X(idx_after, :)) / norm(X(idx_before, :)))]);

%% 绘图
[t_smooth, X_smooth] = plot_smooth_solution(t, X, n, alpha);

% 添加扰动区域高亮显示
figure(gcf);
hold on;
yl = ylim;
fill([t_disturb - disturb_duration, t_disturb + disturb_duration, ...
      t_disturb + disturb_duration, t_disturb - disturb_duration], ...
     [yl(1), yl(1), yl(2), yl(2)], ...
     'r', 'FaceAlpha', 0.15, 'EdgeColor', 'none', 'DisplayName', '扰动区域');
legend('Location', 'best');

%% 绘制扰动前后对比图
figure('Name', '扰动前后对比', 'Position', [100, 100, 1200, 500]);

% 子图1：所有分量的时间序列（扰动区域高亮）
subplot(1, 2, 1);
plot(t, X, 'LineWidth', 1);
hold on;
yl = ylim;
fill([t_disturb - disturb_duration, t_disturb + disturb_duration, ...
      t_disturb + disturb_duration, t_disturb - disturb_duration], ...
     [yl(1), yl(1), yl(2), yl(2)], ...
     'r', 'FaceAlpha', 0.2, 'EdgeColor', 'none');
xlabel('时间 t');
ylabel('状态变量 x_i');
title(['所有分量时间历程 (α = ', num2str(alpha), ', 扰动区域高亮)']);
legend(arrayfun(@(i) sprintf('x_%d', i), 1:n, 'UniformOutput', false), ...
       'Location', 'eastoutside');
grid on;

% 子图2：扰动前后状态向量的柱状图对比
subplot(1, 2, 2);
X_before = X(idx_before, :)';
X_after = X(idx_after, :)';
bar_data = [X_before, X_after];
bar(bar_data);
xlabel('分量索引');
ylabel('值');
title(['扰动前后对比 (范数衰减至 ', num2str(norm(X_after)/norm(X_before), '%.3f'), ')']);
legend('扰动前', '扰动后', 'Location', 'best');
grid on;
set(gca, 'XTick', 1:n);
set(gca, 'XTickLabel', arrayfun(@(i) sprintf('x_%d', i), 1:n, 'UniformOutput', false));

sgtitle(['高斯脉冲模拟瞬时扰动 (t = ', num2str(t_disturb), ')']);

%% 显示信息
disp(' ');
disp('========== 求解信息 ==========');
disp(['分数阶阶数 alpha = ', num2str(alpha)]);
disp(['扰动时刻 t_disturb = ', num2str(t_disturb)]);
disp(['脉冲持续时间 = ', num2str(disturb_duration)]);
disp(['求解步长 h = ', num2str(h)]);
disp(['求解点数: ', num2str(length(t))]);

%% 函数定义
function res = calc_with_perturbation(t, x, D_mu1, D_mu2, D_k1, D_k2, A, ...
                                       t_disturb, disturb_duration, disturb_magnitude)
    % 计算系统动力学（带高斯脉冲扰动）
    % 
    % 输入:
    %   t - 当前时间
    %   x - 状态向量 (10x1)
    %   ... - 系统参数
    %   t_disturb - 扰动中心时刻
    %   disturb_duration - 脉冲持续时间（标准差）
    %   disturb_magnitude - 脉冲强度（负值表示抑制）
    % 
    % 输出:
    %   res - 分数阶导数 D^alpha x
    
    % 根据时间选择参数（扰动前后系统动力学可能不同）
    if t <= t_disturb
        D_mu = D_mu1;
        D_k = D_k1;
    else
        D_mu = D_mu2;
        D_k = D_k2;
    end
    
    % 计算基础动力学
    % D^alpha x = D_mu * x - D_k * (x .* (A * x))
    base_dynamics = D_mu * x - D_k * (x .* (A * x));
    
    % 计算高斯脉冲扰动项
    % 脉冲在 t_disturb 附近，持续时间为 disturb_duration
    % 使用高斯函数模拟瞬时扰动
    if disturb_duration > 0
        % 高斯脉冲: A * exp(-(t - t0)^2 / (2 * sigma^2))
        % 其中 sigma = disturb_duration / 3，使脉冲主要在 [t0-duration, t0+duration] 内
        sigma = disturb_duration / 3;
        gaussian_pulse = exp(-(t - t_disturb)^2 / (2 * sigma^2));
        
        % 脉冲强度：对每个分量应用相同比例的抑制作用
        % disturb_magnitude 为负值时，扰动项为负，使状态减小
        disturbance = disturb_magnitude * x .* gaussian_pulse / (sigma * sqrt(2*pi));
        
        % 最终动力学
        res = base_dynamics + disturbance;
    else
        % 如果没有指定脉冲持续时间，不添加扰动
        res = base_dynamics;
    end
end

function [t_interp, X_smooth] = plot_smooth_solution(t, X, n, alpha)
    % 函数功能：对分数阶微分方程数值解进行光滑化并绘图
    % 输入参数：
    %   t - 时间向量
    %   X - 状态变量矩阵（每行为一个时间点）
    %   n - 状态变量维度
    %   alpha - 分数阶阶数
    % 输出参数：
    %   t_interp - 插值后的时间向量
    %   X_smooth - 光滑化后的状态变量矩阵
    
    % 1. 使用三次样条插值得到更光滑的曲线
    t_interp = linspace(t(1), t(end), length(t) * 5);
    
    X_spline = zeros(length(t_interp), n);
    for i = 1:n
        pp = spline(t, X(:, i));
        X_spline(:, i) = ppval(pp, t_interp);
    end
    
    % 2. Savitzky-Golay 滤波进一步光滑
    window_size = min(11, length(t_interp) - mod(length(t_interp), 2) - 1);
    if mod(window_size, 2) == 0
        window_size = window_size - 1;
    end
    degree = 3;
    
    X_smooth = zeros(size(X_spline));
    for i = 1:n
        if length(t_interp) >= window_size
            X_smooth(:, i) = sgolayfilt(X_spline(:, i), degree, window_size);
        else
            X_smooth(:, i) = X_spline(:, i);
        end
    end
    
    %% 绘图部分
    
    % 图1：原始解、样条插值、光滑化后的对比（前3个分量）
    figure('Name', '分数阶解的比较', 'Position', [100, 100, 1400, 500]);
    for i = 1:min(3, n)
        subplot(1, 3, i);
        plot(t, X(:, i), 'b.', 'MarkerSize', 3, 'DisplayName', 'FDE12数值解');
        hold on;
        plot(t_interp, X_spline(:, i), 'g-', 'LineWidth', 1.5, 'DisplayName', '三次样条插值');
        plot(t_interp, X_smooth(:, i), 'r-', 'LineWidth', 2, 'DisplayName', '光滑化后');
        xlabel('时间 t');
        ylabel(['x_', num2str(i)]);
        title(['分量 x_', num2str(i)]);
        legend('Location', 'best');
        grid on;
    end
    sgtitle(['分数阶微分方程解光滑化对比 (α = ', num2str(alpha), ')']);
    
    % 图2：所有分量的光滑化时间历程
    figure('Name', '所有分量时间历程（分数阶）', 'Position', [100, 100, 1200, 800]);
    plot(t_interp, X_smooth, 'LineWidth', 1.5);
    xlabel('时间 t');
    ylabel('状态变量 x_i');
    title(['所有分量的光滑化时间历程 (α = ', num2str(alpha), ')']);
    legend(arrayfun(@(i) sprintf('x_%d', i), 1:n, 'UniformOutput', false), ...
           'Location', 'eastoutside');
    grid on;
    
    % 图3：三维相空间轨迹（前3维）
    figure('Name', '相空间轨迹（分数阶）', 'Position', [100, 100, 800, 600]);
    plot3(X_smooth(:, 1), X_smooth(:, 2), X_smooth(:, 3), 'b-', 'LineWidth', 1.5);
    hold on;
    plot3(X_smooth(1, 1), X_smooth(1, 2), X_smooth(1, 3), 'go', 'MarkerSize', 10, ...
          'MarkerFaceColor', 'g', 'DisplayName', '起点');
    plot3(X_smooth(end, 1), X_smooth(end, 2), X_smooth(end, 3), 'ro', 'MarkerSize', 10, ...
          'MarkerFaceColor', 'r', 'DisplayName', '终点');
    xlabel('x_1');
    ylabel('x_2');
    zlabel('x_3');
    title(['三维相空间轨迹 (α = ', num2str(alpha), ', 光滑化后)']);
    legend('Location', 'best');
    grid on;
    view(45, 30);
    
    % 图4：各分量的光滑化曲线子图
    figure('Name', '各分量详细图（分数阶）', 'Position', [100, 100, 1400, 900]);
    rows = ceil(n / 3);
    for i = 1:n
        subplot(rows, 3, i);
        plot(t_interp, X_smooth(:, i), 'b-', 'LineWidth', 1.5);
        xlabel('时间 t');
        ylabel(['x_', num2str(i)]);
        title(['分量 x_', num2str(i)]);
        grid on;
    end
    sgtitle(['各分量的光滑化时间历程 (α = ', num2str(alpha), ')']);
    
    % 保存到工作空间
    assignin('base', 't_smooth', t_interp);
    assignin('base', 'X_smooth', X_smooth);
    
    disp('光滑化完成！已生成以下图形：');
    disp('  图1: 原始解、样条插值、光滑化对比');
    disp('  图2: 所有分量光滑化时间历程');
    disp('  图3: 三维相空间轨迹');
    disp('  图4: 各分量详细子图');
end

function plotVectorBar(x0, varargin)
% plotVectorBar - 将10维列向量绘制为柱状图
% 输入参数:
%   x0      - 10维列向量 (必须是长度为10的列向量)
%   varargin - 可选参数对 ('参数名', 参数值)
%       支持参数:
%           'Title'    - 图标题 (默认: '向量分量柱状图')
%           'XLabel'   - X轴标签 (默认: '分量索引')
%           'YLabel'   - Y轴标签 (默认: '值')
%           'Color'    - 柱状图颜色 (默认: [0.2 0.4 0.8])
%           'Grid'     - 是否显示网格 (默认: 'on')
%           'FigureName'- 图形窗口名称 (默认: '向量柱状图')
%           'ShowValue' - 是否在柱顶显示数值 (默认: false)
%           'ValueFormat' - 数值显示格式 (默认: '%.2f')

% 检查输入
if nargin < 1
    error('请输入向量数据');
end

% 检查向量维度
if ~isvector(x0) || length(x0) ~= 10
    error('输入必须是10维向量 (长度为10)');
end

% 确保是列向量
x0 = x0(:);

% 设置默认参数
params.Title = '向量分量柱状图';
params.XLabel = '分量索引';
params.YLabel = '值';
params.Color = [0.2 0.4 0.8];
params.Grid = 'on';
params.FigureName = '向量柱状图';
params.ShowValue = false;
params.ValueFormat = '%.2f';

% 解析用户输入的可选参数
for i = 1:2:length(varargin)
    if ischar(varargin{i})
        paramName = varargin{i};
        if i+1 <= length(varargin)
            paramValue = varargin{i+1};
            if isfield(params, paramName)
                params.(paramName) = paramValue;
            else
                warning('未知参数: %s，已忽略', paramName);
            end
        end
    end
end

% 创建图形窗口
figure('Name', params.FigureName, 'NumberTitle', 'off');

% 绘制柱状图
bar(1:10, x0, 'FaceColor', params.Color, 'EdgeColor', 'k', 'LineWidth', 1);

% 设置坐标轴标签
xlabel(params.XLabel, 'FontSize', 12, 'FontWeight', 'bold');
ylabel(params.YLabel, 'FontSize', 12, 'FontWeight', 'bold');
title(params.Title, 'FontSize', 14, 'FontWeight', 'bold');

% 设置X轴刻度
set(gca, 'XTick', 1:10);
set(gca, 'XTickLabel', arrayfun(@(x) sprintf('x%d', x), 1:10, 'UniformOutput', false));
set(gca, 'FontSize', 10);

% 显示网格
if strcmp(params.Grid, 'on')
    grid on;
    set(gca, 'GridLineStyle', '--');
    set(gca, 'GridAlpha', 0.3);
end

% 在柱顶显示数值
if params.ShowValue
    for i = 1:10
        text(i, x0(i), sprintf(params.ValueFormat, x0(i)), ...
            'HorizontalAlignment', 'center', ...
            'VerticalAlignment', 'bottom', ...
            'FontSize', 9, ...
            'FontWeight', 'bold');
    end
end

% 添加Y轴基线
if min(x0) < 0
    hold on;
    plot([0.5, 10.5], [0, 0], 'k--', 'LineWidth', 1);
    hold off;
end

% 调整坐标轴范围
ylim([min(0, min(x0)) - 0.1*(max(x0)-min(x0)), max(x0) + 0.1*(max(x0)-min(x0))]);
xlim([0.5, 10.5]);

end