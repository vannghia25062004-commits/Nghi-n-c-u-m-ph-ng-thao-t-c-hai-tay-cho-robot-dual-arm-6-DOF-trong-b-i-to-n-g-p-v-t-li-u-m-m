function plot_torque(t, tau, order, P, outDir, tau_load, winSec, worldSign)
% PLOT_TORQUE  Ve mo-men 12 khop (Actuator Torque cua Simscape), tay trai | tay phai, va in bang RMS / dinh.
%   t     : thoi gian (s), vector N x 1
%   tau   : N x 12 (cot 1..6 = tay trai, 7..12 = tay phai, thu tu khop 1..6: shoulder_pan, shoulder_lift, elbow, wrist_1, wrist_2, wrist_3)
%   order : cell 1 x 12 ten khop ('1_l','2_l',...)
%   P     : ke hoach (plan_half.mat) de danh dau thoi diem gap/tha (co the bo trong: [])
%   outDir: thu muc ghi cosim_torque.png va cosim_torque_summary.csv
%   winSec: (tuy chon) cua so trung binh truot (giay) de lam tron dao dong nhanh, mac dinh 0.2; 0 = khong loc
%
% Co the goi lai tu dong lenh sau khi chay xong:  load cosim_torque.mat; load plan_half.mat; plot_torque(tt,tau,order,load('plan_half.mat'),pwd)
%
% Luu y: mo-men nay la mo-men can thiet de canh tay Simscape di dung quy dao (trong luc + quan tinh), KHONG gom luc cua vai
% (vai khong tac dung nguoc len canh tay). (Chua kiem thu tren MATLAB that.)

if nargin < 4, P = []; end
if nargin < 5 || isempty(outDir), outDir = pwd; end
if nargin < 6, tau_load = []; end
if nargin < 7 || isempty(winSec), winSec = 0.2; end
if nargin < 8 || isempty(worldSign), worldSign = true; end   % true: ve mo-men theo TRUC THE GIOI (tay trai la anh guong nen khop 1, 5, 6 cua tay trai quay nguoc chieu tay phai -> doi dau)
if ~isempty(tau_load) && size(tau_load,1) ~= numel(t), tau_load = tau_load.'; end
hasLoad = ~isempty(tau_load) && any(tau_load(:) ~= 0);
if size(tau, 1) ~= numel(t), tau = tau.'; end
t = t(:);
if worldSign
    sw = ones(1, 12); sw([1 5 6]) = -1;                   % tay trai: truc khop 1 (-z), 5 (-x), 6 (-z) nguoc voi tay phai trong he the gioi
    tau = tau .* sw;
    if ~isempty(tau_load), tau_load = tau_load .* sw; end
end

% ---- lam tron: trung binh truot (dao dong nhanh la do chuoi hat vai PD / va cham, khong phai mo-men that cua canh tay)
dt = median(diff(t)); nw = max(1, round(winSec / dt));
sm = @(x) movavg_(x, nw);
tauF = sm(tau);
if hasLoad, totF = sm(tau + tau_load); tauRaw = tau + tau_load; else, totF = []; tauRaw = tau; end

fig = figure('Name', 'Mo-men 12 khop (Simscape)', 'Color', 'w', 'Position', [40 40 1300 900]);
tl = tiledlayout(fig, 6, 2, 'TileSpacing', 'compact', 'Padding', 'compact');
title(tl, sprintf('Mo-men khop (trung binh truot %.2f s) - xanh: canh tay, do: canh tay + tai vai, hong nhat: tin hieu tho - trai: tay trai, phai: tay phai', winSec));

ev = [];                                           % thoi diem gap / tha
if ~isempty(P) && isfield(P, 'gl') && isfield(P, 't')
    try
        ie = find(diff(P.gl(:)) ~= 0);
        ev = P.t(ie + 1);
    catch
        ev = [];
    end
end

% ten khop UR5e va mo-men toi da cua khop (N*m) theo tai lieu Universal Robots: khop 1-3 (co 3) 150, khop 4-6 (co 1) 28
jn = {'shoulder\_pan', 'shoulder\_lift', 'elbow', 'wrist\_1', 'wrist\_2', 'wrist\_3'};
tauMax6 = [150 150 150 28 28 28];
tauMax = [tauMax6, tauMax6];

for r = 1:6
    for c = 1:2
        k = (c - 1) * 6 + r;
        nexttile(tl, (r - 1) * 2 + c);
        if hasLoad
            plot(t, tauRaw(:, k), 'Color', [1 0.75 0.75], 'LineWidth', 0.5); grid on; hold on;   % tho (co rung)
            plot(t, tauF(:, k), 'b', 'LineWidth', 1.5);                                         % canh tay, da lam tron
            plot(t, totF(:, k), 'r', 'LineWidth', 1.5);                                         % canh tay + vai, da lam tron
        else
            plot(t, tau(:, k), 'Color', [0.7 0.8 1], 'LineWidth', 0.5); grid on; hold on;
            plot(t, tauF(:, k), 'b', 'LineWidth', 1.5);
        end
        for e = 1:numel(ev)
            xline(ev(e), '--', 'Color', [0.5 0.5 0.5]);
        end
        hold off;
        if c == 1, side = 'trai'; else, side = 'phai'; end
        title(sprintf('Tay %s - khop %s', side, jn{r}), 'FontSize', 9);
        ylabel('N*m');
        if r == 6, xlabel('t (s)'); end
        xlim([t(1) t(end)]);
    end
end

try
    exportgraphics(fig, fullfile(outDir, 'cosim_torque.png'), 'Resolution', 150);
catch
    saveas(fig, fullfile(outDir, 'cosim_torque.png'));
end

% ---- bang tom tat
rmsv = sqrt(mean(tauF .^ 2, 1)).';
[pk, ip] = max(abs(tauF), [], 1);
pk = pk.'; tpk = t(ip(:));
name = cell(12, 1);
for k = 1:12
    name{k} = ['khop_' order{k}];
end
T = table(name, rmsv, pk, tpk, 'VariableNames', {'khop', 'tau_RMS_Nm', 'tau_dinh_Nm', 't_dinh_s'});
T.gioi_han_UR5e_Nm = tauMax(:);
T.dinh_tren_gioi_han_pct = 100 * pk ./ tauMax(:);
if hasLoad
    T.tong_RMS_Nm = sqrt(mean(totF .^ 2, 1)).';
    T.tong_dinh_Nm = max(abs(totF), [], 1).';
    T.tong_dinh_tho_Nm = max(abs(tauRaw), [], 1).';      % dinh cua tin hieu tho (bi day len boi rung)
    T.tai_dinh_Nm = max(abs(sm(tau_load)), [], 1).';
end
disp(T);
try
    writetable(T, fullfile(outDir, 'cosim_torque_summary.csv'));
catch
end
fprintf('Da ghi %s va %s\n', fullfile(outDir, 'cosim_torque.png'), fullfile(outDir, 'cosim_torque_summary.csv'));
end

function y = movavg_(x, n)
% trung binh truot can giua theo cot, mep co cua so thu nho lai (khong can toolbox)
if n <= 1, y = x; return; end
N = size(x, 1); y = zeros(size(x));
c = [zeros(1, size(x, 2)); cumsum(x, 1)];
h1 = floor(n / 2); h2 = n - h1 - 1;
for i = 1:N
    a = max(1, i - h1); b = min(N, i + h2);
    y(i, :) = (c(b + 1, :) - c(a, :)) / (b - a + 1);
end
end
