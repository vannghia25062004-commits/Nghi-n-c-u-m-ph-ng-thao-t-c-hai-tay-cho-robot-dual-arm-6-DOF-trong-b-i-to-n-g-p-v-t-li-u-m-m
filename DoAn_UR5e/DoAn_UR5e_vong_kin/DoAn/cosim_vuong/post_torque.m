function post_torque(tau_ts, ubead_ts, qmeas_ts, P, outDir)
% POST_TORQUE  Xu ly mo-men sau khi mo phong ket thuc: ve do thi 12 khop (+ tai vai), ghi cosim_torque.mat / .png / .csv.
%   Duoc goi tu dong boi StopFcn cua UR5e_cosim_live.slx (nen chi can bam Run tren file .slx),
%   va cung co the goi tay:  post_torque(tau, ubead, qmeas, load('plan_half.mat'), pwd)
%   Cac tham so la timeseries do To Workspace ghi ra (tau, ubead, qmeas). ubead / qmeas co the bo ([]) neu khong tinh tai vai.
%   (Chua kiem thu tren MATLAB that.)
order = [strcat({'1','2','3','4','5','6'},'_l'), strcat({'1','2','3','4','5','6'},'_r')];
tt = tau_ts.Time(:);
tau = squeeze(tau_ts.Data); if size(tau,1) ~= numel(tt), tau = tau.'; end
dec_ = max(1, round(0.05 / median(diff(tt))));               % giam mau con 20 Hz (nhanh hon ~5 lan, do thi khong doi)
keep_ = 1:dec_:numel(tt); tt = tt(keep_); tau = tau(keep_,:);
tau_load = zeros(size(tau)); tau_total = tau; linfo = struct('sign',1,'dot',NaN);
if nargin >= 3 && ~isempty(ubead_ts) && ~isempty(qmeas_ts)
    try
        ub = squeeze(ubead_ts.Data); if size(ub,1) ~= numel(ubead_ts.Time), ub = ub.'; end
        qm = squeeze(qmeas_ts.Data); if size(qm,1) ~= numel(qmeas_ts.Time), qm = qm.'; end
        if size(ub,2) ~= 6                       % ubead = luc PD cua TUNG hat (3*nb) -> cong theo tay thanh [trai(3), phai(3)]
            PV = load(fullfile(outDir,'plan_vuong.mat')); sd = PV.bead_side(PV.bead_group(:)); sd = sd(:);
            nb_ = size(ub,2)/3; ub6 = zeros(size(ub,1),6);
            for b_ = 1:nb_, k_ = 3*(sd(b_)-1) + (1:3); ub6(:,k_) = ub6(:,k_) + ub(:,3*(b_-1)+(1:3)); end
            ub = ub6; 
        end
        ub = interp1(ubead_ts.Time(:),ub,tt); qm = interp1(qmeas_ts.Time(:),qm,tt);
        t_tl_ = tic; [tau_total,tau_load,linfo] = torque_load(tt,tau,ub,qm,P);
        fprintf('[Thoi gian] torque_load: %.1f s\n',toc(t_tl_));
        fprintf('Mo-men do tai vai: dinh %.2f N*m, RMS lon nhat %.2f N*m (dau quy uoc %+d)\n', ...
            max(abs(tau_load(:))), max(sqrt(mean(tau_load.^2,1))), linfo.sign);
    catch ME
        warning('Khong tinh duoc mo-men do tai vai: %s',ME.message);
    end
end
save(fullfile(outDir,'cosim_torque.mat'),'tau','tt','order','tau_load','tau_total','linfo');
assignin('base','tau_cosim',tau); assignin('base','tau_t_cosim',tt);
t_pl_ = tic; plot_torque(tt,tau,order,P,outDir,tau_load);
fprintf('[Thoi gian] ve do thi mo-men: %.1f s\n',toc(t_pl_));
end

%% ---- (gop tu plot_torque.m) ----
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

%% ---- (gop tu torque_load.m) ----
function [tau_total, tau_load, info] = torque_load(tt, tau_arm, ub, qm, P, varargin)
% TORQUE_LOAD  Mo-men khop do TAI (vai, hoac vat nang them) ma Simscape khong tinh.
%
%   tau_total = tau_arm + tau_load,   tau_load = J(q)' * F     (tinh tinh: bo qua quan tinh cua tai)
%
%   tt      : N x 1 thoi gian (s)
%   tau_arm : N x 12 mo-men Simscape (Actuator Torque) cua rieng canh tay
%   ub      : N x 6   luc ban kep keo vai [u_trai(3), u_phai(3)] (N, he the gioi) = luc tay tac dung len vai (bead_pd)
%   qm      : N x 12  goc khop do duoc (rad), thu tu khop: [trai(1..6), phai(1..6)]
%   P       : ke hoach (plan_half.mat): can P.t, P.gl, P.gr neu dung 'Payload'
%
%   Tuy chon:
%     'Payload' (kg, mac dinh 0) : them mot vat nang m*g (huong len) o MOI dau kep trong luc dang gap (g = 1). Dung de xem mo-men
%                                  khi nang vat nang hon vai (vai chi 0.288 kg nen mo-men do vai nho; UR5e: khop 1-3 toi da 150 N*m, khop 4-6 toi da 28 N*m).
%     'Sign'    ('auto' hoac +1/-1) : dau quy uoc mo-men cua Simscape so voi Jacobian. 'auto' = so khop dau voi mo-men giu trong luc
%                                  luc canh tay dung yen o dau mo phong.
%
%   Ghi chu:
%    - Luc tac dung len dau kep = -u (vai keo nguoc lai), mo-men khop de can bang: tau = J' * u (u huong len khi nang vai).
%    - Day la xap xi tinh: khong gom quan tinh cua vai/tai va luc ky sinh. Tai vai nho (0.288 kg = 2.8 N chia hai tay).
%    - (Chua kiem thu tren MATLAB that.)

ip = inputParser;
ip.addParameter('Payload', 0);
ip.addParameter('Sign', 'auto');
ip.parse(varargin{:});
o = ip.Results;

N = numel(tt);
tt = tt(:);
tau_load = zeros(N, 12);
gl = zeros(N, 1); gr = zeros(N, 1);
if o.Payload ~= 0
    gl = interp1(P.t(:), P.gl(:), tt, 'previous', 0);
    gr = interp1(P.t(:), P.gr(:), tt, 'previous', 0);
end
grav = 9.81;

J0 = [];
for n = 1:N
    q = qm(n, :).';
    J = tcp_jacobian(q);                                        % 6 x 12
    Fl = ub(n, 1:3).' + [0; 0; o.Payload * grav * (gl(n) > 0.5)];
    Fr = ub(n, 4:6).' + [0; 0; o.Payload * grav * (gr(n) > 0.5)];
    tau_load(n, 1:6)  = (J(1:3, 1:6).'  * Fl).';
    tau_load(n, 7:12) = (J(4:6, 7:12).' * Fr).';
    if n == 1, J0 = J; end
end

% ---- dau quy uoc: so khop mo-men giu trong luc luc dung yen (dau mo phong) voi mo-men giu mot luc huong len o dau kep (J' * z)
sgn = 1;
if ischar(o.Sign) || isstring(o.Sign)
    k0 = tt <= min(0.3, tt(end));
    rest = mean(tau_arm(k0, :), 1);
    zl = J0(1:3, 1:6).'  * [0; 0; 1];
    zr = J0(4:6, 7:12).' * [0; 0; 1];
    d = dot(rest(1:6), zl.') + dot(rest(7:12), zr.');
    if d < 0, sgn = -1; end
    info.dot = d;
else
    sgn = sign(o.Sign);
    info.dot = NaN;
end
tau_load = sgn * tau_load;
tau_total = tau_arm + tau_load;
info.sign = sgn;
end

function J = tcp_jacobian(q)
% Jacobian so (6 x 12) cua [TCP_trai; TCP_phai] theo 12 goc khop, bang sai phan trung tam tren fk_tcp.m
h = 1e-6;
J = zeros(6, 12);
for j = 1:12
    e = zeros(12, 1); e(j) = h;
    J(:, j) = (fk_tcp(q + e) - fk_tcp(q - e)) / (2 * h);
end
end
