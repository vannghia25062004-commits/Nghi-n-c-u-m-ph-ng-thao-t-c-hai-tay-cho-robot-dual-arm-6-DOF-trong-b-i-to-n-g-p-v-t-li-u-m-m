function [tau_total, tau_load, info] = torque_load(tt, tau_arm, ub, qm, P, varargin)
% TORQUE_LOAD  Mo-men khop do TAI (vai, hoac vat nang them) ma Simscape khong tinh.
%
%   tau_total = tau_arm + tau_load,   tau_load = J(q)' * F     (tinh tinh: bo qua quan tinh cua tai)
%
%   tt      : N x 1 thoi gian (s)
%   tau_arm : N x 12 mo-men Simscape (Actuator Torque) cua rieng canh tay
%   ub      : N x 6   luc ban kep keo vai [u_trai(3), u_phai(3)] (N, he the gioi) = luc tay tac dung len vai (bead_pd)
%   qm      : N x 12  goc khop do duoc (rad), thu tu khop nhu build_cosim: [trai(1..6), phai(1..6)]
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
