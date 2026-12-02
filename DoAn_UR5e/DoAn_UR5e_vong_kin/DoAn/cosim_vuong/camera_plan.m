function [q, grip, g] = camera_plan(t, v, qm, qh)
%#codegen
% KHOI CAMERA TRONG VONG LAP (MATLAB Function trong Simulink).
%   t  : thoi gian mo phong (s)
%   v  : 243 gia tri = toa do (x,y,z) cua 81 dinh vai DANG MO PHONG (cam bien MuJoCo)
%   qm : 12 goc khop do duoc cua 2 tay (rad)
%   qh : 12 goc khop (do) o tu the cho
% Cu moi DT_FRAME (0,1 s) mo phong, khoi gui 1 KHUNG HINH (81 dinh vai + goc khop) cho may chu camera_server.py: may chu dung camera chup, hien video
% trong cua so "Camera + BiFold", chay BiFold tren moi khung. Khi thay vai DUNG YEN va diem BiFold on dinh, may chu lap ke hoach va tra ve;
% luc do hai tay bat dau gap (khong con moc thoi gian co dinh). Mo phong KHONG bi dung trong luc cho: tay giu tu the cho.
% Nang cap gap lan 2: dat MAX_FOLDS = 2 (sau lan 1 khoi tro ve che do quan sat) va them ho tro lan 2 o camera_server.py (MAX_FOLDS_SERVER).
coder.extrinsic('camera_stream','camera_fetch','camera_update','camera_stop');
NMAX = 2200; DTP = 0.02; DT_FRAME = 0.1; MAX_FOLDS = 1;
% MO HINH THUC THI CUA ROBOT THAT (EXEC_ON = 1): co cau chap hanh khong bam lenh tuc thi va hieu chuan khong hoan hao.
%   q_thuc = loc tre bac 1 (hang so thoi gian EXEC_TAU) cua q_lenh + lech goc khop co dinh EXEC_DQ (DO).
%   Python (vong_kin.ExecModel) dung CUNG cong thuc. EXEC_ON = 0: ly tuong nhu ban cu (tay chay dung lenh).
EXEC_ON = 1; EXEC_TAU = 0.05;
EXEC_DQ = [0.8; -0.6; 0.5; 0.3; -0.4; 0.5;  -0.7; 0.5; -0.9; -0.3; 0.6; -0.4];
persistent st Q G GR n t0 tnext folds tend qf tprev
if isempty(st)
    qf = zeros(12,1); tprev = -1;
    st = 0; Q = zeros(NMAX,12); G = zeros(NMAX,4); GR = zeros(NMAX,2); n = 1; t0 = 0; tnext = 0; folds = 0; tend = -1;
end
if t >= tnext
    tnext = t + DT_FRAME;
    ready = 0;
    ready = camera_stream(t, v, qm, st, folds, t0);
    if st == 0 && ready > 0.5
        Q2 = zeros(NMAX,12); G2 = zeros(NMAX,4); GR2 = zeros(NMAX,2); n2 = 1;
        [Q2, G2, GR2, n2] = camera_fetch();
        Q = Q2; G = G2; GR = GR2; n = n2; st = 1; t0 = t;
    elseif st == 1 && ready > 0.5
        % VONG KIN: may chu gui BAN SUA quy dao (cung do dai n) khi tay dang gap; thay bang moi, KHONG doi t0 va StopTime
        Q2 = zeros(NMAX,12); G2 = zeros(NMAX,4); GR2 = zeros(NMAX,2); n2 = 1;
        [Q2, G2, GR2, n2] = camera_update();
        if n2 == n, Q = Q2; G = G2; GR = GR2; end
    end
end
if st == 1 && (t - t0)/DTP + 1 >= n
    folds = folds + 1; st = 2;
    if folds < MAX_FOLDS, st = 0; else, tend = t + 2; end        % quay lai quan sat de gap tiep; het lan gap cuoi: dung mo phong sau 2 s
end
if st == 2 && tend > 0 && t >= tend
    tend = -1;
    camera_stop();                           % dung mo phong ngay khi tay gap xong (khong chay tiep cho du StopTime)
end
if st == 0 && folds == 0
    q = qh(:); grip = [0.025; 0.025]; g = zeros(4,1);
elseif st == 0
    q = Q(n,:).'; grip = GR(n,:).'; g = zeros(4,1);
else
    k = (t - t0)/DTP + 1;
    if k > n, k = n; end
    k0 = floor(k); k1 = min(k0+1, n); f = k - k0;
    q = ((1-f)*Q(k0,:) + f*Q(k1,:)).';
    grip = ((1-f)*GR(k0,:) + f*GR(k1,:)).';
    g = G(k0,:).';
end
if EXEC_ON > 0
    if tprev < 0, qf = q; tprev = t; end
    dtq = max(t - tprev, 0); tprev = t;
    qf = qf + (q - qf) * (1 - exp(-dtq/EXEC_TAU));
    q = qf + EXEC_DQ;
end
end
