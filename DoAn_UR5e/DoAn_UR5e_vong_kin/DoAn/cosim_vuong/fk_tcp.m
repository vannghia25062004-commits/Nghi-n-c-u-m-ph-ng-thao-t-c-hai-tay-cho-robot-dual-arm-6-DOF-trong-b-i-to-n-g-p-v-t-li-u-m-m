function p = fk_tcp(q)
%#codegen
% Dong hoc thuan TCP cua hai tay UR5e, cong thuc giong ur_kin.fk_chain (Python/MuJoCo), he toa do the gioi.
%   q (12x1) = [ql(1..6); qr(1..6)] rad: shoulder_pan, shoulder_lift, elbow, wrist_1, wrist_2, wrist_3
%   p (6x1)  = [TCP_trai; TCP_phai] (m)
% Hang so (than de, T co dinh giua cac link, truc khop, TCP) duoc SINH TU DONG tu ur_dual.xml bang export_ur_model.py, khong sua tay.
p = zeros(6,1);
for s = 1:2
    [Tf, ax, id, tcp] = chain_data(s);
    T = eye(4);
    for k = 1:size(Tf,3)
        T = T * Tf(:,:,k);
        if id(k) > 0
            T = T * rotz_axis(ax(:,k), q(6*(s-1) + id(k)));
        end
    end
    pp = T * [tcp; 1];
    p(3*(s-1)+(1:3)) = pp(1:3);
end
end

function R = rotz_axis(a, th)
K = [0 -a(3) a(2); a(3) 0 -a(1); -a(2) a(1) 0];
R = eye(4);
R(1:3,1:3) = eye(3) + sin(th)*K + (1-cos(th))*(K*K);
end

function [Tf, ax, id, tcp] = chain_data(s)
Tf = zeros(4,4,8); ax = zeros(3,8); id = zeros(1,8); tcp = zeros(3,1);
if s == 1
    Tf(:,:,1) = [1 -0 0 0.05; 0 1 -0 0.5; 0 0 1 0; 0 0 0 1];
    id(1) = 0;
    Tf(:,:,2) = [1 0 0 0; 0 1 0 -0; 0 0 1 0.163; 0 0 0 1];
    ax(:,2) = [-0; 0; -1];
    id(2) = 1;
    Tf(:,:,3) = [0 0 1 0; -0 1 0 -0.138; -1 -0 0 0; 0 0 0 1];
    ax(:,3) = [-0; 1; -0];
    id(3) = 2;
    Tf(:,:,4) = [1 0 0 0; 0 1 0 0.131; 0 0 1 0.425; 0 0 0 1];
    ax(:,4) = [-0; 1; -0];
    id(4) = 3;
    Tf(:,:,5) = [0 0 1 0; -0 1 0 -0; -1 -0 0 0.392; 0 0 0 1];
    ax(:,5) = [-0; 1; -0];
    id(5) = 4;
    Tf(:,:,6) = [1 0 0 0; 0 1 0 -0.127; 0 0 1 0; 0 0 0 1];
    ax(:,6) = [-0; 0; -1];
    id(6) = 5;
    Tf(:,:,7) = [1 0 0 0; 0 1 0 -0; 0 0 1 0.1; 0 0 0 1];
    ax(:,7) = [-0; 1; -0];
    id(7) = 6;
    Tf(:,:,8) = [1 -0 0 0; 0 0 -1 -0.1; 0 1 0 0; 0 0 0 1];
    id(8) = 0;
    tcp = [0; 0; 0.13];
end
if s == 2
    Tf(:,:,1) = [1 0 0 0.05; 0 1 0 -0.5; 0 0 1 0; 0 0 0 1];
    id(1) = 0;
    Tf(:,:,2) = [1 0 0 0; 0 1 0 0; 0 0 1 0.163; 0 0 0 1];
    ax(:,2) = [0; 0; 1];
    id(2) = 1;
    Tf(:,:,3) = [0 0 1 0; 0 1 0 0.138; -1 0 0 0; 0 0 0 1];
    ax(:,3) = [0; 1; 0];
    id(3) = 2;
    Tf(:,:,4) = [1 0 0 0; 0 1 0 -0.131; 0 0 1 0.425; 0 0 0 1];
    ax(:,4) = [0; 1; 0];
    id(4) = 3;
    Tf(:,:,5) = [0 0 1 0; 0 1 0 0; -1 0 0 0.392; 0 0 0 1];
    ax(:,5) = [0; 1; 0];
    id(5) = 4;
    Tf(:,:,6) = [1 0 0 0; 0 1 0 0.127; 0 0 1 0; 0 0 0 1];
    ax(:,6) = [0; 0; 1];
    id(6) = 5;
    Tf(:,:,7) = [1 0 0 0; 0 1 0 0; 0 0 1 0.1; 0 0 0 1];
    ax(:,7) = [0; 1; 0];
    id(7) = 6;
    Tf(:,:,8) = [1 0 0 0; 0 0 1 0.1; 0 -1 0 0; 0 0 0 1];
    id(8) = 0;
    tcp = [0; 0; 0.13];
end
end
