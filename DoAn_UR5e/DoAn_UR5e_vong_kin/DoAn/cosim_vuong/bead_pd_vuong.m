function u = bead_pd_vuong(p, g, qw, c, K, grp)
%#codegen
% Khoi MATLAB Function: dieu khien nb hat kep (moi hat giu 1 dinh ao), bat/tat theo co g.
%   p   (6x1)    = [TCP_trai; TCP_phai] (m, the gioi)   <- fk_tcp, tu goc khop DO TU Simscape
%   g   (4x1)    = [gl1; gr1; gl2; gr2]  1 = nhom hat do dang keo (tay trai/phai, lan gap 1/2)
%   qw  (6nb x1) = [vi tri 3nb ; van toc 3nb] cua cac hat (cam bien MuJoCo)
%   c   (3nb x1) = vi tri goc cua cac hat
%   K   (2x1)    = [Kp; Kd]  (moi hat)
%   grp (2nb x1) = [nhom (1..4) cua tung hat ; tay (1 = trai, 2 = phai) cua tung hat]
persistent off gp
nb = numel(c) / 3;
if isempty(off), off = zeros(3*nb,1); gp = zeros(nb,1); end
q = qw(1:3*nb);  w = qw(3*nb+1:6*nb);
u = zeros(3*nb,1);
for b = 1:nb
    i   = 3*(b-1) + (1:3);
    sd  = double(grp(nb+b));
    tcp = p(3*(sd-1) + (1:3));
    on  = g(int32(grp(b))) > 0.5;
    if on && gp(b) < 0.5                       % canh len: ghi lech ban dau giua hat va TCP
        off(i) = (c(i) + q(i)) - tcp;
    end
    if on
        tgt  = tcp + off(i) - c(i);
        u(i) = K(1)*(tgt - q(i)) - K(2)*w(i);
    end
    gp(b) = double(on);
end
end
