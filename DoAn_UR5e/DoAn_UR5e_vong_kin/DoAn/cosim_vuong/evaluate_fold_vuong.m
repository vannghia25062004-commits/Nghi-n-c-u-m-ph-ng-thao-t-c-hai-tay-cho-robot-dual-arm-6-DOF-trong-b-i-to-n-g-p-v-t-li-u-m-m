function R = evaluate_fold_vuong(vtx, t, P)
% Danh gia 1 lan gap doi vai vuong: sai so hai goc (dinh gan diem kep that nhat) so voi dich ly tuong, < 40 mm la dat.
%   vtx : N x 3nv (vi tri dinh theo thoi gian);  t : N x 1;  P : struct tu plan_ao.mat
v2 = reshape(vtx(end,:),3,[]).';
tl_ = P.tgt_l1(:).'; tr_ = P.tgt_r1(:).';
% dich THAT cua ke hoach do may chu camera ghi (live\targets.txt): x_l y_l x_r y_r idx_l idx_r; chi dung khi cung dinh voi dinh dang cham
try
    tf_ = fullfile(fileparts(mfilename('fullpath')),'live','targets.txt');
    if exist(tf_,'file') == 2
        w_ = sscanf(fileread(tf_),'%f').';
        if numel(w_) >= 6 && w_(5) == P.idx_l1 && w_(6) == P.idx_r1, tl_ = w_(1:2); tr_ = w_(3:4); end
    end
catch, end
R.err_l_mm = 1000*norm(v2(P.idx_l1+1,1:2) - tl_);  R.err_r_mm = 1000*norm(v2(P.idx_r1+1,1:2) - tr_);
R.finite = all(isfinite(vtx(:)));
R.ok = R.finite && max(R.err_l_mm,R.err_r_mm) < 40;
fprintf('Goc trai %.1f mm, goc phai %.1f mm (nguong 40 mm)\n',R.err_l_mm,R.err_r_mm);
if R.ok, disp('VAI GAP DOI DUNG TREN SIMULINK (BiFold doc anh camera)'); else, disp('KHONG DAT'); end
end
