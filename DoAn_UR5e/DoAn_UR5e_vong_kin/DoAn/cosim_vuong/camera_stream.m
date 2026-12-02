function ready = camera_stream(t, v, qm, st, folds, t0)
% Goi tu camera_plan (extrinsic), moi DT_FRAME mo phong: gui 1 khung hinh cho may chu (neu may chu da xu ly xong khung truoc).
% KHONG cho ket qua => khong lam dung mo phong. ready = 1 khi may chu da co ke hoach (resp.ok).
d = fullfile(fileparts(mfilename('fullpath')),'live'); if ~exist(d,'dir'), mkdir(d); end
drawnow limitrate;
checkGuiStop(d);
persistent tImg
if isempty(tImg) || t < 0.1, tImg = 0; end
if t < 0.1                                    % bat dau lan chay moi: bo ket qua cu con sot
    if exist(fullfile(d,'resp.ok'),'file'), delete(fullfile(d,'resp.ok')); end
    if exist(fullfile(d,'resp.mat'),'file'), delete(fullfile(d,'resp.mat')); end
end
ready = 0;
if t >= 0.5                                   % may chu camera chet / treo -> bao loi, dung mo phong (khong cho vo han)
    da_ = dir(fullfile(d,'alive.txt'));
    if isempty(da_) || (now - da_(1).datenum)*86400 > 30
        error('May chu camera khong phan hoi (>30 s): cua so "May chu camera BiFold" da dong hoac bi loi. Mo phong dung.');
    end
end
if t < 0.1 && exist(fullfile(d,'planning.flag'),'file'), delete(fullfile(d,'planning.flag')); end
if st == 0 && exist(fullfile(d,'planning.flag'),'file')       % may chu dang lap ke hoach (co the vai phut): DUNG mo phong cho den khi co ke hoach
    fprintf('[Camera] t_mo_phong = %.1f s: may chu dang lap ke hoach, Simulink DUNG cho...\n', t);
    tmark('Simulink: DUNG cho may chu lap ke hoach',t);
    tw_ = tic;
    while ~exist(fullfile(d,'resp.ok'),'file') && toc(tw_) < 3000
        pause(0.05);
        checkGuiStop(d);
        da_ = dir(fullfile(d,'alive.txt'));
        if isempty(da_) || (now - da_(1).datenum)*86400 > 30, error('May chu camera ngung phan hoi khi dang lap ke hoach (>30 s). Mo phong dung.'); end
    end
    if ~exist(fullfile(d,'resp.ok'),'file'), error('Lap ke hoach qua 50 phut: dung.'); end
    tmark('Simulink: da co ke hoach, chay tiep',t);
end
if exist(fullfile(d,'resp.ok'),'file'), ready = 1; end        % st = 0: ke hoach moi; st = 1: ban sua quy dao (vong kin)
if ~exist(fullfile(d,'frame.ok'),'file')
    row = [t, st, folds, double(v(:)).', double(qm(:)).'*180/pi, t0];      % cot cuoi: thoi diem bat dau doc bang Q (de may chu biet mau hien tai)
    dlmwrite(fullfile(d,'frame.csv'), row, 'precision','%.8f');
    fclose(fopen(fullfile(d,'frame.ok'),'w'));
end
% Video camera hien o cua so Python (camera_server.py), KHONG ve figure MATLAB de giam tai.
end

function checkGuiStop(d)
tokenFile = fullfile(d,'gui_run_token.txt');
if exist(tokenFile,'file') == 2 && strcmp(strtrim(fileread(tokenFile)),'STOP')
    error('UR5e:UserStop','Nguoi dung da dung mo phong.');
end
end
