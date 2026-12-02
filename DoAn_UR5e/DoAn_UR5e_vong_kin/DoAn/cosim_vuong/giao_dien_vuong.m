%% 
function giao_dien_vuong()
% GIAO_DIEN_VUONG  Bang dieu khien (giao dien hien dai, uifigure) - gap vai doi UR5e: Simulink + MuJoCo + camera + BiFold.
%   - Nhap vi tri vai (thanh truot / go so / mau co san) + cau lenh BiFold, bam "GAP VAI".
%   - Hien ro mang dang dung (BiFold goc SigLIP hay U-Net), anh camera co 4 diem kep/tha + heatmap, ket qua, mo-men.
%   - Lan dau tao UR5e_cosim_live.slx; cac lan sau chi thay ke hoach + vi tri vai.
%   - Trong luc Simulink dang chay MATLAB ban nen anh trong bang nay chi cap nhat sau khi chay xong;
%     video truc tiep xem o cua so "Camera + BiFold (video truc tiep)" cua may chu camera.
%   Can MATLAB >= R2018b (uigridlayout); ban cu hon tu dong dung giao_dien_vuong_co_dien.m.
if isempty(which('uigridlayout')), giao_dien_vuong_co_dien(); return; end
PYTHON = 'python';                                    % lenh/duong dan python co torch, mujoco, scipy, opencv
root = fileparts(mfilename('fullpath')); DOAN = fileparts(root); live = fullfile(root,'live');

% ---- bang mau
BG = [0.93 0.94 0.96]; CARD = [1 1 1]; NAVY = [0.09 0.17 0.33]; GREEN = [0.13 0.55 0.25]; ORANGE = [0.88 0.42 0.05];
GREY = [0.50 0.52 0.56]; RED = [0.80 0.15 0.15]; TXT = [0.12 0.14 0.18];
lim = struct('dx',[-0.05 0.05],'dy',[-0.10 0.10],'yaw',[-10 10]); def = struct('dx',0.03,'dy',0,'yaw',-4);
logLines = {}; lastViewTime = 0; busy = false; stopRequested = false; sceneProcess = []; tmr = [];

fig = uifigure('Name','Gap vai doi UR5e - camera + BiFold','Position',[60 40 1200 780],'Color',BG,'CloseRequestFcn',@onClose);
G = uigridlayout(fig,[2 1]); G.RowHeight = {58,'1x'}; G.ColumnWidth = {'1x'}; G.Padding = [0 0 0 0]; G.RowSpacing = 0;

% ================= tieu de =================
H = uipanel(G,'BackgroundColor',NAVY,'BorderType','none');
HG = uigridlayout(H,[1 2]); HG.ColumnWidth = {'1x',470}; HG.Padding = [18 8 14 8];
uilabel(HG,'Text','GAP VAI DOI   |   Universal Robots UR5e   |   Simulink + MuJoCo + BiFold','FontSize',20,'FontWeight','bold','FontColor','w');
badge = uilabel(HG,'Text','May chu camera: chua chay','FontSize',14,'FontWeight','bold','FontColor','w','BackgroundColor',GREY,'HorizontalAlignment','center');

% ================= than =================
B = uigridlayout(G,[1 2]); B.ColumnWidth = {390,'1x'}; B.Padding = [14 14 14 14]; B.ColumnSpacing = 14; B.BackgroundColor = BG;

% ---------- cot trai ----------
L = uigridlayout(B,[4 1]); L.RowHeight = {268,99,128,'1x'}; L.Padding = [0 0 0 0]; L.RowSpacing = 12; L.BackgroundColor = BG;

% 1. vi tri vai
c1 = uipanel(L,'Title','  1. Vi tri tam vai tren ban','BackgroundColor',CARD,'FontWeight','bold','FontSize',13);
g1 = uigridlayout(c1,[5 3]); g1.RowHeight = {46,46,46,30,30}; g1.ColumnWidth = {62,'1x',78}; g1.Padding = [12 6 12 8]; g1.RowSpacing = 4; g1.BackgroundColor = CARD;
key = {'dx','dy','yaw'}; nm = {'dx (m)','dy (m)','yaw (do)'}; sl = cell(1,3); ed = cell(1,3);
for k = 1:3
    r = lim.(key{k}); v = def.(key{k});
    uilabel(g1,'Text',nm{k},'FontSize',13,'FontColor',TXT);
    sl{k} = uislider(g1,'Limits',r,'Value',v,'MajorTicks',[r(1) 0 r(2)],'MinorTicks',[],'ValueChangedFcn',@(s,~) slMoved(k));
    ed{k} = uieditfield(g1,'numeric','Value',v,'FontSize',13,'HorizontalAlignment','center','ValueDisplayFormat','%.3g','ValueChangedFcn',@(s,~) edTyped(k));
end
uilabel(g1,'Text','Vi tri:','FontSize',13,'FontColor',TXT);
ddPre = uidropdown(g1,'Items',{'Mac dinh (0.03, 0, -4)','Lech nhe (0.03, 0.05, 7)','Xa (0.05, 0.10, 10)','Ngau nhien trong vung'},'ItemsData',1:4,'Value',1,'FontSize',12,'ValueChangedFcn',@preset);
ddPre.Layout.Column = [2 3];
uilabel(g1,'Text','Mau vai:','FontSize',13,'FontColor',TXT);
colNames = {'Do (mac dinh)','Trang','Den','Xanh la','Xanh duong','Vang','Xam','Ngau nhien'};
colRGB = [0.85 0.2 0.2; 1 1 1; 0.03 0.03 0.03; 0.1 0.8 0.2; 0.1 0.2 0.9; 1 0.9 0.1; 0.5 0.5 0.5; 0 0 0];
ddCol = uidropdown(g1,'Items',colNames,'ItemsData',1:8,'Value',1,'FontSize',12);
ddCol.Layout.Column = [2 3];

% 2. cau lenh
c2 = uipanel(L,'Title','  2. Cau lenh cho BiFold (tieng Anh)','BackgroundColor',CARD,'FontWeight','bold','FontSize',13);
g2 = uigridlayout(c2,[2 1]); g2.RowHeight = {30,30}; g2.Padding = [12 6 12 6]; g2.RowSpacing = 4; g2.BackgroundColor = CARD;
kvec_ = [0 2 1 3]; kmap_ = @(i) kvec_(i);   % o dropdown 1..4 -> k: 0 tren-xuong, 2 duoi-len, 1 trai-phai, 3 phai-trai
phr = {'fold the cloth in half from the top edge to the bottom edge', ...
       'fold the cloth in half from the bottom edge to the top edge', ...
       'fold the cloth in half from the left edge to the right edge', ...
       'fold the cloth in half from the right edge to the left edge'};
ddCmd = uidropdown(g2,'Items',{'Huong 1: tu canh tren xuong canh duoi (gan -> xa)','Huong 2: tu canh duoi len (xa -> gan)','Huong 3: tu trai sang phai','Huong 4: tu phai sang trai'},'ItemsData',1:4,'Value',1,'FontSize',12,'ValueChangedFcn',@cmdPick);
edCmd = uieditfield(g2,'text','Value',phr{1},'FontSize',12);

% 3. dieu khien
c3 = uipanel(L,'Title','  3. Dieu khien','BackgroundColor',CARD,'FontWeight','bold','FontSize',13);
g3 = uigridlayout(c3,[2 3]); g3.RowHeight = {'1x',32}; g3.ColumnWidth = {'1x','1x','1x'}; g3.Padding = [12 8 12 8]; g3.RowSpacing = 8; g3.ColumnSpacing = 8; g3.BackgroundColor = CARD;
btnGo = uibutton(g3,'push','Text','GAP VAI','FontSize',20,'FontWeight','bold','FontColor','w','BackgroundColor',GREEN,'ButtonPushedFcn',@go);
btnGo.Layout.Row = 1; btnGo.Layout.Column = [1 2];
btnStop = uibutton(g3,'push','Text','DUNG MO PHONG','FontSize',12,'FontWeight','bold', ...
    'FontColor','w','BackgroundColor',RED,'Enable','off','ButtonPushedFcn',@requestStop);
btnStop.Layout.Row = 1; btnStop.Layout.Column = 3;
aux = uibutton(g3,'push','Text','Lam moi anh','FontSize',12,'ButtonPushedFcn',@(~,~) refresh(true)); aux.Layout.Row = 2; aux.Layout.Column = 1;
aux = uibutton(g3,'push','Text','Xem mo-men','FontSize',12,'ButtonPushedFcn',@showTorque); aux.Layout.Row = 2; aux.Layout.Column = 2;
aux = uibutton(g3,'push','Text','Mo thu muc','FontSize',12,'ButtonPushedFcn',@(~,~) openFolder()); aux.Layout.Row = 2; aux.Layout.Column = 3;

% 4. mang dang dung
c4 = uipanel(L,'Title','  4. Mang nhan dien dang dung','BackgroundColor',CARD,'FontWeight','bold','FontSize',13);
g4 = uigridlayout(c4,[1 1]); g4.Padding = [10 6 10 6]; g4.BackgroundColor = CARD;
mdl = uitextarea(g4,'Value',{'(may chu camera chua chay)'},'Editable','off','FontSize',12,'BackgroundColor',CARD,'FontColor',GREY);

% ---------- cot phai ----------
Rg = uigridlayout(B,[3 1]); Rg.RowHeight = {'1x',92,150}; Rg.Padding = [0 0 0 0]; Rg.RowSpacing = 12; Rg.BackgroundColor = BG;

c5 = uipanel(Rg,'Title','  Camera + BiFold (anh moi nhat)','BackgroundColor',CARD,'FontWeight','bold','FontSize',13);
g5 = uigridlayout(c5,[1 1]); g5.Padding = [4 4 4 4]; g5.BackgroundColor = CARD;
ax = uiaxes(g5); ax.Visible = 'off'; ax.XTick = []; ax.YTick = []; ax.Color = CARD;
text(ax,0.5,0.5,sprintf('Chua co anh.\nBam GAP VAI (hoac "Lam moi anh" khi may chu camera dang chay).'),'HorizontalAlignment','center','Color',GREY,'FontSize',14);
ax.XLim = [0 1]; ax.YLim = [0 1];

% the ket qua
KP = uigridlayout(Rg,[1 4]); KP.ColumnWidth = {'1x','1x','1x','1x'}; KP.Padding = [0 0 0 0]; KP.ColumnSpacing = 12; KP.BackgroundColor = BG;
kRes = kpi(KP,'KET QUA');  kL = kpi(KP,'GOC TRAI (mm)');  kR = kpi(KP,'GOC PHAI (mm)');  kT = kpi(KP,'MO-MEN DINH (N*m)');

c7 = uipanel(Rg,'Title','  Nhat ky','BackgroundColor',CARD,'FontWeight','bold','FontSize',13);
g7 = uigridlayout(c7,[1 1]); g7.Padding = [6 4 6 6]; g7.BackgroundColor = CARD;
lst = uitextarea(g7,'Value',{'San sang.'},'Editable','off','FontName','Consolas','FontSize',11);

addlog('San sang. Nhap vi tri vai roi bam GAP VAI.');
tmr = timer('ExecutionMode','fixedSpacing','Period',1.5,'BusyMode','drop','TimerFcn',@(~,~) refresh(false));
start(tmr); refresh(true);

    % ================= ham phu =================
    function lab = kpi(parent,title)
        p = uipanel(parent,'BackgroundColor',CARD,'BorderType','line');
        gg = uigridlayout(p,[2 1]); gg.RowHeight = {20,'1x'}; gg.Padding = [8 6 8 6]; gg.RowSpacing = 0; gg.BackgroundColor = CARD;
        uilabel(gg,'Text',title,'FontSize',11,'FontColor',GREY,'FontWeight','bold','HorizontalAlignment','center');
        lab = uilabel(gg,'Text','-','FontSize',26,'FontWeight','bold','FontColor',GREY,'HorizontalAlignment','center');
    end
    function addlog(s)
        logLines{end+1} = sprintf('%s  %s',datestr(now,'HH:MM:SS'),s);
        if numel(logLines) > 200, logLines(1:end-200) = []; end
        if isvalid(lst)
            lst.Value = logLines; try, scroll(lst,'bottom'); catch, end
            drawnow limitrate;
        end
    end
    function cmdPick(s,~)
        edCmd.Value = phr{s.Value};
    end
    function slMoved(k)
        v = sl{k}.Value; if k == 3, v = round(v*10)/10; else, v = round(v*1000)/1000; end
        ed{k}.Value = v;
    end
    function edTyped(k)
        v = ed{k}.Value; r = lim.(key{k});
        sl{k}.Value = min(max(v,r(1)),r(2));
    end
    function preset(s,~)
        switch s.Value
            case 1, v = [0.03 0 -4];
            case 2, v = [0.03 0.05 7];
            case 3, v = [0.05 0.10 10];
            otherwise, v = [lim.dx(1)+rand*diff(lim.dx), lim.dy(1)+rand*diff(lim.dy), lim.yaw(1)+rand*diff(lim.yaw)]; v = [round(v(1),3) round(v(2),3) round(v(3),1)];
        end
        for kk = 1:3, sl{kk}.Value = v(kk); ed{kk}.Value = v(kk); end
    end
    function alive = serverAlive()
        d = dir(fullfile(live,'alive.txt')); alive = ~isempty(d) && (now - d(1).datenum)*86400 < 8;
    end
    function refresh(force)
        if ~isvalid(fig), return; end
        try
            mf = fullfile(live,'model.txt'); al = serverAlive();
            if exist(mf,'file') == 2 && al
                parts = strsplit(strtrim(fileread(mf)),'|'); while numel(parts) < 4, parts{end+1} = ''; end
                if strcmp(parts{1},'SIG')
                    badge.Text = 'DANG DUNG: BiFold goc (SigLIP + LoRA)'; badge.BackgroundColor = GREEN;
                    mdl.Value = {'BiFold goc (arXiv 2501.16458, ban cua do an)','Mang: SigLIP + LoRA + Transformer 8 khoi',['Tep: ' parts{3}],'Doc anh + CAU LENH -> 4 diem kep/tha'}; mdl.FontColor = GREEN;
                else
                    badge.Text = 'CANH BAO: dang dung U-Net nho (khong phai BiFold goc)'; badge.BackgroundColor = ORANGE;
                    mdl.Value = {'U-Net nho (khong co cau lenh)',['Tep: ' parts{3}],'Muon dung BiFold goc: dat bifold_sig.pt vao bifold\ket_qua','roi khoi dong lai may chu camera'}; mdl.FontColor = ORANGE;
                end
            else
                badge.Text = 'May chu camera: chua chay (tu khoi dong khi bam GAP VAI)'; badge.BackgroundColor = GREY;
            end
            vf = fullfile(live,'view.png'); d = dir(vf);
            if ~isempty(d) && (force || d(1).datenum > lastViewTime) && ~busy
                im = imread(vf); lastViewTime = d(1).datenum;
                cla(ax); image(ax,im); ax.YDir = 'reverse'; axis(ax,'image'); ax.Visible = 'off';
            end
        catch
        end
    end
    function showResults()
        try
            R = evalin('base','R_cosim');
            if R.ok, kRes.Text = 'DAT'; kRes.FontColor = GREEN; else, kRes.Text = 'KHONG DAT'; kRes.FontColor = RED; end
            kL.Text = sprintf('%.1f',R.err_l_mm); kR.Text = sprintf('%.1f',R.err_r_mm);
            kL.FontColor = TXT; kR.FontColor = TXT;
        catch
            kRes.Text = '?'; kRes.FontColor = GREY;
        end
        try
            T = readtable(fullfile(root,'cosim_torque_summary.csv'));
            [pk,i] = max(T.tong_dinh_Nm);
            kT.Text = sprintf('%.1f',pk); kT.FontColor = TXT;
            addlog(sprintf('Mo-men dinh %.1f N*m o khop %s.',pk,char(T.khop(i))));
        catch
            kT.Text = '-';
        end
    end
    function showTorque(~,~)
        pf = fullfile(root,'cosim_torque.png');
        if exist(pf,'file') ~= 2, addlog('Chua co cosim_torque.png: chay mot lan truoc.'); return; end
        figure('Name','Mo-men 12 khop','NumberTitle','off','Color','w','Position',[60 60 1300 880]); imshow(imread(pf));
    end
    function openFolder()
        try
            if ispc, winopen(root); elseif ismac, system(['open "' root '"']); else, system(['xdg-open "' root '" &']); end
        catch, addlog(['Thu muc: ' root]); end
    end
    function onClose(~,~)
        if busy, requestStop(); return; end
        try, stop(tmr); delete(tmr); catch, end
        delete(fig);
    end

    % ================= thoi gian tung buoc =================
    function showTimeline()
        f = fullfile(live,'timing.csv');
        if exist(f,'file') ~= 2, return; end
        try
            L = strsplit(strtrim(fileread(f)), sprintf('\n'));
            T = []; S = []; lab = {};
            for i = 1:numel(L)
                p = regexp(strtrim(L{i}), '^([^,]*),([^,]*),(.*)$', 'tokens', 'once');
                if isempty(p), continue; end
                T(end+1) = str2double(p{1}); S(end+1) = str2double(p{2}); lab{end+1} = strtrim(p{3}); %#ok<AGROW>
            end
            [T, ix] = sort(T); S = S(ix); lab = lab(ix);
            out = {'--- THOI GIAN TUNG BUOC (giay tu luc bam GAP VAI | +giay so voi moc truoc) ---'};
            lastT = NaN; lastS = NaN;
            for i = 1:numel(T)
                dt = 0; if i > 1, dt = T(i) - T(i-1); end
                extra = '';
                if strncmp(lab{i}, 'Mo phong t=', 11) && ~isnan(S(i))
                    if ~isnan(lastS) && S(i) > lastS
                        extra = sprintf('  => %.1f s thuc cho 1 s mo phong', (T(i)-lastT)/(S(i)-lastS));
                    end
                    lastT = T(i); lastS = S(i);
                end
                out{end+1} = sprintf('%7.1f  (+%6.1f)  %s%s', T(i)-T(1), dt, lab{i}, extra); %#ok<AGROW>
            end
            fid = fopen(fullfile(root,'thoi_gian_cac_buoc.txt'),'w');
            if fid > 0, fprintf(fid,'%s\n',out{:}); fclose(fid); end
            fprintf('%s\n',out{:});
            for i = 1:numel(out), addlog(out{i}); end
        catch ME
            addlog(['Khong in duoc thoi gian tung buoc: ' ME.message]);
        end
    end

    function writeRunToken(value)
        fid = fopen(fullfile(live,'gui_run_token.txt'),'w');
        if fid < 0, error('Khong ghi duoc trang thai phien mo phong.'); end
        fprintf(fid,'%s',value);
        fclose(fid);
    end

    function requestStop(~,~)
        if ~busy || stopRequested, return; end
        stopRequested = true;
        btnStop.Enable = 'off';
        btnGo.Text = 'DANG DUNG ...';
        try, writeRunToken('STOP'); catch ME, disp(ME.message); end
        if ~isempty(sceneProcess) && sceneProcess.isAlive(), sceneProcess.destroyForcibly(); end
        mdl = 'UR5e_cosim_live';
        if bdIsLoaded(mdl) && ~strcmp(get_param(mdl,'SimulationStatus'),'stopped')
            try, set_param(mdl,'SimulationCommand','stop'); catch, end
        end
    end

    function checkStop()
        drawnow limitrate;
        if stopRequested, error('UR5e:UserStop','Nguoi dung da dung mo phong.'); end
    end

    function [rc,msg] = makeSceneCancelable(dx,dy,yaw,k)
        args = {PYTHON,fullfile(root,'make_scene.py'),'--dx',num2str(dx,16),'--dy',num2str(dy,16), ...
            '--yaw',num2str(yaw,16),'--net','--k',num2str(k),'--out',fullfile(root,'ra')};
        cmd = java.util.ArrayList;
        for ii = 1:numel(args), cmd.add(java.lang.String(args{ii})); end
        pb = java.lang.ProcessBuilder(cmd);
        logfile = fullfile(live,'make_scene_output.txt');
        pb.redirectErrorStream(true);
        pb.redirectOutput(java.io.File(logfile));
        sceneProcess = pb.start();
        while sceneProcess.isAlive()
            pause(0.05);
            if stopRequested, sceneProcess.destroyForcibly(); end
        end
        rc = double(sceneProcess.exitValue());
        sceneProcess = [];
        checkStop();
        msg = fileread(logfile);
    end

    % ================= chay =================
    function go(~,~)
        if busy, return; end
        dx = ed{1}.Value; dy = ed{2}.Value; yaw = ed{3}.Value; rgb_ = nan(1,3); tStart_ = now;
        busy = true; stopRequested = false; btnStop.Enable = 'on'; btnGo.Enable = 'off'; btnGo.Text = 'DANG CHAY ...'; btnGo.BackgroundColor = GREY;
        kRes.Text = '...'; kRes.FontColor = GREY; kL.Text = '-'; kR.Text = '-'; kT.Text = '-'; t0 = tic;
        try
            if ~exist(live,'dir'), mkdir(live); end
            runId = java.util.UUID.randomUUID();
            writeRunToken(char(runId.toString()));
            for file = {'frame.ok','resp.ok','resp.mat','planning.flag'}
                f = fullfile(live,file{1}); if exist(f,'file') == 2, delete(f); end
            end
            tf_ = fullfile(live,'timing.csv'); if exist(tf_,'file') == 2, delete(tf_); end
            wf_ = fullfile(live,'warn.txt'); if exist(wf_,'file') == 2, delete(wf_); end
            lf_ = fullfile(live,'lan_doan.csv'); if exist(lf_,'file') == 2, delete(lf_); end
            mf_ = fullfile(root,'ra','make_scene_metrics.csv'); if exist(mf_,'file') == 2, delete(mf_); end
            try, evalin('base','clear R_cosim'); catch, end
            tmark('GUI: bam GAP VAI');
            addlog(sprintf('Vai: dx=%g dy=%g yaw=%g | cau lenh: %s',dx,dy,yaw,strtrim(edCmd.Value)));
            setenv('YUMI_DIR',fullfile(DOAN,'dean_yumi'));
            setenv('PYTHONPATH',strjoin({fullfile(DOAN,'rl_gapvai'),fullfile(DOAN,'bifold'),fullfile(DOAN,'dean_yumi')},pathsep));
            checkStop();
            rgb_ = colRGB(ddCol.Value,:); if ddCol.Value == 8, rgb_ = 0.15 + 0.8*rand(1,3); rgb_(randi(3)) = 0.6 + 0.4*rand; end     % mau vai gui cho camera
            fid = fopen(fullfile(live,'color.txt'),'w'); fprintf(fid,'%.3f %.3f %.3f',rgb_); fclose(fid);
            addlog(sprintf('Mau vai (RGB): %.2f %.2f %.2f (%s)',rgb_,colNames{ddCol.Value}));
            fid = fopen(fullfile(live,'text.txt'),'w'); fprintf(fid,'%s',strtrim(edCmd.Value)); fclose(fid);     % cau lenh gui cho BiFold (chi dung khi model la bifold_sig.pt)
            if ~serverAlive()
                addlog('Khoi dong may chu camera + BiFold (cua so rieng, ~10-30 s)...'); tmark('GUI: khoi dong may chu camera');
                srv = fullfile(root,'camera_server.py');
                if ispc, system(sprintf('start "May chu camera BiFold" cmd /k ""%s" "%s""',PYTHON,srv));
                else, system(sprintf('"%s" "%s" > "%s" 2>&1 &',PYTHON,srv,fullfile(live,'server.log'))); end
                tw = tic; while ~serverAlive(), pause(0.1); checkStop(); if toc(tw) > 180, error('May chu camera khong khoi dong duoc: xem cua so "May chu camera BiFold".'); end, end
                refresh(false); addlog('May chu camera da san sang.'); tmark('GUI: may chu camera san sang');
            end
            addlog('Dat vai o vi tri moi (tao canh, ~20 s)...'); tmark('GUI: tao canh (make_scene) bat dau');
            [rc,msg] = makeSceneCancelable(dx,dy,yaw,kmap_(ddCmd.Value));
            if rc ~= 0, error('make_scene.py loi:\n%s',msg(max(1,end-800):end)); end
            tmark('GUI: tao canh xong');
            try, lg_ = strsplit(fileread(fullfile(root,'ra','make_scene.log')),newline); for i_ = 1:numel(lg_), if startsWith(lg_{i_},'cau lenh') || startsWith(lg_{i_},'mau vai'), addlog(['BiFold NHAN -> ' lg_{i_}]); end, end, catch, end     % cau + mau BiFold thuc su nhan luc lap ke hoach
            addlog('Chay Simulink: camera -> BiFold -> 2 tay gap. (Xem video truc tiep o cua so "Camera + BiFold".)');
            checkStop();
            build_cosim_vuong('PlanDir',fullfile(root,'ra'),'Run',true,'Live',true, ...
                'StopRequested',@() stopRequested);
            checkStop();
            tmark('GUI: Simulink xong');
            addlog(sprintf('Xong sau %.0f s.',toc(t0)));
            showTimeline();
            showResults();
            if exist(wf_,'file') == 2
                wt_ = strtrim(fileread(wf_)); if ~isempty(wt_), addlog(['CANH BAO: ' strrep(wt_,newline,' | ')]); try, uialert(fig,wt_,'Canh bao','Icon','warning'); catch, end, end
            end
            ghi_nhat_ky_gap(root,DOAN,'da_gap','',ddCmd.Value,ddCmd.Items{ddCmd.Value},kmap_(ddCmd.Value),dx,dy,yaw,rgb_,edCmd.Value,toc(t0),tStart_);
        catch ME
            if stopRequested || strcmp(ME.identifier,'UR5e:UserStop')
                kRes.Text = 'DA DUNG'; kRes.FontColor = ORANGE;
                addlog('Da dung mo phong. Bam GAP VAI de bat dau lai.');
            else
                em_ = ME.message; i_ = strfind(em_,'May chu camera bao loi:'); if ~isempty(i_), em_ = strtrim(em_(i_+numel('May chu camera bao loi:'):end)); end
                addlog(['DUNG - CO LOI: ' strrep(em_,newline,' ')]); disp(getReport(ME));
                ghi_nhat_ky_gap(root,DOAN,'dung_loi',em_,ddCmd.Value,ddCmd.Items{ddCmd.Value},kmap_(ddCmd.Value),dx,dy,yaw,rgb_,edCmd.Value,toc(t0),tStart_);
                kRes.Text = 'DUNG (LOI)'; kRes.FontColor = RED;
                try, uialert(fig,em_,'He thong da dung - khong gap','Icon','error'); catch, end
            end
        end
        if stopRequested, try, writeRunToken('IDLE'); catch, end, end
        busy = false;
        if isvalid(fig)
            btnStop.Enable = 'off'; btnGo.Enable = 'on'; btnGo.Text = 'GAP VAI'; btnGo.BackgroundColor = GREEN; refresh(true);
        end
    end
end
