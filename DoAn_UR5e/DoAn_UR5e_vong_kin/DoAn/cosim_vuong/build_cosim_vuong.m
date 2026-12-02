%% build_cosim_vuong.m  -  CHAY mo hinh dong mo phong Simulink (canh tay) + MuJoCo (vai) CO SAN: UR5e_cosim_live.slx
%
%  Ham nay KHONG dung mo hinh. Moi lan goi no:
%    1) ghep canh vai (ra\cloth_ao.xml) voi canh tay hien thi -> cosim_scene.xml, dat lai duong dan XML cho khoi MuJoCo Plant (thu muc hien tai),
%    2) ghi vao UR5e_cosim_live.slx cac hang so rieng cua tu the vai/huong gap: c_bead, c_grp, q_home, StopTime,
%    3) chay mo phong (camera_plan goi may chu camera_server.py), cham diem gap (evaluate_fold_vuong), ve mo-men (post_torque).
%  Can cung thu muc: UR5e_cosim_live.slx, fk_tcp.m, bead_pd_vuong.m, camera_plan.m, evaluate_fold_vuong.m, post_torque.m, ur_assets\, ra\.
function R = build_cosim_vuong(varargin)
ip = inputParser;
ip.addParameter('PlanDir','');           % thu muc co plan_vuong.mat va cloth_ao.xml (de trong = .\ra canh file nay)
ip.addParameter('Run',true);
ip.addParameter('StopRequested',@() false);
ip.addParameter('Live',true);            % phai la true (che do camera trong vong lap)
ip.addParameter('StopTime',45);          % T_CAM 1 s + chuyen 3 s + gap ~17-19 s + giu 1 s
ip.addParameter('Torque',true);          % ghi mo-men 12 khop, ve do thi sau khi chay
ip.parse(varargin{:}); cfg = ip.Results; R = struct();
if ~cfg.Live, error('Chi ho tro che do camera trong vong lap (Live = true).'); end

root = fileparts(mfilename('fullpath'));  cd(root);
tmark('Chuan bi mo hinh: bat dau');
pdir = cfg.PlanDir; if isempty(pdir), pdir = fullfile(root,'ra'); end
P    = load(fullfile(pdir,'plan_vuong.mat'));  nv = P.nv;  nb = P.nb;
mdl  = 'UR5e_cosim_live';
xml  = makeScene(root,fullfile(pdir,'cloth_ao.xml'));       % ghep vai + canh tay hien thi -> cosim_scene.xml
Ts   = 0.0004;                                   % buoc MuJoCo (timestep trong XML)

slx_ = fullfile(root,[mdl '.slx']);
if ~any(exist(slx_,'file') == [2 4]), error('Khong thay %s trong thu muc %s.',[mdl '.slx'],root); end
if ~bdIsLoaded(mdl), load_system(slx_); end
if ~strcmp(fullfile(pdir),fullfile(root)), copyfile(fullfile(pdir,'plan_vuong.mat'),fullfile(root,'plan_vuong.mat')); end
if isempty(find_system(mdl,'SearchDepth',1,'Name','log_tau')), error('Mo hinh %s thieu phan ghi mo-men (log_tau).',mdl); end
previousStop = get_param(mdl,'StopFcn');
restoreStop = onCleanup(@() restoreStopFcn(mdl,previousStop)); %#ok<NASGU>
set_param(mdl,'StopFcn','');                % cuoi ham se bat lai
set_param([mdl '/c_bead'],'Value',mat2str(P.c_beads(:).'));
bsd_ = P.bead_side(P.bead_group(:));
set_param([mdl '/c_grp'],'Value',mat2str([P.bead_group(:); bsd_(:)].'));
set_param([mdl '/q_home'],'Value',mat2str(P.q_home)); set_param(mdl,'StopTime',num2str(cfg.StopTime));
% Duong dan XML trong khoi MuJoCo Plant la duong dan TUYET DOI: doi thu muc / chep sang may khac thi khoi bao "Failed to evaluate mask initialization commands".
% Moi lan chay dat lai ve cosim_scene.xml cua thu muc HIEN TAI.
blkP_ = [mdl '/MuJoCo Plant']; dpP_ = get_param(blkP_,'DialogParameters');
for pn_ = {'xmlFileRel','xmlFile'}, if isfield(dpP_,pn_{1}), set_param(blkP_,pn_{1},xml); end, end
fprintf('Khoi MuJoCo Plant doc canh: %s\n',xml);
tmark('Chuan bi mo hinh xong');
if ~cfg.Run, return; end

%% 10. Chay va danh gia
tmark('Simulink: bat dau chay (bien dich + khoi tao)');
drawnow;
if cfg.StopRequested(), return; end
out = sim(mdl,'ReturnWorkspaceOutputs','on');
drawnow;
if cfg.StopRequested(), return; end
tmark('Simulink: ket thuc mo phong');
try
    if ~isempty(out.ErrorMessage), fprintf(2,'LOI TRONG LUC CHAY MO PHONG: %s\n',out.ErrorMessage); end
catch
end
t = out.vtx.Time(:);
vtx = squeeze(out.vtx.Data);                     % ve dang N x 243
if size(vtx,1) ~= numel(t), vtx = vtx.'; end
tEnd_ = cfg.StopTime;
fprintf('Mo phong chay den t = %.2f s / %.2f s (%d mau)\n',t(end),tEnd_,numel(t));
save(fullfile(root,'cosim_ao_ketqua.mat'),'vtx','t');
R = evaluate_fold_vuong(vtx,t,P);
tmark('Cham diem gap vai xong');
assignin('base','R_cosim',R);
if cfg.Torque
    try
        ub_ = []; qm_ = [];
        if any(strcmp(out.who,'ubead')), ub_ = out.ubead; qm_ = out.qmeas; end
        post_torque(out.tau,ub_,qm_,P,root);          % ve do thi 12 khop, ghi cosim_torque.mat / .png / _summary.csv
        tmark('Mo-men: tinh + ve do thi xong');
    catch ME, warning('Khong xu ly duoc mo-men: %s',ME.message); end
end
set_param(mdl,'StopFcn',cosimStopCode());     % lan sau chay truc tiep file .slx se tu in ket qua danh gia
save_system(mdl);
end

%% ----------------------------------------------------------------------------
function restoreStopFcn(mdl,previousStop)
if bdIsLoaded(mdl) && isempty(get_param(mdl,'StopFcn'))
    set_param(mdl,'StopFcn',previousStop);
end
end

function xmlOut = makeScene(root,xmlIn)
% Ghep cloth_cosim.xml (vai + hat) voi canh tay UR5e chi de hien thi (ur_asset/body/act.xml):
% geom khong va cham (contype=0), khop co servo vi tri nen quay theo lenh tu Simulink.
f = dir(fullfile(root,'ur_assets','base_0.obj'));
if isempty(f), error('Khong tim thay ur_assets\base_0.obj (thu muc mesh UR5e) de hien thi canh tay trong MuJoCo.'); end
meshdir = strrep(f.folder,'\','/');
x = fileread(xmlIn);
x = strrep(x,'<option',sprintf('<compiler angle="radian" meshdir="%s"/>\n  <option',meshdir));
x = strrep(x,'<visual><global offwidth="1280" offheight="720"/></visual>', ...
    ['<visual><global offwidth="1280" offheight="720" azimuth="140" elevation="-25"/></visual>' newline '  <statistic center="0.35 0 0.25" extent="1.1"/>']);
x = strrep(x,'<worldbody>',['<asset>' newline fileread(fullfile(root,'ur_asset.xml')) '  </asset>' newline '  <worldbody>']);
x = strrep(x,'  </worldbody>',[fileread(fullfile(root,'ur_body.xml')) '  </worldbody>']);
x = strrep(x,'  </actuator>',[fileread(fullfile(root,'ur_act.xml')) '  </actuator>']);
xmlOut = fullfile(root,'cosim_scene.xml');
fid = fopen(xmlOut,'w'); fwrite(fid,x); fclose(fid);
fprintf('Da ghi canh vai %s (meshdir: %s)\n',xmlOut,meshdir);
end

function code = cosimStopCode()
% Chay sau khi mo phong ket thuc: in danh gia gap vai + ve mo-men 12 khop (can evaluate_fold_vuong.m, post_torque.m, plot_torque.m, torque_load.m cung thu muc)
code = char(strjoin([ ...
 "try, v_ = squeeze(vtx.Data); if size(v_,1) ~= numel(vtx.Time), v_ = v_.'; end; R_cosim = evaluate_fold_vuong(v_,vtx.Time(:),P_); catch ME_, disp(ME_.message); end", ...
 "try, if exist('tau','var') && isa(tau,'timeseries'), ub_ = []; qm_ = []; if exist('ubead','var') && exist('qmeas','var'), ub_ = ubead; qm_ = qmeas; end; Pt_ = []; if exist('P_','var'), Pt_ = P_; end; post_torque(tau,ub_,qm_,Pt_,fileparts(get_param(bdroot,'FileName'))); end, catch ME_, disp(ME_.message); end"],newline));
end
