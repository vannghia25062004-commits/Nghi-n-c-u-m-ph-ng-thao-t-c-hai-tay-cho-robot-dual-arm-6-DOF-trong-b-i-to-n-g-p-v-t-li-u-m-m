function ghi_nhat_ky_gap(lg_root, lg_DOAN, lg_status, lg_reason, lg_h, lg_hn, lg_k, lg_dx, lg_dy, lg_yaw, lg_rgb, lg_cmd, lg_tRun, lg_tStart)
% Ghi 1 dong vao DoAn\ketqua_gui\nhat_ky_gap.csv cho moi lan bam GAP VAI (thanh cong hay dung loi). Chi GHI FILE, khong hien gi tren giao dien, khong anh huong ket qua.
% Doc: live\lan_doan.csv (camera_server), ra\make_scene_metrics.csv (make_scene), live\timing.csv, live\warn.txt, cosim_torque_summary.csv, bien R_cosim.
lg_live = fullfile(lg_root,'live');
    try
        lg_od = fullfile(lg_DOAN,'ketqua_gui'); if ~exist(lg_od,'dir'), mkdir(lg_od); end
        lg_f = fullfile(lg_od,'nhat_ky_gap.csv');
        lg_eL = NaN; lg_eR = NaN; lg_ok = 0;
        if strcmp(lg_status,'da_gap')
            try, lg_R = evalin('base','R_cosim'); lg_eL = lg_R.err_l_mm; lg_eR = lg_R.err_r_mm; lg_ok = double(lg_R.ok); catch, end
        end
        lg_pk = NaN; lg_kj = '';
        try
            lg_d = dir(fullfile(lg_root,'cosim_torque_summary.csv'));
            if strcmp(lg_status,'da_gap') && ~isempty(lg_d) && lg_d(1).datenum >= lg_tStart
                lg_T = readtable(fullfile(lg_root,'cosim_torque_summary.csv')); [lg_pk,lg_i] = max(lg_T.tong_dinh_Nm); lg_kj = char(lg_T.khop(lg_i));
            end
        catch, end
        lg_n = 0; lg_dL = NaN; lg_dM = NaN; lg_sua = 0;
        try
            lg_P = readtable(fullfile(lg_live,'lan_doan.csv')); lg_n = height(lg_P); lg_dL = lg_P.dev_mm(end); lg_dM = max(lg_P.dev_mm); lg_sua = double(any(lg_P.sua > 0));
        catch, end
        lg_e = NaN(1,4); lg_kb = NaN; lg_dev0 = NaN; lg_sua0 = NaN;
        try
            lg_M = readtable(fullfile(lg_root,'ra','make_scene_metrics.csv'));
            lg_e = [lg_M.gap_L_mm lg_M.gap_R_mm lg_M.tha_L_mm lg_M.tha_R_mm]; lg_kb = lg_M.k_bifold; lg_dev0 = lg_M.dev_mm; lg_sua0 = lg_M.sua;
        catch, end
        lg_tc = NaN; lg_ty = NaN; lg_tk = NaN; lg_a1 = NaN;
        try
            lg_L = strsplit(strtrim(fileread(fullfile(lg_live,'timing.csv'))), sprintf('\n'));
            for lg_j = 1:numel(lg_L)
                lg_p = regexp(strtrim(lg_L{lg_j}), '^([^,]*),([^,]*),(.*)$', 'tokens', 'once');
                if isempty(lg_p), continue; end
                lg_t = str2double(lg_p{1}); lg_s = str2double(lg_p{2}); lg_lab = lg_p{3};
                if ~isempty(strfind(lg_lab,'tao canh (make_scene) bat dau')), lg_a1 = lg_t;
                elseif ~isempty(strfind(lg_lab,'tao canh xong')) && ~isnan(lg_a1), lg_tc = lg_t - lg_a1;
                elseif ~isempty(strfind(lg_lab,'vai on dinh')), lg_ty = lg_s;
                elseif ~isempty(strfind(lg_lab,'lap ke hoach xong'))
                    lg_tok = regexp(lg_lab,'\((\d+(\.\d+)?) s\)','tokens','once'); if ~isempty(lg_tok), lg_tk = str2double(lg_tok{1}); end
                end
            end
        catch, end
        lg_w = ''; try, if exist(fullfile(lg_live,'warn.txt'),'file') == 2, lg_w = strtrim(fileread(fullfile(lg_live,'warn.txt'))); end, catch, end
        lg_q = @(s) ['"' strrep(strrep(strrep(char(s),'"',''''),char(10),' '),char(13),' ') '"'];
        lg_hdr = ['thoi_gian,huong,huong_ten,k,dx,dy,yaw,mau_r,mau_g,mau_b,cau_lenh,trang_thai,ly_do,ok,err_l_mm,err_r_mm,err_max_mm,' ...
            'mo_men_dinh_Nm,khop_mo_men_max,gap_L_mm,gap_R_mm,tha_L_mm,tha_R_mm,dev_ban_dau_mm,sua_ban_dau,k_bifold,' ...
            'so_lan_doan_khi_chay,dev_cuoi_mm,dev_max_mm,co_sua,t_tao_canh_s,t_vai_on_dinh_mo_phong_s,t_lap_ke_hoach_s,t_tong_s,canh_bao,file_momen'];
        % ---- luu mo-men cua lan chay nay (ten file co huong gap + dx dy yaw) vao ketqua_gui\momen
        lg_mf = '';
        if strcmp(lg_status,'da_gap')
            try
                lg_src = fullfile(lg_root,'cosim_torque.mat'); lg_dd = dir(lg_src);
                if ~isempty(lg_dd) && lg_dd(1).datenum >= lg_tStart
                    lg_md = fullfile(lg_od,'momen'); if ~exist(lg_md,'dir'), mkdir(lg_md); end
                    lg_tag = sprintf('%s_H%d_k%d_dx%+.3f_dy%+.3f_yaw%+.1f', datestr(now,'yyyymmdd_HHMMSS'), lg_h, lg_k, lg_dx, lg_dy, lg_yaw);
                    copyfile(lg_src, fullfile(lg_md,[lg_tag '.mat']));
                    if exist(fullfile(lg_root,'cosim_torque.png'),'file') == 2, copyfile(fullfile(lg_root,'cosim_torque.png'), fullfile(lg_md,[lg_tag '.png'])); end
                    if exist(fullfile(lg_root,'cosim_torque_summary.csv'),'file') == 2, copyfile(fullfile(lg_root,'cosim_torque_summary.csv'), fullfile(lg_md,[lg_tag '_tomtat.csv'])); end
                    lg_mf = lg_tag;
                end
            catch lg_ME2
                fprintf('[nhat ky] Khong luu duoc mo-men: %s\n', lg_ME2.message);
            end
        end
        lg_new = ~exist(lg_f,'file');
        lg_fid = fopen(lg_f,'a'); if lg_fid < 0, fprintf('[nhat ky] Khong ghi duoc ketqua_gui\\nhat_ky_gap.csv (dang mo trong Excel?)\n'); return; end
        if lg_new, fprintf(lg_fid,'%s\n',lg_hdr); end
                fprintf(lg_fid,'%s,%d,%s,%d,%g,%g,%g,%.3f,%.3f,%.3f,%s,%s,%s,%d,%.2f,%.2f,%.2f,%.2f,%s,%.2f,%.2f,%.2f,%.2f,%.2f,%g,%g,%d,%.2f,%.2f,%d,%.1f,%.2f,%.1f,%.1f,%s,%s\n', ...
            datestr(now,'yyyy-mm-dd HH:MM:SS'), lg_h, lg_q(lg_hn), lg_k, lg_dx, lg_dy, lg_yaw, lg_rgb(1), lg_rgb(2), lg_rgb(3), lg_q(lg_cmd), ...
            lg_status, lg_q(lg_reason), lg_ok, lg_eL, lg_eR, max(lg_eL,lg_eR), lg_pk, lg_q(lg_kj), lg_e(1), lg_e(2), lg_e(3), lg_e(4), lg_dev0, lg_sua0, lg_kb, ...
            lg_n, lg_dL, lg_dM, lg_sua, lg_tc, lg_ty, lg_tk, lg_tRun, lg_q(lg_w), lg_mf);
        fclose(lg_fid);
        catch lg_ME
        fprintf('[nhat ky] Khong ghi duoc: %s\n', lg_ME.message);
    end
end
