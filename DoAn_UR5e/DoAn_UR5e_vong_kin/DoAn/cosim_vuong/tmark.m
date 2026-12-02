function tmark(label, tsim)
% Ghi 1 moc thoi gian (cho giao dien in "he thong lam gi luc nao"): live\timing.csv, moi dong: thoi_gian_posix,t_mo_phong,nhan
if nargin < 2, tsim = NaN; end
try
    d = fullfile(fileparts(mfilename('fullpath')),'live'); if ~exist(d,'dir'), mkdir(d); end
    fid = fopen(fullfile(d,'timing.csv'),'a');
    if fid > 0
        fprintf(fid,'%.3f,%.2f,%s\n',posixtime(datetime('now','TimeZone','UTC')),tsim,strrep(label,',',';'));
        fclose(fid);
    end
catch
end
end
