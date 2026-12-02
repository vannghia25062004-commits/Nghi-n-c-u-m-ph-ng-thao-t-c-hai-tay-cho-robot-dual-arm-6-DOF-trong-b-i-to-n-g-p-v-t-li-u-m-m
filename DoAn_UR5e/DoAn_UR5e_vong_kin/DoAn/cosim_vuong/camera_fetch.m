function [Q, G, GR, n] = camera_fetch()
% Doc ke hoach may chu da tra ve (resp.mat) khi BiFold thay vai dung yen.
NMAX = 2200;
d = fullfile(fileparts(mfilename('fullpath')),'live');
pause(0.2); R = load(fullfile(d,'resp.mat')); delete(fullfile(d,'resp.ok'));
if ~isempty(R.err), error('May chu camera bao loi: %s',R.err); end
n = double(R.n(1));
if n > NMAX, error('Ke hoach dai %d mau > %d',n,NMAX); end
Q = repmat(R.Q(n,:),NMAX,1);   Q(1:n,:) = R.Q;
G = repmat(R.G(n,:),NMAX,1);   G(1:n,:) = R.G;
GR = repmat(R.GR(n,:),NMAX,1); GR(1:n,:) = R.GR;
ts_ = NaN; try, ts_ = get_param(bdroot,'SimulationTime'); catch, end
try, if ~isnan(ts_), set_param(bdroot,'StopTime',num2str(ts_ + n*0.02 + 0.3)); end, catch, end   % dat StopTime = het ke hoach + 2 s (dung ngay khi tay gap xong, khong chay tiep cho du StopTime cu)
tmark('Simulink: nhan ke hoach, hai tay bat dau gap',ts_);
fprintf('[Camera] luc t_mo_phong = %.1f s: BiFold thay vai dung yen -> nhan ke hoach %d mau (%.1f s). Vai uoc luong: x=%.3f y=%.3f yaw=%.1f do. Hai tay bat dau gap.\n',ts_,n,n*0.02,R.est(1),R.est(2),R.est(3));
end
