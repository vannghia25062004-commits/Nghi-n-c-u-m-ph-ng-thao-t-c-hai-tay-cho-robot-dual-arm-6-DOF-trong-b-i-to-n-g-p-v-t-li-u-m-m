function show_camera_vuong(varargin)
% Hien thi anh CAMERA vai ma BiFold nhin truoc khi gap, kem 4 diem BiFold doan:
%   xanh la / vang = diem kep trai / phai ;  cam / tim = diem tha trai / phai.   (anh Python chup + ve san trong ra\)
ip = inputParser; ip.addParameter('PlanDir',''); ip.parse(varargin{:}); d = ip.Results.PlanDir;
if isempty(d), d = fullfile(fileparts(mfilename('fullpath')),'ra'); end
figure('Name','Camera + BiFold','NumberTitle','off','Position',[100 100 640 500]);
imshow(imread(fullfile(d,'cam_lan1.png'))); title('Anh camera + diem BiFold doan (truoc khi gap)');
end
