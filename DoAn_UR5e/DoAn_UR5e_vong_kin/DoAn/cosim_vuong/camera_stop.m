function camera_stop()
% Dung mo phong (goi tu camera_plan sau khi tay gap xong 2 s).
tmark('Simulink: tay gap xong, ra lenh dung');
try, set_param(bdroot,'SimulationCommand','stop'); catch, end
end
