clc
clear

%% 组合
folder = 'C:\Users\Lenovo\Desktop\写论文之SOH估计\数据处理\txt转xlsx';
% 定义要处理的文件名
fileNames = {'25C05.xlsx', '25C06.xlsx', '25C07.xlsx', '25C08.xlsx', '35C02.xlsx', '45C02.xlsx'};
sheetNames = {"Stage3", "Stage4"};
Capacity = [];
EIS = [];
for i = 1:length(fileNames)
    i
    % 构建完整的文件路径
    filePath = fullfile(folder, fileNames{i});
    Capacity1 = Capacity_extract(filePath);
    % 读取不同状态的EIS
    for j = 1:length(sheetNames)
        j
        EIS1 = EIS_extract(filePath, sheetNames{j});
        % 使容量和EIS有相同的循环次数
        num = min(length(Capacity1), max(EIS1(:,1)));
        EIS = [EIS; EIS1(1:num*60,:)];
        % 转换为SOH
        SOH1 = Capacity1./max(Capacity1);
        Capacity = [Capacity, SOH1(1:num)];
    end
end

% 重新更改EIS循环次数
CycleNum = length(EIS(:,1))/60;
for i = 1:CycleNum
    start_index = (i - 1) * 60 + 1;
    end_index = i * 60;
    EIS(start_index:end_index,1) = i;
end
% % 保存
save('C:\Users\Lenovo\Desktop\写论文之SOH估计\数据处理\txt转xlsx\mat文件\Capacity_test', 'Capacity');
save('C:\Users\Lenovo\Desktop\写论文之SOH估计\数据处理\txt转xlsx\mat文件\EIS_test', 'EIS');

%% 单个
% filename = 'C:\Users\Lenovo\Desktop\写论文之SOH估计\数据处理\txt转xlsx\25C01.xlsx'; 
% Capacity1 = Capacity_extract(filename); 
% EIS1 = EIS_extract(filename, "Stage5");
% num = min(length(Capacity1), max(EIS1(:,1)));
% Capacity = Capacity1(1:num);
% SOH = Capacity./max(Capacity);
% EIS = EIS1(1:num*60,:);
% 
% save('C:\Users\Lenovo\Desktop\写论文之SOH估计\数据处理\txt转xlsx\mat文件\Capacity_25C01', 'SOH');
% save('C:\Users\Lenovo\Desktop\写论文之SOH估计\数据处理\txt转xlsx\mat文件\EIS_25C01', 'EIS');

%% 提取函数
function Capacity = Capacity_extract(filename)

% 导入 Excel 文件
data = readtable(filename);
% 提取需要的列
selectedColumns = {'cycleNumber', 'ox_red', 'Capacity_mA_h'};
extractedData = data(:, selectedColumns);
% 将表转换为双精度数组
Data = table2array(extractedData);
clear data extractedData selectedColumns filename;
% 提取容量
DataCapacityCirNum=max(Data(:,1));
DataLength=length(Data(:,1));
Capacity=zeros(1,DataCapacityCirNum);
CapacityIndex=1;
for DataIndex=1:DataLength-1
    if Data(DataIndex+1,2)-Data(DataIndex,2)==1
        Capacity(CapacityIndex)=Data(DataIndex,3);
        CapacityIndex=CapacityIndex+1;
    end
end
end

function EIS = EIS_extract(filename, sheetName)
data = readtable(filename, 'Sheet', sheetName);
% 提取需要的列
selectedColumns = {'cycleNumber', 'freq_Hz', 'Re_Z__Ohm', 'x_Im_Z__Ohm'};
extractedData = data(:, selectedColumns);
% 将表转换为双精度数组
EIS = table2array(extractedData);
end