@echo off
rem GeoProMatch 面板数据服务开机自启（WSL 内运行，localhost:8613）
wsl.exe -d Ubuntu-24.04 -e bash -lc "source ~/miniconda3/etc/profile.d/conda.sh && conda activate t2 && nohup python /mnt/d/桌面/04_项目开发/workplace/plant-organ-phenotyping/tools/panel/server.py > ~/panel_server.log 2>&1 &"
