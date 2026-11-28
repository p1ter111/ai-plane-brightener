@echo off
cd /d "%~dp0"
"D:\Program Files\nodejs\node.exe" local-server.cjs >> local-server.out.log 2>> local-server.err.log
