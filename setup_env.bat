@echo off
REM setup_env.bat — cria o ambiente conda e instala tudo (Windows).
REM Uso: abra o "Anaconda Prompt" nesta pasta e rode:  setup_env.bat
setlocal
set ENV=libras

echo ==^> Criando ambiente conda "%ENV%" (Python 3.11)...
call conda create -y -n %ENV% python=3.11 || goto :erro

echo ==^> Instalando PyTorch com CUDA 12.1 (GPUs NVIDIA)...
REM Se voce NAO tem GPU NVIDIA, troque a linha abaixo por:  conda run -n %ENV% pip install torch
call conda run -n %ENV% pip install torch --index-url https://download.pytorch.org/whl/cu121 || goto :erro

echo ==^> Instalando demais dependencias...
call conda run -n %ENV% pip install -r requirements.txt || goto :erro

echo ==^> Verificando GPU...
call conda run -n %ENV% python -c "import torch; print('CUDA disponivel:', torch.cuda.is_available())"

echo.
echo PRONTO. Ative o ambiente com:  conda activate %ENV%
echo Depois rode, por exemplo:      python run_experiments.py --setup arcface_supcon --fold fold1
goto :fim

:erro
echo.
echo ERRO durante a instalacao. Veja a mensagem acima.
exit /b 1

:fim
endlocal
