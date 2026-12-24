# Sets up Volleyball Highlights for the current Windows user. Run by Install.bat.
# Everything goes into one folder; nothing needs administrator rights.
param([string]$Target = "$env:LOCALAPPDATA\VolleyballHighlights", [switch]$NoShortcut)
$ErrorActionPreference = 'Stop'
$ProgressPreference = 'SilentlyContinue'
[Net.ServicePointManager]::SecurityProtocol = 'Tls12'
$from = Join-Path $PSScriptRoot 'app'

function Stop-Because($why) { Write-Host "`n$why" -ForegroundColor Yellow; exit 1 }
function Show-Step($text) { Write-Host "`n$text" -ForegroundColor Cyan }

# Download a file and check it is exactly the one expected.
function Get-Checked($url, $file, $sha) {
    if ((Test-Path -LiteralPath $file) -and (Get-FileHash -LiteralPath $file).Hash -eq $sha) { return }
    & "$env:SystemRoot\System32\curl.exe" -fL --retry 5 --retry-delay 3 --progress-bar -o $file $url
    if ($LASTEXITCODE) { Stop-Because "A download failed. Check the internet connection, then run Install again." }
    if ((Get-FileHash -LiteralPath $file).Hash -ne $sha) {
        Remove-Item -LiteralPath $file
        Stop-Because "A download arrived damaged. Run Install again."
    }
}

function Invoke-Uv {
    & "$Target\bin\uv.exe" @args
    if ($LASTEXITCODE) { Stop-Because "Setting up failed (see the message above). Check the internet connection, then run Install again." }
}

Write-Host "Volleyball Highlights setup"
if (-not [Environment]::Is64BitOperatingSystem) { Stop-Because "This needs 64-bit Windows." }

# Which PyTorch build suits the graphics card: RTX 50 cards need the newer one, older cards the other.
$smi = "$env:SystemRoot\System32\nvidia-smi.exe"
$card = if (Test-Path $smi) { & $smi --query-gpu=name,compute_cap --format=csv,noheader | Select-Object -First 1 }
if (-not $card -or $card -notmatch ',\s*(\d+)\.\d+\s*$') {
    Stop-Because "No NVIDIA graphics card was found. If this PC has one, install its driver from nvidia.com/drivers, restart, and run Install again."
}
$cuda = if ([int]$Matches[1] -ge 10) { 'cu130' } else { 'cu126' }
Write-Host "Graphics card: $(($card -split ',')[0])"

New-Item -ItemType Directory -Force -Path $Target, "$Target\bin", "$Target\models\hub\checkpoints", "$Target\data" | Out-Null
$free = (New-Object IO.DriveInfo ([IO.Path]::GetPathRoot($Target))).AvailableFreeSpace / 1GB
if ($free -lt 15 -and -not (Test-Path -LiteralPath "$Target\installed.txt")) {
    Stop-Because ("This needs 15 GB of free space, and the drive has {0:N0} GB." -f $free)
}

Show-Step "1 of 4  Copying the app"
Copy-Item -Path "$from\*" -Destination $Target -Recurse -Force

Show-Step "2 of 4  Downloading the video tools"
$zip = "$Target\download.zip"
Get-Checked 'https://github.com/astral-sh/uv/releases/download/0.14.0/uv-x86_64-pc-windows-msvc.zip' $zip '4599e5fcab7f4eb1c1524c2ead0a95f825971b5d32015cdc22477193b4b7e27f'
Expand-Archive -LiteralPath $zip -DestinationPath "$Target\bin" -Force
if (-not (Test-Path -LiteralPath "$Target\bin\ffprobe.exe")) {
    Get-Checked 'https://github.com/GyanD/codexffmpeg/releases/download/6.1.1/ffmpeg-6.1.1-essentials_build.zip' $zip '742e32fc9f92681f9f254b925e1b613fdd8074ba40749d4879aefdb009b94cc5'
    Expand-Archive -LiteralPath $zip -DestinationPath "$Target\unpack" -Force
    Move-Item -Force -Path "$Target\unpack\*\bin\ffmpeg.exe", "$Target\unpack\*\bin\ffprobe.exe" -Destination "$Target\bin"
    Remove-Item -Recurse -Force -LiteralPath "$Target\unpack"
}
Remove-Item -LiteralPath $zip

Show-Step "3 of 4  Downloading Python and the AI software (about 3 GB, the slow part)"
$env:UV_CACHE_DIR = "$Target\cache"
$env:UV_PYTHON_INSTALL_DIR = "$Target\python"
$env:UV_HTTP_TIMEOUT = '300'
$env:UV_NO_CONFIG = '1'
$python = "$Target\venv\Scripts\python.exe"
if (-not (Test-Path -LiteralPath $python)) {
    Invoke-Uv venv --python 3.13 --managed-python --clear "$Target\venv"
}
Invoke-Uv pip install --python $python --index-url "https://download.pytorch.org/whl/$cuda" --no-deps "torch==2.14.1+$cuda" "torchvision==0.29.1+$cuda"
Invoke-Uv pip install --python $python --default-index https://pypi.org/simple -r "$Target\packages.txt"

Show-Step "4 of 4  Downloading the AI models (about 470 MB)"
$hub = "$Target\models\hub\checkpoints"
Get-Checked 'https://github.com/ultralytics/assets/releases/download/v8.4.0/yolo11m.pt' "$Target\models\yolo11m.pt" 'd5ffc1a674953a08e11a8d21e022781b1b23a19b730afc309290bd9fb5305b95'
Get-Checked 'https://download.pytorch.org/models/resnet18-f37072fd.pth' "$hub\resnet18-f37072fd.pth" 'f37072fd47e89c5e827621c5baffa7500819f7896bbacec160b1a16c560e07ec'
Get-Checked 'https://download.pytorch.org/models/swin3d_b_22k-7c6ae6fa.pth' "$hub\swin3d_b_22k-7c6ae6fa.pth" '7c6ae6fa165f481a9c71156644a7c0e61bb393e470ca3671b8d24a30d365ffc6'

Show-Step "Checking that the graphics card works"
& $python -c "import torch, torchvision; assert torch.cuda.is_available(); torch.nn.Conv2d(3, 8, 3).cuda()(torch.rand(1, 3, 64, 64).cuda()).cpu(); print('It works.')"
if ($LASTEXITCODE) {
    Stop-Because "The graphics card could not be used. Update its driver from nvidia.com/drivers, restart, and run Install again. It will carry on from here."
}
Remove-Item -Recurse -Force -LiteralPath "$Target\cache"
Set-Content -LiteralPath "$Target\installed.txt" -Value $cuda

if (-not $NoShortcut) {
    $link = (New-Object -ComObject WScript.Shell).CreateShortcut((Join-Path ([Environment]::GetFolderPath('Desktop')) 'Volleyball Highlights.lnk'))
    $link.TargetPath = "$Target\Start.bat"
    $link.WorkingDirectory = $Target
    $link.IconLocation = "$env:SystemRoot\System32\imageres.dll,18"
    $link.Save()
    Write-Host "`nDone. Open Volleyball Highlights from the desktop." -ForegroundColor Green
}
