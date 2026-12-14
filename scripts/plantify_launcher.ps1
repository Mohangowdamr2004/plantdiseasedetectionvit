# Plantify launcher (Windows PowerShell 5.1).  Used by START_PLANTIFY.bat / STOP_PLANTIFY.bat.
#   start   : check Python 3.11 + .venv-1 (create / repair it from requirements.txt when needed), check Node/npm (npm install only when needed),
#             start the Flask backend (python -m backend.app, never legacy_flask_app) and the React/Vite dev server, wait for both, verify the
#             browser -> Vite proxy -> Flask path, open the browser and supervise both processes in the foreground.
#   stop    : stop only the processes this launcher started (PID file + command-line check).
#   status  : print what is listening and the backend health summary.
# Switches: -Detach (return after the checks and leave the servers running; used by automated tests), -NoBrowser.
# Closing the launcher window or pressing Ctrl+C / Q stops both servers (a Windows job object kills them even if the window is simply closed).
param(
    [ValidateSet('start', 'stop', 'status')][string]$Action = 'start',
    [switch]$Detach,
    [switch]$NoBrowser
)
$ErrorActionPreference = 'Stop'
$Root = Split-Path -Parent $PSScriptRoot
$VenvDir = Join-Path $Root '.venv-1'
$Py = Join-Path $VenvDir 'Scripts\python.exe'
$Requirements = Join-Path $Root 'requirements.txt'
$CheckEnv = Join-Path $Root 'scripts\check_env.py'
$FrontDir = Join-Path $Root 'frontend-react'
$ViteJs = Join-Path $FrontDir 'node_modules\vite\bin\vite.js'
$LogDir = Join-Path $Root 'logs'
$RunDir = Join-Path $Root '.run'
$PidFile = Join-Path $RunDir 'plantify.pids.json'
$SecretFile = Join-Path $RunDir 'dev_secret.key'
$BackPort = if ($env:PLANTIFY_PORT -match '^\d+$') { [int]$env:PLANTIFY_PORT } else { 5000 }
$FrontPort = if ($env:PLANTIFY_FRONTEND_PORT -match '^\d+$') { [int]$env:PLANTIFY_FRONTEND_PORT } else { 5173 }
$BackUrl = "http://127.0.0.1:$BackPort"
$FrontUrl = "http://localhost:$FrontPort"

function Say($msg, $color = 'Gray') { Write-Host ("[plantify] " + $msg) -ForegroundColor $color }
function Fail($msg) { Write-Host ("[plantify] ERROR: " + $msg) -ForegroundColor Red; exit 1 }

function Get-CmdLine([int]$ProcId) {
    $p = Get-CimInstance Win32_Process -Filter "ProcessId=$ProcId" -ErrorAction SilentlyContinue
    if ($p) { return [string]$p.CommandLine } else { return '' }
}
function Get-PortOwner([int]$Port) {
    $c = Get-NetTCPConnection -LocalPort $Port -State Listen -ErrorAction SilentlyContinue | Select-Object -First 1
    if ($c) { return [int]$c.OwningProcess } else { return 0 }
}
function Get-Health {
    try { return Invoke-RestMethod -Uri "$BackUrl/api/health" -TimeoutSec 5 -UseBasicParsing } catch { return $null }
}
function Unwrap($h) { if ($h -and $h.data) { return $h.data } else { return $h } }
function Is-PlantifyBackend {
    $h = Unwrap (Get-Health)
    return ($h -and $h.service -eq 'plantify-backend')
}
function Stop-Tree([int]$ProcId) { & taskkill.exe /PID $ProcId /T /F 2>&1 | Out-Null }
function Tail-Log($file, $n = 25) {
    if (Test-Path $file) { Write-Host ("---- last lines of " + $file + " ----") -ForegroundColor Yellow; Get-Content $file -Tail $n | ForEach-Object { Write-Host $_ } }
}
function Read-Pids { if (Test-Path $PidFile) { try { return Get-Content $PidFile -Raw | ConvertFrom-Json } catch { return $null } } return $null }
function Write-Pids($back, $front) { @{ backend = $back; frontend = $front; launcher = $PID; backend_port = $BackPort; frontend_port = $FrontPort } | ConvertTo-Json | Set-Content $PidFile }

# run a native program, never throw on stderr output; returns @{ Code; Out }
function Invoke-Native([string]$Exe, [string[]]$ArgList) {
    $old = $ErrorActionPreference; $ErrorActionPreference = 'Continue'
    try {
        $out = & $Exe @ArgList 2>&1 | ForEach-Object { "$_" }
        return @{ Code = $LASTEXITCODE; Out = @($out) }
    } catch { return @{ Code = -1; Out = @($_.Exception.Message) } }
    finally { $ErrorActionPreference = $old }
}

function Stop-Owned {
    $rec = Read-Pids
    if (-not $rec) { Say 'nothing recorded as started by this launcher.'; return }
    Remove-Item $PidFile -Force -ErrorAction SilentlyContinue      # first: a supervising launcher window sees this and ends quietly
    foreach ($name in 'backend', 'frontend') {
        $id = [int]($rec.$name)
        if ($id -le 0) { continue }
        $cmd = Get-CmdLine $id
        $expect = if ($name -eq 'backend') { 'backend.app' } else { 'vite' }
        if ($cmd -and $cmd -like "*$expect*") { Stop-Tree $id; Say "stopped $name (PID $id)" 'Green' }
        else { Say "$name PID $id is no longer running (or is not a Plantify process) - left alone." }
    }
}

if ($Action -eq 'stop') { Stop-Owned; exit 0 }

if ($Action -eq 'status') {
    foreach ($pt in $BackPort, $FrontPort) {
        $o = Get-PortOwner $pt
        if ($o) { Say ("port $pt : PID $o  " + (Get-CmdLine $o)) } else { Say "port $pt : free" }
    }
    $h = Unwrap (Get-Health)
    if ($h) { Say ("backend health: " + $h.status + "; models: " + ($h.models_available -join ', ')) 'Green' } else { Say 'backend health: no answer' 'Yellow' }
    exit 0
}

# ====================================================================== start
Set-Location $Root
$env:VIRTUAL_ENV = $null          # never inherit another environment
Write-Host ''
Say "project folder: $Root" 'Cyan'
if (-not (Test-Path (Join-Path $Root 'backend\app.py'))) { Fail 'backend\app.py is missing - this is not the Plantify project folder.' }
if (-not (Test-Path $Requirements)) { Fail "requirements.txt is missing in $Root." }

# ---- already running? (a second double-click must not start duplicate servers)
$rec = Read-Pids
if ($rec -and $rec.launcher -and ([int]$rec.launcher -ne $PID)) {
    $lc = Get-CmdLine ([int]$rec.launcher)
    if ($lc -like '*plantify_launcher*' -and (Is-PlantifyBackend) -and (Get-PortOwner $FrontPort)) {
        Say 'Plantify is ALREADY RUNNING (started by another launcher window) - not starting a second copy.' 'Yellow'
        Say "Frontend: $FrontUrl      Backend API: $BackUrl" 'Cyan'
        if (-not $NoBrowser) { Start-Process $FrontUrl }
        Say 'To stop it run STOP_PLANTIFY.bat or press Q in the original launcher window.'
        Start-Sleep -Seconds 4
        exit 0
    }
}

# ---- 1. Python 3.11
function Find-BasePython {
    $cands = New-Object System.Collections.Generic.List[string]
    $r = Invoke-Native 'py' @('-3.11', '-c', 'import sys;print(sys.executable)')
    if ($r.Code -eq 0 -and $r.Out.Count -gt 0) { $cands.Add($r.Out[-1]) }
    foreach ($p in "$env:LOCALAPPDATA\Programs\Python\Python311\python.exe", "$env:ProgramFiles\Python311\python.exe", "C:\Python311\python.exe") { $cands.Add($p) }
    $w = Get-Command python -ErrorAction SilentlyContinue
    if ($w) { $cands.Add($w.Source) }
    foreach ($c in $cands) {
        if (-not $c -or -not (Test-Path $c)) { continue }
        if ($c -like '*\.venv*') { continue }
        $v = Invoke-Native $c @('-c', 'import sys;print(sys.version_info[0],sys.version_info[1])')   # no double quotes: PowerShell 5.1 strips them from native arguments
        if ($v.Code -eq 0 -and $v.Out[-1] -eq '3 11') { return $c }
    }
    return $null
}

function Test-VenvRuns {
    if (-not (Test-Path $Py)) { return $false }
    $r = Invoke-Native $Py @('-c', 'import sys;print(sys.version_info[:2])')
    return ($r.Code -eq 0 -and ($r.Out -join ' ') -match '\(3, 11\)')
}

Say 'checking Python 3.11 ...'
$Base = Find-BasePython
if (-not $Base) { Fail 'Python 3.11 was not found. Install it from https://www.python.org/downloads/release/python-3114/ (tick "Add python.exe to PATH"), then start again.' }
Say "Python 3.11: $Base" 'Green'

Say 'checking the virtual environment .venv-1 ...'
if (-not (Test-VenvRuns)) {
    if (Test-Path $VenvDir) {
        $aside = "$VenvDir-broken-" + (Get-Date -Format 'yyyyMMdd-HHmmss')
        Say "the existing .venv-1 is unusable (wrong or missing Python) - keeping it as $(Split-Path $aside -Leaf) and creating a fresh one." 'Yellow'
        Move-Item -LiteralPath $VenvDir -Destination $aside
    } else { Say 'creating .venv-1 ...' 'Yellow' }
    $r = Invoke-Native $Base @('-m', 'venv', $VenvDir)
    if ($r.Code -ne 0 -or -not (Test-Path $Py)) { $r.Out | ForEach-Object { Write-Host $_ }; Fail 'could not create .venv-1 (see the message above).' }
}
$chk = Invoke-Native $Py @($CheckEnv)
if ($chk.Code -ne 0) {
    Say 'the environment is missing packages (details below); installing from requirements.txt - the first time this downloads about 3 GB and can take several minutes ...' 'Yellow'
    $chk.Out | Where-Object { $_ -match '^(MISSING|MISMATCH)' } | ForEach-Object { Write-Host ("    " + $_) -ForegroundColor DarkYellow }
    $old = $ErrorActionPreference; $ErrorActionPreference = 'Continue'
    & $Py -m pip install -r $Requirements --disable-pip-version-check
    $rc = $LASTEXITCODE; $ErrorActionPreference = $old
    if ($rc -ne 0) { Fail 'pip install failed (see the output above: usually no internet connection or too little disk space). Fix it and start again.' }
    $chk = Invoke-Native $Py @($CheckEnv)
    if ($chk.Code -ne 0) { $chk.Out | ForEach-Object { Write-Host $_ }; Fail 'the environment is still incomplete after installing (see above).' }
}
Say ("environment OK: " + ($chk.Out | Select-Object -First 1)) 'Green'

# ---- 2. Node / npm / frontend dependencies
Say 'checking Node.js / npm ...'
$node = Get-Command node -ErrorAction SilentlyContinue
$npm = Get-Command npm -ErrorAction SilentlyContinue
if (-not $node -or -not $npm) { Fail 'Node.js / npm was not found on PATH. Install Node.js 18 or newer (LTS) from https://nodejs.org and start again.' }
$nv = (& node --version) -replace '^v', ''
if ([int]($nv.Split('.')[0]) -lt 18) { Fail "Node.js $nv is too old; Plantify's frontend needs Node.js 18 or newer (https://nodejs.org)." }
Say "Node.js v$nv" 'Green'
$modStamp = Join-Path $FrontDir 'node_modules\.package-lock.json'
$needInstall = -not (Test-Path $ViteJs) -or -not (Test-Path (Join-Path $FrontDir 'node_modules\react\package.json')) -or -not (Test-Path $modStamp) -or `
    ((Get-Item (Join-Path $FrontDir 'package.json')).LastWriteTime -gt (Get-Item $modStamp).LastWriteTime)
if ($needInstall) {
    Say 'frontend dependencies are missing or outdated - running npm install (only needed once) ...' 'Yellow'
    Push-Location $FrontDir; & cmd.exe /c 'npm install --no-audit --no-fund'; $rc = $LASTEXITCODE; Pop-Location
    if ($rc -ne 0 -or -not (Test-Path $ViteJs)) { Fail 'npm install failed; fix the error above (usually no internet connection) and start again.' }
}
New-Item -ItemType Directory -Force $LogDir, $RunDir | Out-Null

# ---- 3. configuration for a LOCAL run (real environment variables beat backend\.env; backend\.env is never modified)
if (-not $env:PLANTIFY_ENV) { $env:PLANTIFY_ENV = 'development' }
if (-not $env:PLANTIFY_COOKIE_SECURE -and $env:PLANTIFY_ENV -ne 'production') { $env:PLANTIFY_COOKIE_SECURE = '0' }
if (-not $env:PLANTIFY_CORS_ORIGINS) { $env:PLANTIFY_CORS_ORIGINS = "http://localhost:$FrontPort,http://127.0.0.1:$FrontPort" }
$env:PLANTIFY_PORT = "$BackPort"
$env:VITE_BACKEND_URL = $BackUrl                       # the Vite proxy target and the backend port always agree
$env:PYTHONUNBUFFERED = '1'
if (-not $env:PLANTIFY_SECRET_KEY) {
    # does backend\.env supply a real secret key?  (ask the application's own parser; nothing is printed)
    $probe = Invoke-Native $Py @('-c', 'import backend.config as c; print(1 if c.Config.SECRET_KEY else 0)')
    if (($probe.Out | Select-Object -Last 1) -ne '1') {
        if (-not (Test-Path $SecretFile)) {
            $b = New-Object byte[] 32; [System.Security.Cryptography.RandomNumberGenerator]::Create().GetBytes($b)
            ($b | ForEach-Object { $_.ToString('x2') }) -join '' | Set-Content -Path $SecretFile -NoNewline
        }
        $env:PLANTIFY_SECRET_KEY = (Get-Content $SecretFile -Raw).Trim()      # persistent per-computer development key (.run\, git-ignored): sessions survive restarts
    }
}
Say ("mode: PLANTIFY_ENV=" + $env:PLANTIFY_ENV + " (local development; backend\.env is left untouched)") 'Gray'

# ---- stale records from a previous run: stop only verified Plantify processes
if ($rec) { Say 'cleaning up processes recorded by a previous launcher run...'; Stop-Owned; Start-Sleep -Seconds 1 }

# ---- job object: the servers die with this window, even if it is simply closed (foreground mode only)
$jobOn = $false
if (-not $Detach) {
    try {
        Add-Type -TypeDefinition @'
using System; using System.Runtime.InteropServices;
public static class PlantifyJob {
  [StructLayout(LayoutKind.Sequential)] struct BASIC { public long a, b; public uint LimitFlags; public UIntPtr c, d; public uint e; public UIntPtr f; public uint g, h; }
  [StructLayout(LayoutKind.Sequential)] struct IOC { public ulong a, b, c, d, e, f; }
  [StructLayout(LayoutKind.Sequential)] struct EXT { public BASIC Basic; public IOC Io; public UIntPtr p, q, r, s; }
  [DllImport("kernel32.dll", CharSet = CharSet.Unicode)] static extern IntPtr CreateJobObject(IntPtr attr, string name);
  [DllImport("kernel32.dll")] static extern bool SetInformationJobObject(IntPtr job, int cls, IntPtr info, uint len);
  [DllImport("kernel32.dll")] static extern bool AssignProcessToJobObject(IntPtr job, IntPtr proc);
  [DllImport("kernel32.dll")] static extern IntPtr GetCurrentProcess();
  static IntPtr job;
  public static bool KillChildrenWithMe() {
    job = CreateJobObject(IntPtr.Zero, null); if (job == IntPtr.Zero) return false;
    EXT e = new EXT(); e.Basic.LimitFlags = 0x2000;                       // JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
    int len = Marshal.SizeOf(typeof(EXT)); IntPtr p = Marshal.AllocHGlobal(len);
    try { Marshal.StructureToPtr(e, p, false); if (!SetInformationJobObject(job, 9, p, (uint)len)) return false; } finally { Marshal.FreeHGlobal(p); }
    return AssignProcessToJobObject(job, GetCurrentProcess());          // every process started from here on belongs to the job
  }
}
'@
        $jobOn = [PlantifyJob]::KillChildrenWithMe()
    } catch { $jobOn = $false }
    if (-not $jobOn) { Say 'note: could not create the close-window safeguard; use Q / Ctrl+C or STOP_PLANTIFY.bat to stop the servers.' 'Yellow' }
}

# ---- 4. backend
$ownedBack = 0; $ownedFront = 0
$o = Get-PortOwner $BackPort
if ($o) {
    $cmd = Get-CmdLine $o
    if ($cmd -like '*legacy_flask_app*') { Fail "port $BackPort is used by the LEGACY Flask app (PID $o). Stop it first; Plantify uses backend.app only." }
    if (Is-PlantifyBackend) { Say "a Plantify backend is already running on port $BackPort (PID $o) - reusing it." 'Yellow' }
    else { Fail "port $BackPort is in use by another program (PID $o): $cmd" }
} else {
    Say 'starting the Flask backend (python -m backend.app); loading the models can take a minute ...' 'Yellow'
    $outLog = Join-Path $LogDir 'backend.out.log'; $errLog = Join-Path $LogDir 'backend.err.log'
    $bp = Start-Process -FilePath $Py -ArgumentList '-m', 'backend.app' -WorkingDirectory $Root -WindowStyle Hidden -PassThru -RedirectStandardOutput $outLog -RedirectStandardError $errLog
    $ownedBack = $bp.Id
    Write-Pids $ownedBack 0
    $deadline = (Get-Date).AddSeconds(240); $ready = $false
    while ((Get-Date) -lt $deadline) {
        Start-Sleep -Seconds 2
        if ($bp.HasExited) { Write-Host ''; Tail-Log $errLog; Remove-Item $PidFile -Force -ErrorAction SilentlyContinue; Fail "the backend exited during start-up (exit code $($bp.ExitCode)). Full log: $errLog" }
        if (Is-PlantifyBackend) { $ready = $true; break }
        Write-Host '.' -NoNewline
    }
    Write-Host ''
    if (-not $ready) { Tail-Log $errLog; Stop-Tree $ownedBack; Remove-Item $PidFile -Force -ErrorAction SilentlyContinue; Fail "the backend did not answer /api/health within 240 s. Full log: $errLog" }
}
$h = Unwrap (Get-Health)
Say ("backend ready: device=" + $h.device + "; models available: " + ($h.models_available -join ', ')) 'Green'
foreach ($need in 'vit_rw_v3', 'mobilenetv2_rw_v3') {
    if ($h.models_available -notcontains $need) { Say "WARNING: required model '$need' is not available (see $BackUrl/api/health -> models_unavailable)." 'Yellow' }
}

# ---- 5. frontend
$o = Get-PortOwner $FrontPort
if ($o) {
    $cmd = Get-CmdLine $o
    if ($cmd -like "*frontend-react*" -or $cmd -like '*vite*') { Say "a Vite dev server is already running on port $FrontPort (PID $o) - reusing it." 'Yellow' }
    else { if ($ownedBack) { Stop-Tree $ownedBack; Remove-Item $PidFile -Force -ErrorAction SilentlyContinue }; Fail "port $FrontPort is in use by another program (PID $o): $cmd" }
} else {
    Say 'starting the React/Vite dev server ...' 'Yellow'
    $fOut = Join-Path $LogDir 'frontend.out.log'; $fErr = Join-Path $LogDir 'frontend.err.log'
    $fp = Start-Process -FilePath 'node' -ArgumentList "`"$ViteJs`"", '--port', "$FrontPort", '--strictPort' -WorkingDirectory $FrontDir -WindowStyle Hidden -PassThru -RedirectStandardOutput $fOut -RedirectStandardError $fErr
    $ownedFront = $fp.Id
    Write-Pids $ownedBack $ownedFront
    $deadline = (Get-Date).AddSeconds(90); $ready = $false
    while ((Get-Date) -lt $deadline) {
        Start-Sleep -Seconds 1
        if ($fp.HasExited) { Tail-Log $fErr; Tail-Log $fOut; if ($ownedBack) { Stop-Tree $ownedBack }; Remove-Item $PidFile -Force -ErrorAction SilentlyContinue; Fail "Vite exited during start-up (exit code $($fp.ExitCode))." }
        try { $r = Invoke-WebRequest -Uri $FrontUrl -UseBasicParsing -TimeoutSec 3; if ($r.StatusCode -eq 200) { $ready = $true; break } } catch { }
    }
    if (-not $ready) { Tail-Log $fErr; Tail-Log $fOut; Stop-Tree $ownedFront; if ($ownedBack) { Stop-Tree $ownedBack }; Remove-Item $PidFile -Force -ErrorAction SilentlyContinue; Fail "the frontend did not answer on $FrontUrl within 90 s." }
}
Say "frontend ready: $FrontUrl" 'Green'

# ---- prove the frontend -> backend path (browser origin -> Vite proxy -> Flask), not just that processes exist
$via = $null
try { $via = Unwrap (Invoke-RestMethod -Uri "$FrontUrl/api/health" -TimeoutSec 10 -UseBasicParsing) } catch { }
if (-not $via -or $via.service -ne 'plantify-backend') {
    Tail-Log (Join-Path $LogDir 'frontend.err.log') 10
    if ($ownedFront) { Stop-Tree $ownedFront }; if ($ownedBack) { Stop-Tree $ownedBack }; Remove-Item $PidFile -Force -ErrorAction SilentlyContinue
    Fail "the frontend is up but $FrontUrl/api/health did not reach the Plantify backend (check the Vite proxy target and port $BackPort)."
}
Say 'verified: browser origin -> Vite proxy -> Flask API (/api/health through the frontend port) works.' 'Green'

if (-not $NoBrowser) { Start-Process $FrontUrl }
Write-Host ''
Write-Host '  ============================================================' -ForegroundColor Cyan
Write-Host "   PLANTIFY IS RUNNING" -ForegroundColor Cyan
Write-Host "   Frontend (open this) : $FrontUrl" -ForegroundColor Cyan
Write-Host "   Backend API          : $BackUrl   (health: $BackUrl/api/health)" -ForegroundColor Cyan
Write-Host "   Logs                 : $LogDir" -ForegroundColor Cyan
Write-Host '  ============================================================' -ForegroundColor Cyan
if ($Detach) { Say 'detached: use STOP_PLANTIFY.bat to stop what was started here.'; exit 0 }
Say 'Keep this window open. Press Q or Ctrl+C - or just close the window - to stop Plantify (or run STOP_PLANTIFY.bat).' 'Cyan'

$why = ''
try {
    while ($true) {
        Start-Sleep -Seconds 2
        if (-not (Test-Path $PidFile)) { $why = 'stopped by STOP_PLANTIFY.bat'; break }
        if ($ownedBack -and -not (Get-Process -Id $ownedBack -ErrorAction SilentlyContinue)) {
            Start-Sleep -Seconds 1; if (-not (Test-Path $PidFile)) { $why = 'stopped by STOP_PLANTIFY.bat'; break }
            Tail-Log (Join-Path $LogDir 'backend.err.log'); Say 'the backend process stopped unexpectedly.' 'Red'; break
        }
        if ($ownedFront -and -not (Get-Process -Id $ownedFront -ErrorAction SilentlyContinue)) {
            Start-Sleep -Seconds 1; if (-not (Test-Path $PidFile)) { $why = 'stopped by STOP_PLANTIFY.bat'; break }
            Tail-Log (Join-Path $LogDir 'frontend.err.log'); Say 'the frontend process stopped unexpectedly.' 'Red'; break
        }
        try { if ([Console]::KeyAvailable) { $k = [Console]::ReadKey($true); if ($k.Key -eq 'Q') { break } } } catch { }   # no console (redirected input): Ctrl+C / STOP_PLANTIFY.bat still work
    }
} finally {
    Say ('shutting down ' + $why + ' ...') 'Yellow'
    if (Test-Path $PidFile) { Stop-Owned }
}
