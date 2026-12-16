param([switch]$Open)

$ErrorActionPreference = 'Stop'
$source = 'tex/dacn_vi/main.tex'
$output = 'build/dacn_vi/compiled'
$pdf = Join-Path $PSScriptRoot "$output/main.pdf"
$targetPdf = Join-Path $PSScriptRoot 'tex/dacn_vi/main.pdf'
$tinyTeXBin = Join-Path $env:LOCALAPPDATA 'TinyTeX\bin\windows'
$originalPath = $env:Path

# Windows Perl in latexmk can lose Vietnamese characters in the project path.
$usedDrives = [IO.DriveInfo]::GetDrives().Name
$drive = 'Z:', 'Y:', 'X:', 'W:', 'V:' |
    Where-Object { "$_\" -notin $usedDrives } |
    Select-Object -First 1
if (-not $drive) {
    throw 'Free one drive letter from V: through Z: to build the report.'
}

subst.exe $drive $PSScriptRoot
if ($LASTEXITCODE -ne 0) {
    throw "Could not map $drive to the report folder."
}

try {
    Push-Location -LiteralPath "$drive\"
    try {
        if (Test-Path (Join-Path $tinyTeXBin 'latexmk.exe')) {
            $env:Path = "$tinyTeXBin;$env:Path"
        }
        $latexmk = Get-Command latexmk -CommandType Application -ErrorAction SilentlyContinue |
            Select-Object -First 1
        if (-not $latexmk) {
            throw 'latexmk is required. Install TeX Live or TinyTeX first.'
        }

        New-Item -ItemType Directory -Force -Path $output | Out-Null
        & $latexmk.Source -lualatex -synctex=1 -interaction=nonstopmode -halt-on-error -file-line-error "-outdir=$output" $source
        if ($LASTEXITCODE -ne 0) {
            throw "latexmk exited with code $LASTEXITCODE. See $output/main.log."
        }
    } finally {
        Pop-Location
    }
} finally {
    $env:Path = $originalPath
    subst.exe $drive /d
}

Copy-Item -LiteralPath $pdf -Destination $targetPdf -Force

if ($Open) {
    # Windows PDF viewers can keep the opened file locked during later builds.
    $previewDirectory = Join-Path $PSScriptRoot 'build/dacn_vi/previews'
    New-Item -ItemType Directory -Force -Path $previewDirectory | Out-Null
    $preview = Join-Path $previewDirectory ('bao-cao-{0:yyyyMMdd-HHmmssfff}.pdf' -f (Get-Date))
    Copy-Item -LiteralPath $targetPdf -Destination $preview
    Invoke-Item -LiteralPath $preview
    Write-Output $preview
} else {
    Write-Output $targetPdf
}
