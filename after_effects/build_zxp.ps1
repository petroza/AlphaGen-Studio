# Podepsany panel AlphaGen Studio pro After Effects (.zxp) - firemni PC bez PlayerDebugMode.
#
#   powershell -ExecutionPolicy Bypass -File after_effects\build_zxp.ps1
#     -> after_effects\AlphaGenStudio-AE.zxp (instaluje install.bat)
#
# Potrebuje ZXPSignCmd.exe (Adobe, github.com/Adobe-CEP/CEP-Resources -> ZXPSignCMD\4.x\win64) v after_effects\tools\.
# Certifikat: vlastni (self-signed) na 10 let - CEP ho prijme. Vytvori se pri prvnim behu do
# after_effects\cert\ (heslo v cert\password.txt; slozka je v .gitignore). Firemni .p12 od IT: -Cert cesta -Password heslo.
# Bez diakritiky zamerne: PowerShell 5.1 cte .ps1 bez BOM jako ANSI.
param(
    [string]$Cert = '',
    [string]$Password = '',
    [string]$Tsa = ''   # ZXPSignCmd 4.1.103 (win64) pada s casovym razitkem - bez nej plati podpis do expirace certifikatu (10 let)
)
$ErrorActionPreference = 'Stop'
$here = $PSScriptRoot
$sign = Join-Path $here 'tools\ZXPSignCmd.exe'
$out = Join-Path $here 'AlphaGenStudio-AE.zxp'
if (-not (Test-Path $sign)) { throw "Missing $sign - download ZXPSignCmd.exe (Adobe-CEP/CEP-Resources, ZXPSignCMD, win64)." }

if (-not $Cert) {
    $Cert = Join-Path $here 'cert\AlphaGenStudio.p12'
    $pwFile = Join-Path $here 'cert\password.txt'
    if (-not (Test-Path $Cert)) {
        New-Item -ItemType Directory -Force (Split-Path $Cert) | Out-Null
        $chars = [char[]]'ABCDEFGHJKLMNPQRSTUVWXYZabcdefghijkmnopqrstuvwxyz23456789'
        $Password = -join (1..24 | ForEach-Object { $chars | Get-Random })
        Set-Content -Path $pwFile -Value $Password -Encoding ascii -NoNewline
        & $sign -selfSignedCert CZ Praha 'Petr Zavorka' 'AlphaGen Studio' $Password $Cert -validityDays 3650
        if ($LASTEXITCODE) { throw 'Creating the certificate failed.' }
        Write-Host "New certificate: $Cert"
    }
    if (-not $Password) { $Password = (Get-Content $pwFile -Raw).Trim() }
}
if (-not $Password) { throw 'Password for the certificate is missing (-Password).' }

# do balicku jen panel bez ladicich souboru; podpis kryje kazdy soubor -> zmena panelu = novy .zxp
$stage = Join-Path $env:TEMP ('agzxp-' + [guid]::NewGuid().ToString('N').Substring(0, 8))
Copy-Item -Recurse (Join-Path $here 'panel') $stage
Remove-Item -Force -ErrorAction SilentlyContinue (Join-Path $stage '.debug')
if (Test-Path $out) { Remove-Item -Force $out }
if ($Tsa) { & $sign -sign $stage $out $Cert $Password -tsa $Tsa } else { & $sign -sign $stage $out $Cert $Password }
$code = $LASTEXITCODE
Remove-Item -Recurse -Force $stage
if ($code) { throw "Signing failed (code $code). " }
& $sign -verify $out -certinfo
Write-Host "Signed package: $out"
