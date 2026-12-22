Push-Location $PSScriptRoot
try {
    npx eas build --profile preview --platform android --non-interactive
    if ($LASTEXITCODE -ne 0) {
        exit $LASTEXITCODE
    }
} catch {
    Write-Error $_
    exit 1
} finally {
    Pop-Location
}

