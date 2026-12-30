param(
    [string]$OutputDirectory = "backups",
    [string]$ComposeFile = "docker-compose.yml"
)

$ErrorActionPreference = "Stop"

if (-not (Test-Path $ComposeFile)) {
    throw "Compose file not found: $ComposeFile"
}

New-Item -ItemType Directory -Force -Path $OutputDirectory | Out-Null
$timestamp = Get-Date -Format "yyyyMMdd-HHmmss"
$output = Join-Path $OutputDirectory "chaintrace-$timestamp.sql"

docker compose -f $ComposeFile exec -T db sh -c `
    'exec mysqldump --single-transaction --routines --triggers -uroot -p"$MYSQL_ROOT_PASSWORD" "$MYSQL_DATABASE"' |
    Set-Content -Encoding ascii $output

if ((Get-Item $output).Length -eq 0) {
    Remove-Item -LiteralPath $output -Force
    throw "MySQL backup failed or produced an empty file."
}

Write-Output "Backup created: $output"
