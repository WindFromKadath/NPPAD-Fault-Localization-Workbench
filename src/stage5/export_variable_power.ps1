[CmdletBinding()]
param(
    [Parameter(Mandatory)][string]$OutputDir,
    [string]$Workbench = (Join-Path $PSScriptRoot '../..')
)
$ErrorActionPreference = 'Stop'
$Workbench = (Resolve-Path -LiteralPath $Workbench).Path
$source = Join-Path $Workbench 'data/raw/NPPAD/Variable_Power_Data'
$baseline = Join-Path $Workbench 'data/processed/stage4/train533_baseline_var86.json'
$vars = (Get-Content -Raw -LiteralPath $baseline | ConvertFrom-Json -AsHashtable).variables.Keys
$fields = @('TIME') + @($vars)
if ($fields.Count -ne 87 -or @($fields | Where-Object { $_ -notmatch '^[A-Z0-9]+$' }).Count) {
    throw 'Expected TIME plus the frozen 86 columns.'
}

$checksums = @{}
Import-Csv -LiteralPath (Join-Path $source 'file_checksums.csv') | ForEach-Object {
    $checksums["$($_.target_directory)/$($_.target_file)"] = $_.target_sha256
}
$manifest = @(Import-Csv -LiteralPath (Join-Path $source 'manifest.csv'))
if ($manifest.Count -ne 12) { throw 'Expected all 12 published variable-power scenarios.' }
$null = New-Item -ItemType Directory -Force -Path $OutputDir
$culture = [System.Globalization.CultureInfo]::InvariantCulture
$encoding = [System.Text.UTF8Encoding]::new($false)
$query = 'SELECT ' + (($fields | ForEach-Object { "[$_]" }) -join ',') + ' FROM [PlotData] ORDER BY [TIME]'
$records = foreach ($row in $manifest) {
    $id = $row.scenario_id
    if ($id -notmatch '^[A-Z]+_[0-9]+_to_[0-9]+$' -or $row.operation_file -ne 'case1.mdb' -or
        $row.transient_report_file -ne 'case1.txt') { throw "Unexpected source layout for $id." }
    $rawRel = "$id/$($row.operation_file)"
    $reportRel = "$id/$($row.transient_report_file)"
    $rawPath = Join-Path $source $rawRel
    foreach ($rel in @($rawRel, $reportRel)) {
        $sha = (Get-FileHash -LiteralPath (Join-Path $source $rel) -Algorithm SHA256).Hash
        if ($sha -ne $checksums[$rel]) { throw "Upstream checksum mismatch for $rel." }
    }
    $csvPath = Join-Path $OutputDir "$id.csv"
    $builder = [System.Data.Odbc.OdbcConnectionStringBuilder]::new()
    $builder['Driver'] = 'Microsoft Access Driver (*.mdb, *.accdb)'
    $builder['DBQ'] = $rawPath.PSObject.BaseObject
    $builder['ReadOnly'] = '1'
    $conn = [System.Data.Odbc.OdbcConnection]::new($builder.ConnectionString)
    try {
        $conn.Open()
        $command = $conn.CreateCommand()
        $command.CommandText = $query
        $reader = $command.ExecuteReader()
        try {
            $lines = [System.Collections.Generic.List[string]]::new()
            $lines.Add(($fields -join ','))
            while ($reader.Read()) {
                $values = for ($i = 0; $i -lt $fields.Count; $i++) {
                    $value = $reader.GetValue($i)
                    if ($value -is [DBNull]) { throw "$id contains a missing $($fields[$i]) sample." }
                    $value.ToString('R', $culture)
                }
                $lines.Add(($values -join ','))
            }
            if ($lines.Count -lt 2) { throw "No data in $id." }
            [System.IO.File]::WriteAllLines($csvPath, $lines, $encoding)
        } finally { $reader.Dispose() }
    } finally { $conn.Dispose() }
    [pscustomobject]@{
        trace_id = $id
        group_id = "$($row.start_power_pct)_to_$($row.end_power_pct)"
        fault_code = if ($row.fault_code -eq 'NA') { 'NORMAL' } else { $row.fault_code }
        onset_s = if ($row.injection_time_s -eq 'NA') { '' } else { $row.injection_time_s }
        source_relpath = $rawRel
        source_sha256 = $checksums[$rawRel].ToLowerInvariant()
        csv_relpath = "$id.csv"
        csv_sha256 = (Get-FileHash -LiteralPath $csvPath -Algorithm SHA256).Hash.ToLowerInvariant()
        source_ref = 'https://github.com/thu-inet/NuclearPowerPlantAccidentData/tree/a8d54ed0ed2c037bd39938d51f46c8f0df94b002/Variable_Power_Data'
    }
}
$records | Export-Csv -LiteralPath (Join-Path $OutputDir 'manifest.csv') -Encoding utf8
