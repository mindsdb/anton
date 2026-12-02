# Check the access list a standard Windows account gets on a project's .anton.
#
# The runner's own account is an administrator, so the Windows test steps
# never show what anton can set without that right. This makes a local
# standard account, has it start a workspace in a project outside its
# profile (Workspace.initialize(private=True), as the CLI's start does), and
# then reads the list the account left on the project's .anton and on each
# entry in it. The list must be protected from its parent's, and must give
# full control to SYSTEM, Administrators and that account and to no one else.
# Any other result, or a run that fails, fails the step.
#
# The account runs through a scheduled task, which logs it on with its own
# profile and environment, as a standard user's own start would. Its Python
# and anton sit under a folder every local account can read, since the
# runner's own uv folders are in the administrator's profile.

$ErrorActionPreference = 'Stop'
Set-StrictMode -Version Latest

$root = Join-Path $env:SystemDrive 'anton-standard-user'
$work = Join-Path $root 'work'
$project = Join-Path $work 'project'
$python = Join-Path $root 'venv\Scripts\python.exe'
$runner = Join-Path $root 'run.cmd'
$log = Join-Path $work 'start.log'
$exitFile = Join-Path $work 'start.exit'
$name = 'anton-ci-user'
$task = 'anton-ci-standard-user'
# At most 14 characters, so net user asks no question. It never leaves the runner.
$password = 'Aa1!' + [guid]::NewGuid().ToString('N').Substring(0, 10)

function Assert-Exit([string] $what) {
    if ($LASTEXITCODE -ne 0) { throw "$what exited with status $LASTEXITCODE" }
}

New-Item -ItemType Directory -Path $project -Force | Out-Null

# A Python and anton the account can read and run: uv's cache, its Python
# and the environment all go under $root, and files are copied, not linked,
# so each takes the folder's list rather than one from the runner's profile.
$env:UV_CACHE_DIR = Join-Path $root 'uv-cache'
$env:UV_PYTHON_INSTALL_DIR = Join-Path $root 'python'
$env:UV_PROJECT_ENVIRONMENT = Join-Path $root 'venv'
$env:UV_LINK_MODE = 'copy'
uv sync --locked --no-dev --no-editable --python 3.12 --python-preference only-managed
Assert-Exit 'uv sync'

Set-Content -LiteralPath (Join-Path $root 'start.py') -Encoding ascii -Value @'
import sys
from pathlib import Path

from anton.workspace import Workspace

Workspace(Path(sys.argv[1])).initialize(private=True)
'@
# The redirection comes first, so cmd never reads the status as a handle number.
Set-Content -LiteralPath $runner -Encoding ascii -Value @(
    '@echo off'
    "`"$python`" `"$(Join-Path $root 'start.py')`" `"$project`" > `"$log`" 2>&1"
    ">`"$exitFile`" echo %ERRORLEVEL%"
)

net user $name $password /add | Out-Null
Assert-Exit 'net user /add'
try {
    $sid = [System.Security.Principal.NTAccount]::new($env:COMPUTERNAME, $name).Translate(
        [System.Security.Principal.SecurityIdentifier]).Value
    # The account writes the project's .anton, its log and its exit status here.
    icacls $work /grant "*${sid}:(OI)(CI)M" | Out-Null
    Assert-Exit 'icacls /grant'

    schtasks /Create /TN $task /TR $runner /SC ONCE /ST 23:59 /RU "$env:COMPUTERNAME\$name" /RP $password /RL LIMITED /F | Out-Null
    Assert-Exit 'schtasks /Create'
    schtasks /Run /TN $task | Out-Null
    Assert-Exit 'schtasks /Run'

    $deadline = (Get-Date).AddMinutes(3)
    $status = ''
    while (-not $status) {
        if ((Get-Date) -gt $deadline) {
            schtasks /Query /TN $task /V /FO LIST
            throw "The standard account's start did not finish within 3 minutes"
        }
        Start-Sleep -Seconds 2
        if (Test-Path -LiteralPath $exitFile) {
            # cmd makes the file before it writes the status, so a read in between finds it
            # empty, which Get-Content returns as null: the next poll reads it again.
            $text = Get-Content -LiteralPath $exitFile -Raw
            if ($text) { $status = $text.Trim() }
        }
    }
    Get-Content -LiteralPath $log
    if ($status -ne '0') { throw "The standard account's start exited with status $status" }

    $anton = Join-Path $project '.anton'
    icacls $anton
    $expected = @('S-1-5-18', 'S-1-5-32-544', $sid)
    $acl = Get-Acl -LiteralPath $anton
    if (-not $acl.AreAccessRulesProtected) { throw "$anton still takes entries from its parent's list" }
    $owner = $acl.GetOwner([System.Security.Principal.SecurityIdentifier]).Value
    if ($owner -ne $sid) { throw "$anton belongs to $owner, not to the standard account $sid" }
    $rules = @($acl.GetAccessRules($true, $true, [System.Security.Principal.SecurityIdentifier]))
    foreach ($rule in $rules) {
        $who = $rule.IdentityReference.Value
        $full = $rule.AccessControlType -eq 'Allow' -and $rule.FileSystemRights -eq 'FullControl'
        $passedDown = $rule.InheritanceFlags -eq 'ContainerInherit, ObjectInherit' -and $rule.PropagationFlags -eq 'None'
        if ($rule.IsInherited -or $who -notin $expected -or -not $full -or -not $passedDown) {
            throw "$anton holds an entry the owner-only list doesn't: $who $($rule.AccessControlType) $($rule.FileSystemRights) $($rule.InheritanceFlags)"
        }
    }
    $named = @($rules | ForEach-Object { $_.IdentityReference.Value } | Sort-Object -Unique)
    if (Compare-Object $named @($expected | Sort-Object -Unique)) {
        throw "$anton grants $($named -join ', '), not SYSTEM, Administrators and $sid"
    }

    # Every entry the start made in .anton takes the folder's grants and nothing else.
    $entries = @(Get-ChildItem -LiteralPath $anton -Recurse -Force)
    if (-not $entries) { throw "The standard account's start left $anton empty" }
    foreach ($entry in $entries) {
        $theirs = @((Get-Acl -LiteralPath $entry.FullName).GetAccessRules(
                $true, $true, [System.Security.Principal.SecurityIdentifier]) |
            ForEach-Object { $_.IdentityReference.Value } | Where-Object { $_ -notin $expected })
        if ($theirs) { throw "$($entry.FullName) grants $($theirs -join ', ') beside the owner-only list" }
    }
    Write-Host "The standard account's .anton holds only SYSTEM, Administrators and $sid, and so does each of its $($entries.Count) entries"
}
finally {
    schtasks /Delete /TN $task /F 2>$null | Out-Null
    net user $name /delete | Out-Null
}
