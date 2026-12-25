; Radeon VSR — Unified Signed Windows 11 Installer (Inno Setup 6)
; Installs:
;   - radeon-vsr.exe (single native binary, Medium IL asInvoker)
;   - onnxruntime.dll + DirectML.dll (lazy-loaded on demand by Layer B only)
;   - Verified SHA-256 DirectML FP16 models (models/manifest.json + models/packed/*.onnx)
;   - Browser MV3 WebGPU extension bundle + mpv/MPCVR hooks
;   - Sparse MSIX registration via Add-AppxPackage with Flags: runasoriginaluser (Win11 24H2+ borderless WGC + StartupTask)
;   - All 3 HKCU Native Messaging keys (Chrome, Edge, Brave) via --register-native-host (runasoriginaluser)

#define MyAppName "Radeon VSR"
#define MyAppVersion "0.2.0"
#define MyAppPublisher "Radeon VSR Local Publisher"
#define MyAppExeName "radeon-vsr.exe"

[Setup]
AppId={{B4828E5C-1D44-4E0A-9C37-3C7A934D7B01}
AppName={#MyAppName}
AppVersion={#MyAppVersion}
AppPublisher={#MyAppPublisher}
DefaultDirName={autopf}\RadeonVSR
DefaultGroupName={#MyAppName}
ArchitecturesAllowed=x64compatible
ArchitecturesInstallIn64BitMode=x64compatible
OutputDir=Output
OutputBaseFilename=RadeonVSR-Setup-{#MyAppVersion}
Compression=lzma2/max
SolidCompression=yes
WizardStyle=modern
PrivilegesRequired=admin
UninstallDisplayIcon={app}\{#MyAppExeName}
; Optional: configure ISCC SignTool named "RadeonVSR" -> powershell -ExecutionPolicy Bypass -File scripts\sign.ps1 $f
; SignTool=RadeonVSR

[Languages]
Name: "english"; MessagesFile: "compiler:Default.isl"
Name: "russian"; MessagesFile: "compiler:Languages\Russian.isl"

[Tasks]
Name: "mpvhook"; Description: "Configure native raw YUV ArtCNN + OLED HDR hook for mpv"; GroupDescription: "Optional player hooks:"; Flags: unchecked

[Files]
; Core single binary + Sparse MSIX external-location package
Source: "..\target\release\radeon-vsr.exe"; DestDir: "{app}"; Flags: ignoreversion
Source: "RadeonVSR_Sparse.msix"; DestDir: "{app}"; Flags: ignoreversion

; Lazy-loaded DirectML / ONNX Runtime DLLs (copied into installer\runtime\ before running ISCC)
Source: "runtime\onnxruntime.dll"; DestDir: "{app}"; Flags: ignoreversion skipifsourcedoesntexist
Source: "runtime\DirectML.dll"; DestDir: "{app}"; Flags: ignoreversion skipifsourcedoesntexist

; Verified DirectML FP16 models + manifest.json (SHA-256 checked at load time)
Source: "..\models\manifest.json"; DestDir: "{app}\models"; Flags: ignoreversion
Source: "..\models\packed\*.onnx"; DestDir: "{app}\models\packed"; Flags: ignoreversion skipifsourcedoesntexist

; Browser extension (unpacked dev build with stable Extension ID) + player hooks
Source: "..\extension\dist\*"; DestDir: "{app}\extension"; Flags: ignoreversion recursesubdirs createallsubdirs
Source: "..\player-hooks\*"; DestDir: "{app}\player-hooks"; Flags: ignoreversion recursesubdirs createallsubdirs

[Icons]
Name: "{group}\{#MyAppName}"; Filename: "{app}\{#MyAppExeName}"
Name: "{group}\Uninstall {#MyAppName}"; Filename: "{uninstallexe}"

[Run]
; 1. Register Chrome, Edge & Brave Native Messaging Host under the interactive user's HKCU
Filename: "{app}\{#MyAppExeName}"; Parameters: "--register-native-host"; Flags: runasoriginaluser runhidden waituntilterminated; StatusMsg: "Registering Chrome, Edge & Brave Native Messaging Host..."

; 2. Register Sparse MSIX identity strictly as the interactive user (NEVER elevated SYSTEM/Admin!)
Filename: "powershell.exe"; Parameters: "-NoProfile -ExecutionPolicy Bypass -Command ""Add-AppxPackage -Path '{app}\RadeonVSR_Sparse.msix' -ExternalLocation '{app}'"""; Flags: runasoriginaluser runhidden waituntilterminated; StatusMsg: "Registering Windows 11 Sparse MSIX identity (Borderless WGC & StartupTask)..."

; 3. Optional 1-click mpv hook
Filename: "powershell.exe"; Parameters: "-NoProfile -ExecutionPolicy Bypass -File ""{app}\player-hooks\mpv\install-mpv-hook.ps1"""; Tasks: mpvhook; Flags: runasoriginaluser runhidden waituntilterminated; StatusMsg: "Installing mpv native YUV ArtCNN + OLED HDR hook..."

; 4. Launch Radeon VSR after installation as standard Medium-IL user
Filename: "{app}\{#MyAppExeName}"; Description: "Launch {#MyAppName}"; Flags: nowait postinstall runasoriginaluser skipifsilent

[UninstallRun]
Filename: "powershell.exe"; Parameters: "-NoProfile -ExecutionPolicy Bypass -Command ""Get-AppxPackage -Name 'RadeonVSR' | Remove-AppxPackage -ErrorAction SilentlyContinue"""; Flags: runasoriginaluser runhidden waituntilterminated
