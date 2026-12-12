; Hipparchia Editor per-user Windows installer (Inno Setup 6).
;
; Installs without administrator privileges (no UAC prompt) into:
;   %LOCALAPPDATA%\Programs\Hipparchia Editor
; Registers the uninstaller in HKCU (Apps & Features), adds a Start Menu
; shortcut and an optional Desktop shortcut, and keeps user data
; (%APPDATA%\hipparchia-editor and %LOCALAPPDATA%\hipparchia-editor) on
; uninstall unless the user explicitly checks the removal box.
;
; Authenticode code signing hook:
;   Pass `/Ssigntool="signtool.exe sign /fd SHA256 /tr http://timestamp.digicert.com /td SHA256 /f cert.pfx /p $PASSWORD $f"`
;   and `/DEnableSignTool=1` to ISCC.exe once a Windows code-signing certificate
;   is configured in CI. Without it, the installer builds cleanly unsigned.

#ifndef AppVersion
  #define AppVersion "0.1.4"
#endif
#ifndef StageDir
  #error "StageDir must be passed via /DStageDir=..."
#endif
#ifndef OutDir
  #error "OutDir must be passed via /DOutDir=..."
#endif
#ifndef IconFile
  #error "IconFile must be passed via /DIconFile=..."
#endif

[Setup]
; Double opening brace escapes the literal GUID in Inno Setup.
AppId={{8F5C3D2A-7B41-4E9C-A21D-6C9F1E4B3A70}
AppName=Hipparchia Editor
AppVersion={#AppVersion}
AppVerName=Hipparchia Editor {#AppVersion}
AppPublisher=Hipparchia
AppPublisherURL=https://timrodenbroeker.github.io/hipparchia/
AppSupportURL=https://github.com/timrodenbroeker/hipparchia/issues
AppUpdatesURL=https://github.com/timrodenbroeker/hipparchia/releases
DefaultDirName={localappdata}\Programs\Hipparchia Editor
DefaultGroupName=Hipparchia Editor
DisableProgramGroupPage=yes
PrivilegesRequired=lowest
ArchitecturesAllowed=x64compatible
ArchitecturesInstallIn64BitMode=x64compatible
OutputDir={#OutDir}
OutputBaseFilename=Hipparchia-Editor-{#AppVersion}-windows-x86_64-setup
SetupIconFile={#IconFile}
UninstallDisplayName=Hipparchia Editor
UninstallDisplayIcon={app}\hipparchia-editor.ico
Compression=lzma2/max
SolidCompression=yes
WizardStyle=modern
CloseApplications=yes
RestartApplications=no
#ifdef EnableSignTool
SignTool=signtool
SignedUninstaller=yes
#endif

[Languages]
Name: "english"; MessagesFile: "compiler:Default.isl"

[Tasks]
Name: "desktopicon"; Description: "{cm:CreateDesktopIcon}"; GroupDescription: "{cm:AdditionalIcons}"; Flags: unchecked

[Files]
Source: "{#StageDir}\*"; DestDir: "{app}"; Flags: ignoreversion recursesubdirs createallsubdirs
Source: "{#IconFile}"; DestDir: "{app}"; DestName: "hipparchia-editor.ico"; Flags: ignoreversion

[Icons]
Name: "{autoprograms}\Hipparchia Editor"; Filename: "{app}\hipparchia-editor.exe"; IconFilename: "{app}\hipparchia-editor.ico"
Name: "{autodesktop}\Hipparchia Editor"; Filename: "{app}\hipparchia-editor.exe"; IconFilename: "{app}\hipparchia-editor.ico"; Tasks: desktopicon

[Run]
Filename: "{app}\hipparchia-editor.exe"; Description: "{cm:LaunchProgram,Hipparchia Editor}"; Flags: nowait postinstall skipifsilent
Filename: "{app}\hipparchia-editor.exe"; Flags: nowait skipifnotsilent; Check: ShouldRelaunchAfterUpdate

[Code]
var
  RemoveUserData: Boolean;

function ShouldRelaunchAfterUpdate(): Boolean;
begin
  Result := ExpandConstant('{param:RELAUNCH|0}') = '1';
end;

function InitializeUninstall(): Boolean;
var
  Form: TSetupForm;
  InfoLabel: TNewStaticText;
  NoteLabel: TNewStaticText;
  DataCheck: TNewCheckBox;
  OkButton: TNewButton;
  CancelButton: TNewButton;
begin
  RemoveUserData := False;
  Result := True;

  if UninstallSilent then
    Exit;

  Form := CreateCustomForm(420, 170, False, True);
  try
    Form.Caption := 'Uninstall Hipparchia Editor';

    InfoLabel := TNewStaticText.Create(Form);
    InfoLabel.Parent := Form;
    InfoLabel.Left := ScaleX(16);
    InfoLabel.Top := ScaleY(16);
    InfoLabel.Width := Form.ClientWidth - ScaleX(32);
    InfoLabel.WordWrap := True;
    InfoLabel.Caption := 'Hipparchia Editor and its bundled Rust toolchain will be removed.';

    DataCheck := TNewCheckBox.Create(Form);
    DataCheck.Parent := Form;
    DataCheck.Left := ScaleX(16);
    DataCheck.Top := ScaleY(52);
    DataCheck.Width := Form.ClientWidth - ScaleX(32);
    DataCheck.Height := ScaleY(24);
    DataCheck.Checked := False;
    DataCheck.Caption := 'Also remove user data (settings, default sketch, downloaded AI models)';

    NoteLabel := TNewStaticText.Create(Form);
    NoteLabel.Parent := Form;
    NoteLabel.Left := ScaleX(34);
    NoteLabel.Top := ScaleY(78);
    NoteLabel.Width := Form.ClientWidth - ScaleX(50);
    NoteLabel.WordWrap := True;
    NoteLabel.Caption := 'Leave unchecked to keep your settings and models. Your own sketch folders elsewhere on disk are never touched.';

    OkButton := TNewButton.Create(Form);
    OkButton.Parent := Form;
    OkButton.Width := ScaleX(84);
    OkButton.Height := ScaleY(26);
    OkButton.Left := Form.ClientWidth - ScaleX(190);
    OkButton.Top := Form.ClientHeight - ScaleY(40);
    OkButton.Caption := 'Uninstall';
    OkButton.ModalResult := mrOk;
    OkButton.Default := True;

    CancelButton := TNewButton.Create(Form);
    CancelButton.Parent := Form;
    CancelButton.Width := ScaleX(84);
    CancelButton.Height := ScaleY(26);
    CancelButton.Left := Form.ClientWidth - ScaleX(98);
    CancelButton.Top := Form.ClientHeight - ScaleY(40);
    CancelButton.Caption := 'Cancel';
    CancelButton.ModalResult := mrCancel;
    CancelButton.Cancel := True;

    if Form.ShowModal = mrOk then
    begin
      RemoveUserData := DataCheck.Checked;
      Result := True;
    end
    else
    begin
      Result := False;
    end;
  finally
    Form.Free;
  end;
end;

procedure CurUninstallStepChanged(CurUninstallStep: TUninstallStep);
begin
  if (CurUninstallStep = usPostUninstall) and RemoveUserData then
  begin
    DelTree(ExpandConstant('{userappdata}\hipparchia-editor'), True, True, True);
    DelTree(ExpandConstant('{localappdata}\hipparchia-editor'), True, True, True);
  end;
end;
