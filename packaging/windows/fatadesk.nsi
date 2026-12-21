; FataDesk Windows installer (NSIS).
; Build from a staging folder containing fatadesk-cli.exe, fatadesk-mcp.exe,
; fatadesk-windows-demo.exe, README.md and, when available, the same
; components as the Linux bundle: fata-action.onnx,
; fata-action-tokenizer.model, onnxruntime.dll, LICENSE,
; THIRD-PARTY-LICENSES.txt. Optional files use /nonfatal so the installer
; still builds when the Windows model/runtime are not staged yet; the
; README must then state that the local model is not included.
; This installer has not been run on a user's real Windows PC yet.
Unicode True
Name "FataDesk"
OutFile "FataDesk-Setup.exe"
InstallDir "$PROGRAMFILES64\FataDesk"
RequestExecutionLevel admin

Section "Install"
  SetOutPath "$INSTDIR"
  File "fatadesk-cli.exe"
  File "fatadesk-mcp.exe"
  File "fatadesk-windows-demo.exe"
  File "README.md"
  File /nonfatal "fata-action.onnx"
  File /nonfatal "fata-action-tokenizer.model"
  File /nonfatal "onnxruntime.dll"
  File /nonfatal "onnxruntime_providers_shared.dll"
  File /nonfatal "libstdc++-6.dll"
  File /nonfatal "libgcc_s_seh-1.dll"
  File /nonfatal "LICENSE"
  File /nonfatal "THIRD-PARTY-LICENSES.txt"
  WriteUninstaller "$INSTDIR\Uninstall.exe"
  CreateShortcut "$DESKTOP\FataDesk.lnk" "$INSTDIR\fatadesk-cli.exe"
SectionEnd

Section "Uninstall"
  Delete "$DESKTOP\FataDesk.lnk"
  Delete "$INSTDIR\fatadesk-cli.exe"
  Delete "$INSTDIR\fatadesk-mcp.exe"
  Delete "$INSTDIR\fatadesk-windows-demo.exe"
  Delete "$INSTDIR\README.md"
  Delete "$INSTDIR\fata-action.onnx"
  Delete "$INSTDIR\fata-action-tokenizer.model"
  Delete "$INSTDIR\onnxruntime.dll"
  Delete "$INSTDIR\onnxruntime_providers_shared.dll"
  Delete "$INSTDIR\libstdc++-6.dll"
  Delete "$INSTDIR\libgcc_s_seh-1.dll"
  Delete "$INSTDIR\LICENSE"
  Delete "$INSTDIR\THIRD-PARTY-LICENSES.txt"
  Delete "$INSTDIR\Uninstall.exe"
  RMDir "$INSTDIR"
SectionEnd
