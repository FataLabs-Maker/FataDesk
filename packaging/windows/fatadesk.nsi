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
  WriteUninstaller "$INSTDIR\Uninstall.exe"
  CreateShortcut "$DESKTOP\FataDesk.lnk" "$INSTDIR\fatadesk-cli.exe"
SectionEnd

Section "Uninstall"
  Delete "$DESKTOP\FataDesk.lnk"
  Delete "$INSTDIR\fatadesk-cli.exe"
  Delete "$INSTDIR\fatadesk-mcp.exe"
  Delete "$INSTDIR\fatadesk-windows-demo.exe"
  Delete "$INSTDIR\README.md"
  Delete "$INSTDIR\Uninstall.exe"
  RMDir "$INSTDIR"
SectionEnd
