; Phollama Windows Installer (NSIS)
; Build with: makensis /DVERSION=<ver> /DSRC_DIR=<dir> /DOUT_FILE=<exe> phollama-setup.nsi
!include "MUI2.nsh"

!ifndef VERSION
  !define VERSION "0.16.0"
!endif
!ifndef SRC_DIR
  !define SRC_DIR "dist\desktop-win-stage"
!endif
!ifndef OUT_FILE
  !define OUT_FILE "dist\Phollama-v${VERSION}-windows-x64-setup.exe"
!endif
!ifndef ICON_FILE
  !define ICON_FILE "..\..\assets\phollama.ico"
!endif

Name "Phollama ${VERSION}"
OutFile "${OUT_FILE}"
InstallDir "$LOCALAPPDATA\Programs\Phollama"
InstallDirRegKey HKCU "Software\Phollama" "InstallDir"
RequestExecutionLevel user
SetCompressor /SOLID lzma

!define MUI_ABORTWARNING
!define MUI_ICON "${ICON_FILE}"
!define MUI_UNICON "${ICON_FILE}"

!insertmacro MUI_PAGE_WELCOME
!insertmacro MUI_PAGE_DIRECTORY
!insertmacro MUI_PAGE_INSTFILES
!define MUI_FINISHPAGE_RUN "$INSTDIR\PhollamaDesktop.exe"
!define MUI_FINISHPAGE_RUN_TEXT "Launch Phollama now"
!insertmacro MUI_PAGE_FINISH

!insertmacro MUI_UNPAGE_CONFIRM
!insertmacro MUI_UNPAGE_INSTFILES

!insertmacro MUI_LANGUAGE "English"

Section "Phollama Desktop" SecMain
  SetOutPath "$INSTDIR"
  File /r "${SRC_DIR}\*.*"

  CreateDirectory "$SMPROGRAMS\Phollama"
  CreateShortCut "$SMPROGRAMS\Phollama\Phollama.lnk" "$INSTDIR\PhollamaDesktop.exe" "" "$INSTDIR\PhollamaDesktop.exe" 0
  CreateShortCut "$DESKTOP\Phollama.lnk" "$INSTDIR\PhollamaDesktop.exe" "" "$INSTDIR\PhollamaDesktop.exe" 0

  WriteRegStr HKCU "Software\Phollama" "InstallDir" "$INSTDIR"
  WriteRegStr HKCU "Software\Microsoft\Windows\CurrentVersion\Uninstall\Phollama" "DisplayName" "Phollama ${VERSION}"
  WriteRegStr HKCU "Software\Microsoft\Windows\CurrentVersion\Uninstall\Phollama" "DisplayVersion" "${VERSION}"
  WriteRegStr HKCU "Software\Microsoft\Windows\CurrentVersion\Uninstall\Phollama" "UninstallString" "$INSTDIR\uninstall.exe"
  WriteRegStr HKCU "Software\Microsoft\Windows\CurrentVersion\Uninstall\Phollama" "InstallLocation" "$INSTDIR"
  WriteUninstaller "$INSTDIR\uninstall.exe"
SectionEnd

Section "Uninstall"
  Delete "$SMPROGRAMS\Phollama\Phollama.lnk"
  RMDir "$SMPROGRAMS\Phollama"
  Delete "$DESKTOP\Phollama.lnk"
  RMDir /r "$INSTDIR"
  DeleteRegKey HKCU "Software\Microsoft\Windows\CurrentVersion\Uninstall\Phollama"
  DeleteRegKey HKCU "Software\Phollama"
SectionEnd
