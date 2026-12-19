#define WIN32_LEAN_AND_MEAN
#include <windows.h>
static WCHAR exe[32768], cwd[32768];
static WCHAR args[]=L"pythonw.exe run.py";
static STARTUPINFOW si;
static PROCESS_INFORMATION pi;
DWORD _tls_index;
void wWinMainCRTStartup(void){
 DWORD n=GetModuleFileNameW(NULL,cwd,32768);
 if(n && n<32700){
  while(n && cwd[n-1]!=L'\\')n--;
  cwd[n]=0;
  lstrcatW(cwd,L"runtime");
  lstrcpyW(exe,cwd);
  lstrcatW(exe,L"\\pythonw.exe");
  si.cb=sizeof(si);
  if(CreateProcessW(exe,args,NULL,NULL,FALSE,0,NULL,cwd,&si,&pi)){
   CloseHandle(pi.hThread);
   CloseHandle(pi.hProcess);
   ExitProcess(0);
  }
 }
 MessageBoxW(NULL,L"Extract the complete ZIP first. Keep TARPS_Merger.exe next to its runtime folder.",L"TARPS Merger",MB_ICONERROR);
 ExitProcess(1);
}
