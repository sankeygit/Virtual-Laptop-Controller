' Launch the agent with no console window.
' Uses the project virtualenv when present, otherwise pythonw from PATH.
Option Explicit

Dim shell, fso, base, pythonw, command
Set shell = CreateObject("WScript.Shell")
Set fso = CreateObject("Scripting.FileSystemObject")

base = fso.GetParentFolderName(WScript.ScriptFullName)
pythonw = base & "\.venv\Scripts\pythonw.exe"
If Not fso.FileExists(pythonw) Then
    pythonw = "pythonw.exe"
End If

shell.CurrentDirectory = base
command = """" & pythonw & """ """ & base & "\agent_step28.py"""
shell.Run command, 0, False
