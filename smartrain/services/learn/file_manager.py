"""Open an already validated local folder, optionally selecting a file."""
from __future__ import annotations

import os
import subprocess
import sys
import time
from pathlib import Path


def show(folder: Path, selected: Path | None = None) -> dict:
    if not folder.is_dir() or (selected and (selected.parent != folder or not selected.is_file())):
        raise FileNotFoundError(selected or folder)
    if os.name == "nt":
        opened, foreground = _windows(folder, selected)
    else:
        if sys.platform == "darwin":
            argv = ["open", "-R", str(selected)] if selected else ["open", str(folder)]
        elif os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY"):
            argv = ["xdg-open", str(folder)]
        else:
            raise OSError("Нет графического сеанса для файлового менеджера.")
        subprocess.Popen(argv, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        opened, foreground = True, None
    return {"path": str(selected or folder), "folder": str(folder), "opened": opened, "foreground": foreground}


def _windows(folder: Path, selected: Path | None) -> tuple[bool, bool]:
    if sys.platform != "win32":
        raise OSError("Windows Explorer is not available on this platform")
    import ctypes as ct
    from ctypes import wintypes as wt

    shell = ct.WinDLL("shell32", use_last_error=True)
    user = ct.WinDLL("user32")
    ole = ct.OleDLL("ole32")
    ole.CoInitializeEx(None, 2)  # STA for the request thread
    try:
        # Windows x64, SHELLEXECUTEINFOW. Pass the folder as lpFile, never as command text.
        class ExecuteInfo(ct.Structure):
            _fields_ = [
                ("size", wt.DWORD), ("mask", wt.DWORD), ("hwnd", wt.HWND),
                ("verb", wt.LPCWSTR), ("file", wt.LPCWSTR), ("parameters", wt.LPCWSTR),
                ("directory", wt.LPCWSTR), ("show", ct.c_int), ("instance", wt.HINSTANCE),
                ("pidl", ct.c_void_p), ("class_name", wt.LPCWSTR), ("class_key", wt.HKEY),
                ("hotkey", wt.DWORD), ("icon", wt.HANDLE), ("process", wt.HANDLE),
            ]

        def find():
            try:
                return _find_window(folder)
            except OSError:
                return None  # The shell can be unavailable during Explorer restart.

        hwnd = find()
        if selected:
            pidl = ct.c_void_p()
            parse = ct.OleDLL("shell32").SHParseDisplayName
            parse(str(selected), None, ct.byref(pidl), 0, None)
            try:
                # A single absolute item PIDL and zero children selects the item in its parent.
                ct.OleDLL("shell32").SHOpenFolderAndSelectItems(pidl, 0, None, 0)
            finally:
                ct.windll.ole32.CoTaskMemFree(pidl)
        elif not hwnd:
            info = ExecuteInfo(size=ct.sizeof(ExecuteInfo), mask=0x440, verb="open", file=str(folder), show=1)
            if not shell.ShellExecuteExW(ct.byref(info)):
                raise ct.WinError(ct.get_last_error())
        deadline = time.monotonic() + 3
        while not hwnd and time.monotonic() < deadline:
            time.sleep(.08)
            hwnd = find()
        if not hwnd:
            return False, False
        handle = wt.HWND(hwnd)
        if user.IsIconic(handle):
            user.ShowWindow(handle, 9)
        user.SetForegroundWindow(handle)
        user.GetForegroundWindow.restype = wt.HWND
        return True, user.GetForegroundWindow() == hwnd
    finally:
        ct.windll.ole32.CoUninitialize()


def _find_window(folder: Path) -> int | None:
    """IShellWindows → IWebBrowser2, via the Windows SDK ExDisp.h ABI without a pywin32 dependency."""
    if sys.platform != "win32":
        return None
    import ctypes as ct
    import uuid
    from contextlib import contextmanager
    from urllib.parse import urlsplit
    from urllib.request import url2pathname

    ptr = ct.c_void_p

    class Index(ct.Structure):
        # VARIANT(VT_I4), including the BRECORD union's full width.
        _fields_ = [("vt", ct.c_ushort), ("reserved", ct.c_ushort * 3),
                    ("value", ct.c_long), ("padding", ct.c_byte * (2 * ct.sizeof(ptr) - 4))]

    def guid(value):
        return ct.create_string_buffer(uuid.UUID(value).bytes_le)

    def invoke(obj, slot, args, *values):
        vtable = ct.cast(obj, ct.POINTER(ct.POINTER(ptr)))[0]
        fn = ct.WINFUNCTYPE(ct.c_long, ptr, *args)(vtable[slot])
        return fn(obj, *values) >= 0

    @contextmanager
    def owned():
        obj = ptr()
        try:
            yield obj
        finally:
            if obj:
                invoke(obj, 2, ())  # IUnknown::Release

    with owned() as windows:
        ct.OleDLL("ole32").CoCreateInstance(
            guid("9BA05972-F6A8-11CF-A442-00A0C90A8F39"), None, 4,
            guid("85CB6900-4D95-11CF-960C-0080C7F4EE85"), ct.byref(windows))
        count = ct.c_long()
        invoke(windows, 7, (ptr,), ct.byref(count))
        for index in range(count.value):
            with owned() as item, owned() as browser:
                if not invoke(windows, 8, (Index, ptr), Index(vt=3, value=index), ct.byref(item)) or not item:
                    continue
                if not invoke(item, 0, (ptr, ptr), guid("D30C1661-CDAF-11D0-8A3E-00C04FC9E26E"), ct.byref(browser)):
                    continue
                url, handle = ptr(), ptr()
                if not invoke(browser, 30, (ptr,), ct.byref(url)) or not url:
                    continue
                try:
                    location = urlsplit(ct.wstring_at(url))
                finally:
                    ct.windll.oleaut32.SysFreeString(url)
                if location.scheme != "file":
                    continue
                prefix = "//" + location.netloc if location.netloc else ""
                if Path(url2pathname(prefix + location.path)) == folder:
                    if invoke(browser, 37, (ptr,), ct.byref(handle)):
                        return handle.value
    return None
