# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 jahames
"""The private connection for agents on Windows. Imported only there, by agent_bridge.py and agent_server.py.

Linux and macOS use a socket in a folder that only this user can open. Python has no such sockets on Windows, so
WeightPad uses what Windows has for this, a named pipe:

- The key of this run is in a file in a folder that Windows opens for this user alone. The window keeps that file open.
  So no second window can take it, and Windows deletes it when the window ends, even if it is killed.
- The pipe's name is made from the key, so nobody can know it beforehand and put a pipe of their own in its place.
- Qt opens the pipe for this user alone (QLocalServer.UserAccessOption). The bridge checks that before it says a word,
  and the window turns away programs on other computers.

Windows' administrators can get past this, just as root can on Linux.
"""
from __future__ import annotations

import asyncio
import ctypes
import hashlib
import msvcrt
import os
import time
from ctypes import byref, wintypes
from pathlib import Path

CONNECT_WAIT = 5.0

FILE_OBJECT, PIPE_OBJECT = 1, 6  # what GetSecurityInfo calls them
OWNER_AND_RIGHTS = 1 | 4
READ, WRITE, DELETE, READ_CONTROL, READ_ATTRIBUTES = 0x80000000, 0x40000000, 0x10000, 0x20000, 0x80
SHARE_READ, SHARE_ALL = 1, 7
CREATE_NEW, OPEN_EXISTING = 1, 3
DELETE_ON_CLOSE, FOLDERS_TOO, NOT_THROUGH_LINKS = 0x04000000, 0x02000000, 0x00200000
IS_FOLDER, IS_LINK = 0x10, 0x400
ACCESS_DENIED, SHARING_VIOLATION, FILE_EXISTS, ALREADY_EXISTS, DELETE_PENDING, PIPE_LOCAL = 5, 32, 80, 183, 303, 229
NO_HANDLE = wintypes.HANDLE(-1).value
# Windows itself, its administrators, and “whoever owns it”: check() looks at the owner too
TRUSTED = {"S-1-5-18", "S-1-5-32-544", "S-1-3-4"}
ALLOWS, DENIES = {0}, {1, 6, 10, 12}  # kinds of entries in a list of rights; any other kind counts as open to others


class SecurityAttributes(ctypes.Structure):
    _fields_ = [("size", wintypes.DWORD), ("descriptor", wintypes.LPVOID), ("inherit", wintypes.BOOL)]


class Rights(ctypes.Structure):
    """An ACL."""
    _fields_ = [("revision", wintypes.BYTE), ("_1", wintypes.BYTE), ("size", wintypes.WORD), ("count", wintypes.WORD),
                ("_2", wintypes.WORD)]


class Right(ctypes.Structure):
    """An ACE of the plain kind. `who` is where the SID starts."""
    _fields_ = [("kind", ctypes.c_ubyte), ("flags", ctypes.c_ubyte), ("size", wintypes.WORD), ("mask", wintypes.DWORD),
                ("who", wintypes.DWORD)]


class FileInformation(ctypes.Structure):
    _fields_ = [("attributes", wintypes.DWORD), ("times", wintypes.FILETIME * 3), ("rest", wintypes.DWORD * 6)]


kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
advapi32 = ctypes.WinDLL("advapi32", use_last_error=True)


def _declare(function, result, *arguments):
    function.restype, function.argtypes = result, arguments
    return function


P = ctypes.POINTER
_create_file = _declare(kernel32.CreateFileW, wintypes.HANDLE, wintypes.LPCWSTR, wintypes.DWORD, wintypes.DWORD,
                        P(SecurityAttributes), wintypes.DWORD, wintypes.DWORD, wintypes.HANDLE)
_create_folder = _declare(kernel32.CreateDirectoryW, wintypes.BOOL, wintypes.LPCWSTR, P(SecurityAttributes))
_delete_file = _declare(kernel32.DeleteFileW, wintypes.BOOL, wintypes.LPCWSTR)
_close = _declare(kernel32.CloseHandle, wintypes.BOOL, wintypes.HANDLE)
_free = _declare(kernel32.LocalFree, wintypes.LPVOID, wintypes.LPVOID)
_file_information = _declare(kernel32.GetFileInformationByHandle, wintypes.BOOL, wintypes.HANDLE, P(FileInformation))
_this_process = _declare(kernel32.GetCurrentProcess, wintypes.HANDLE)
_client_computer = _declare(kernel32.GetNamedPipeClientComputerNameW, wintypes.BOOL, wintypes.HANDLE, wintypes.LPWSTR,
                            wintypes.ULONG)
_open_token = _declare(advapi32.OpenProcessToken, wintypes.BOOL, wintypes.HANDLE, wintypes.DWORD, P(wintypes.HANDLE))
_token_information = _declare(advapi32.GetTokenInformation, wintypes.BOOL, wintypes.HANDLE, ctypes.c_int,
                              wintypes.LPVOID, wintypes.DWORD, P(wintypes.DWORD))
_sid_text = _declare(advapi32.ConvertSidToStringSidW, wintypes.BOOL, wintypes.LPVOID, P(wintypes.LPVOID))
_descriptor = _declare(advapi32.ConvertStringSecurityDescriptorToSecurityDescriptorW, wintypes.BOOL, wintypes.LPCWSTR,
                       wintypes.DWORD, P(wintypes.LPVOID), P(wintypes.ULONG))
_security = _declare(advapi32.GetSecurityInfo, wintypes.DWORD, wintypes.HANDLE, ctypes.c_int, wintypes.DWORD,
                     P(wintypes.LPVOID), P(wintypes.LPVOID), P(P(Rights)), P(wintypes.LPVOID), P(wintypes.LPVOID))
_entry = _declare(advapi32.GetAce, wintypes.BOOL, P(Rights), wintypes.DWORD, P(wintypes.LPVOID))


def _error(code: int | None = None) -> OSError:
    return ctypes.WinError(ctypes.get_last_error() if code is None else code)


# --------------------------------------------------------------------------- who may do what
def _name_of(sid) -> str:
    """S-1-5-21-…, Windows' own name for a user or a group."""
    text = wintypes.LPVOID()
    if not _sid_text(sid, byref(text)):
        raise _error()
    try:
        return ctypes.wstring_at(text.value)
    finally:
        _free(text)


def this_user() -> str:
    token = wintypes.HANDLE()
    if not _open_token(_this_process(), 8, byref(token)):  # TOKEN_QUERY
        raise _error()
    try:
        size = wintypes.DWORD()
        _token_information(token, 1, None, 0, byref(size))  # TokenUser
        buffer = ctypes.create_string_buffer(size.value)
        if not _token_information(token, 1, buffer, size, byref(size)):
            raise _error()
        return _name_of(ctypes.cast(buffer, P(wintypes.LPVOID))[0])  # it starts with a pointer to the SID
    finally:
        _close(token)


def is_private(handle: int, kind: int) -> bool:
    """Whether it belongs to this user and nobody else has any rights to it."""
    owner, rights, descriptor = wintypes.LPVOID(), P(Rights)(), wintypes.LPVOID()
    if code := _security(handle, kind, OWNER_AND_RIGHTS, byref(owner), None, byref(rights), None, byref(descriptor)):
        raise _error(code)
    try:
        trusted = TRUSTED | {this_user()}
        if not owner or _name_of(owner) not in trusted or not rights:  # no list at all means that everyone may
            return False
        for i in range(rights.contents.count):
            entry = wintypes.LPVOID()
            if not _entry(rights, i, byref(entry)):
                raise _error()
            right = Right.from_address(entry.value)
            if right.kind in DENIES:
                continue
            if right.kind not in ALLOWS or _name_of(entry.value + Right.who.offset) not in trusted:
                return False
        return True
    finally:
        _free(descriptor)


class _OnlyMe:
    """The security attributes for something new that only this user can open."""

    def __enter__(self):
        me, self._descriptor = this_user(), wintypes.LPVOID()
        # owner; then the rights: protected from what the folder above would add, everything for this user
        if not _descriptor(f"O:{me}D:P(A;OICI;FA;;;{me})", 1, byref(self._descriptor), None):
            raise _error()
        return byref(SecurityAttributes(ctypes.sizeof(SecurityAttributes), self._descriptor, False))

    def __exit__(self, *_exc):
        _free(self._descriptor)


# ------------------------------------------------------------------------ the folder and the key
def _open(path: Path, access: int, share: int = SHARE_ALL, security=None, how: int = OPEN_EXISTING,
          flags: int = NOT_THROUGH_LINKS) -> int:
    handle = _create_file(str(path), access, share, security, how, flags, None)
    if handle == NO_HANDLE:
        raise _error()
    return handle


def make_folder(path: Path) -> None:
    """Make the folder, for this user alone. One that is there already is left as it is: see is_private_folder()."""
    with _OnlyMe() as security:
        if not _create_folder(str(path), security) and ctypes.get_last_error() != ALREADY_EXISTS:
            raise _error()


def is_private_folder(path: Path) -> bool:
    """Whether it is a real folder and not a link, and only this user can get at it."""
    handle = _open(path, READ_CONTROL | READ_ATTRIBUTES, flags=FOLDERS_TOO | NOT_THROUGH_LINKS)
    try:
        about = FileInformation()
        if not _file_information(handle, byref(about)):
            raise _error()
        return about.attributes & (IS_FOLDER | IS_LINK) == IS_FOLDER and is_private(handle, FILE_OBJECT)
    finally:
        _close(handle)


def hold_key(path: Path, secret: str) -> int:
    """Write the key and keep its file: Windows deletes it when the returned descriptor is closed, or this program
    ends. BlockingIOError if another window has it."""
    for left in range(9, -1, -1):
        try:
            with _OnlyMe() as security:
                handle = _open(path, WRITE, SHARE_READ, security, CREATE_NEW,
                               DELETE_ON_CLOSE | NOT_THROUGH_LINKS)
            break
        except OSError as ex:
            if ex.winerror not in (FILE_EXISTS, ALREADY_EXISTS, ACCESS_DENIED, SHARING_VIOLATION, DELETE_PENDING):
                raise
            # Left there when the computer lost power, or a link: that can go. A window's own can't be deleted.
            if not _delete_file(str(path)) and not left:
                raise BlockingIOError if ctypes.get_last_error() == SHARING_VIOLATION else ex
            if not left:
                raise
            time.sleep(0.02)  # perhaps a virus scanner or an agent's program is just reading it
    fd = msvcrt.open_osfhandle(handle, os.O_NOINHERIT)
    try:
        os.write(fd, secret.encode("ascii"))
    except OSError:
        os.close(fd)
        raise
    return fd


def is_held(path: Path) -> bool:
    """Whether a window has the key now. It lets nobody open the file in a way that could delete it."""
    try:
        _close(_open(path, DELETE))
    except OSError as ex:
        return ex.winerror == SHARING_VIOLATION
    return False


def read_key(path: Path) -> str | None:
    """The key of the open window, or None if others could have read or written it. OSError if there is no window."""
    if not is_held(path):
        raise FileNotFoundError(path)
    handle = _open(path, READ)
    fd = msvcrt.open_osfhandle(handle, os.O_RDONLY | os.O_NOINHERIT)
    try:
        return os.read(fd, 200).decode("ascii") if is_private(handle, FILE_OBJECT) else None
    finally:
        os.close(fd)


# ------------------------------------------------------------------------------------ the pipe
def pipe_name(secret: str) -> str:
    """Everyone can see the names of open pipes, so this one doesn't tell the key."""
    return "weightpad-" + hashlib.sha256(b"pipe " + secret.encode()).hexdigest()[:32]


def is_on_this_computer(handle: int) -> bool:
    """Whether the program that opened the pipe runs here. Windows also lets this user's programs elsewhere try."""
    name = ctypes.create_unicode_buffer(256)
    return not _client_computer(handle, name, ctypes.sizeof(name)) and ctypes.get_last_error() == PIPE_LOCAL


class _Protocol(asyncio.StreamReaderProtocol):
    """However the window hangs up, what it said before can still be read."""

    def connection_lost(self, exc):
        super().connection_lost(None)


async def connect(secret: str, limit: int):
    """The pipe's reader and writer, or None if it isn't this user's own. Nothing has been sent yet."""
    loop = asyncio.get_running_loop()
    reader = asyncio.StreamReader(limit, loop)
    protocol = _Protocol(reader, loop=loop)
    transport, _ = await asyncio.wait_for(
        loop.create_pipe_connection(lambda: protocol, rf"\\.\pipe\{pipe_name(secret)}"), CONNECT_WAIT)
    try:
        if is_private(transport.get_extra_info("pipe").handle, PIPE_OBJECT):
            return reader, asyncio.StreamWriter(transport, protocol, reader, loop)
    except OSError:
        transport.close()
        raise
    transport.close()
    return None
