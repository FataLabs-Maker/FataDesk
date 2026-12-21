//! Native Win32 graphical overlay confirmation (Windows only).
//!
//! Same contract as the Linux GTK overlay: Approve = true; Reject,
//! Emergency stop, timeout (60 s), or closing the window = false, and
//! Emergency stop also trips the shared stop flag. If the window cannot
//! be created the caller falls back to terminal confirmation. This code
//! is cross-compile checked from Linux; it has not been run on a real
//! Windows PC yet.

use crate::{EmergencyStop, OverlayOutcome};
use std::path::Path;
use std::sync::atomic::{AtomicI32, Ordering};
use windows::core::{w, PCWSTR};
use windows::Win32::Foundation::{HINSTANCE, HWND, LPARAM, LRESULT, WPARAM};
use windows::Win32::System::LibraryLoader::GetModuleHandleW;
use windows::Win32::UI::WindowsAndMessaging::{
    CreateWindowExW, DefWindowProcW, DestroyWindow, DispatchMessageW, GetMessageW, PostQuitMessage,
    RegisterClassW, SetForegroundWindow, SetTimer, ShowWindow, TranslateMessage, BS_PUSHBUTTON,
    CW_USEDEFAULT, HMENU, MSG, SW_SHOW, WINDOW_EX_STYLE, WINDOW_STYLE, WM_CLOSE,
    WM_COMMAND, WM_DESTROY, WM_TIMER, WNDCLASSW, WS_CAPTION, WS_CHILD, WS_EX_TOPMOST, WS_OVERLAPPED,
    WS_SYSMENU, WS_VISIBLE,
};

// 0 = pending, 1 = approve, 2 = reject, 3 = emergency stop.
static RESULT: AtomicI32 = AtomicI32::new(0);

const ID_APPROVE: usize = 1;
const ID_REJECT: usize = 2;
const ID_STOP: usize = 3;
const TIMER_ID: usize = 1;

unsafe extern "system" fn wnd_proc(
    hwnd: HWND,
    msg: u32,
    wparam: WPARAM,
    lparam: LPARAM,
) -> LRESULT {
    match msg {
        WM_COMMAND => {
            let id = wparam.0 & 0xffff;
            let result = match id {
                ID_APPROVE => 1,
                ID_STOP => 3,
                _ => 2,
            };
            RESULT.store(result, Ordering::SeqCst);
            let _ = DestroyWindow(hwnd);
            LRESULT(0)
        }
        WM_TIMER => {
            // 60 second timeout: no answer means no execution.
            RESULT.store(2, Ordering::SeqCst);
            let _ = DestroyWindow(hwnd);
            LRESULT(0)
        }
        WM_CLOSE => {
            RESULT.store(2, Ordering::SeqCst);
            let _ = DestroyWindow(hwnd);
            LRESULT(0)
        }
        WM_DESTROY => {
            PostQuitMessage(0);
            LRESULT(0)
        }
        _ => DefWindowProcW(hwnd, msg, wparam, lparam),
    }
}

fn wide(text: &str) -> Vec<u16> {
    text.encode_utf16().chain(std::iter::once(0)).collect()
}

pub fn windows_overlay_confirm(
    text: &str,
    history_path: Option<&Path>,
    emergency: &EmergencyStop,
) -> OverlayOutcome {
    RESULT.store(0, Ordering::SeqCst);
    let mut body = text.replace('\n', "\r\n");
    if let Some(path) = history_path {
        if let Ok(history) = std::fs::read_to_string(path) {
            let tail: Vec<&str> = history.lines().rev().take(3).collect();
            if !tail.is_empty() {
                body.push_str("\r\n\r\nRecent history:\r\n");
                for line in tail.iter().rev() {
                    body.push_str(line);
                    body.push_str("\r\n");
                }
            }
        }
    }
    unsafe {
        let Ok(module) = GetModuleHandleW(None) else {
            return OverlayOutcome::Unavailable;
        };
        let instance = HINSTANCE(module.0);
        let class_name = w!("FataDeskOverlay");
        let class = WNDCLASSW {
            lpfnWndProc: Some(wnd_proc),
            hInstance: instance,
            lpszClassName: class_name,
            ..Default::default()
        };
        // Re-registering the same class in one process returns 0; that is
        // fine because the class already exists.
        let _ = RegisterClassW(&class);
        let title = wide("FataDesk confirmation");
        let Ok(window) = CreateWindowExW(
            WS_EX_TOPMOST,
            class_name,
            PCWSTR(title.as_ptr()),
            WS_OVERLAPPED | WS_CAPTION | WS_SYSMENU,
            CW_USEDEFAULT,
            CW_USEDEFAULT,
            560,
            420,
            HWND::default(),
            HMENU::default(),
            instance,
            None,
        ) else {
            return OverlayOutcome::Unavailable;
        };
        let body_wide = wide(&body);
        let _ = CreateWindowExW(
            WINDOW_EX_STYLE(0),
            w!("STATIC"),
            PCWSTR(body_wide.as_ptr()),
            WS_CHILD | WS_VISIBLE | WINDOW_STYLE(0), // SS_LEFT
            16,
            16,
            528,
            300,
            window,
            HMENU::default(),
            instance,
            None,
        );
        for (id, label, x) in [
            (ID_APPROVE, "Approve", 16),
            (ID_REJECT, "Reject", 176),
            (ID_STOP, "Emergency stop", 336),
        ] {
            let label_wide = wide(label);
            let _ = CreateWindowExW(
                WINDOW_EX_STYLE(0),
                w!("BUTTON"),
                PCWSTR(label_wide.as_ptr()),
                WS_CHILD | WS_VISIBLE | WINDOW_STYLE(BS_PUSHBUTTON as u32),
                x,
                330,
                150,
                36,
                window,
                HMENU(id as *mut core::ffi::c_void),
                instance,
                None,
            );
        }
        let _ = SetTimer(window, TIMER_ID, 60_000, None);
        let _ = ShowWindow(window, SW_SHOW);
        let _ = SetForegroundWindow(window);
        let mut msg = MSG::default();
        loop {
            let got = GetMessageW(&mut msg, HWND::default(), 0, 0);
            if got.0 <= 0 {
                break;
            }
            let _ = TranslateMessage(&msg);
            DispatchMessageW(&msg);
        }
    }
    match RESULT.load(Ordering::SeqCst) {
        1 => OverlayOutcome::Approved,
        3 => {
            emergency.stop();
            OverlayOutcome::Rejected
        }
        _ => OverlayOutcome::Rejected,
    }
}
