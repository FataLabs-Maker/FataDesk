//! Test harness for the native Windows overlay (CI only, not shipped in
//! the installer or release bundles).
//!
//! Opens the real overlay window on a thread, then clicks one of its
//! buttons programmatically (BM_CLICK, the same message a user click
//! produces) or closes the window, and verifies the outcome:
//!
//!   fatadesk-overlay-test approve   -> Approved, not stopped
//!   fatadesk-overlay-test reject    -> Rejected, not stopped
//!   fatadesk-overlay-test stop      -> Rejected, emergency stop tripped
//!   fatadesk-overlay-test close     -> Rejected, not stopped
//!
//! This adds no approval path to the product: it only presses the
//! overlay's own buttons from a separate test process, exactly like a
//! user (or any UI automation) could. The overlay itself is unchanged.

#[cfg(not(windows))]
fn main() {
    eprintln!("fatadesk-overlay-test only runs on Windows");
    std::process::exit(2);
}

#[cfg(windows)]
fn main() {
    use fatadesk_ui::{overlay_confirm_outcome, EmergencyStop, OverlayOutcome};
    use std::time::{Duration, Instant};
    use windows::core::PCWSTR;
    use windows::Win32::Foundation::{HWND, LPARAM, WPARAM};
    use windows::Win32::UI::WindowsAndMessaging::{
        FindWindowExW, FindWindowW, PostMessageW, SendMessageW, WM_CLOSE,
    };

    const BM_CLICK: u32 = 0x00F5;

    fn wide(text: &str) -> Vec<u16> {
        text.encode_utf16().chain(std::iter::once(0)).collect()
    }

    let case = std::env::args().nth(1).unwrap_or_default();
    let (button, expected, expect_stopped) = match case.as_str() {
        "approve" => (Some("Approve"), OverlayOutcome::Approved, false),
        "reject" => (Some("Reject"), OverlayOutcome::Rejected, false),
        "stop" => (Some("Emergency stop"), OverlayOutcome::Rejected, true),
        "close" => (None, OverlayOutcome::Rejected, false),
        _ => {
            eprintln!("usage: fatadesk-overlay-test approve|reject|stop|close");
            std::process::exit(2);
        }
    };

    let emergency = EmergencyStop::default();
    let thread_emergency = emergency.clone();
    let handle = std::thread::spawn(move || {
        overlay_confirm_outcome(
            "FataDesk overlay CI test: this confirmation is not real.",
            None,
            &thread_emergency,
        )
    });

    // Wait for the overlay window to appear.
    let title = wide("FataDesk confirmation");
    let deadline = Instant::now() + Duration::from_secs(15);
    let window = loop {
        let found = unsafe { FindWindowW(PCWSTR::null(), PCWSTR(title.as_ptr())) };
        if let Ok(hwnd) = found {
            if !hwnd.is_invalid() {
                break hwnd;
            }
        }
        if Instant::now() >= deadline {
            eprintln!("FAIL {case}: overlay window did not appear within 15s");
            std::process::exit(1);
        }
        std::thread::sleep(Duration::from_millis(100));
    };
    // Let the child controls finish being created.
    std::thread::sleep(Duration::from_millis(500));

    unsafe {
        match button {
            Some(label) => {
                let class = wide("BUTTON");
                let text = wide(label);
                let deadline = Instant::now() + Duration::from_secs(10);
                let button_hwnd: HWND = loop {
                    let found = FindWindowExW(
                        window,
                        HWND::default(),
                        PCWSTR(class.as_ptr()),
                        PCWSTR(text.as_ptr()),
                    );
                    if let Ok(hwnd) = found {
                        if !hwnd.is_invalid() {
                            break hwnd;
                        }
                    }
                    if Instant::now() >= deadline {
                        eprintln!("FAIL {case}: button '{label}' not found");
                        std::process::exit(1);
                    }
                    std::thread::sleep(Duration::from_millis(100));
                };
                SendMessageW(button_hwnd, BM_CLICK, WPARAM(0), LPARAM(0));
            }
            None => {
                let _ = PostMessageW(window, WM_CLOSE, WPARAM(0), LPARAM(0));
            }
        }
    }

    let outcome = handle.join().expect("overlay thread panicked");
    let stopped = emergency.is_stopped();
    println!("RESULT={outcome:?} STOPPED={stopped}");
    if outcome == expected && stopped == expect_stopped {
        println!("PASS {case}");
    } else {
        eprintln!(
            "FAIL {case}: expected {expected:?} stopped={expect_stopped}, got {outcome:?} stopped={stopped}"
        );
        std::process::exit(1);
    }
}
