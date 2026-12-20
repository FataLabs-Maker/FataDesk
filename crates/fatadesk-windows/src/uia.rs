//! Real Windows click/type adapter via UI Automation (COM).
//!
//! Compiled only for the Windows target. On the Linux VM this code is
//! cross-compiled for verification, but real clicks must be tested on a
//! real Windows PC before being claimed to work.

use crate::{AdapterError, WindowsAdapter};

use fatadesk_core::{Element, Observation, Role};
use windows::core::{BSTR, Interface};
use windows::Win32::Foundation::{BOOL, HWND, LPARAM};
use windows::Win32::System::Com::{
    CoCreateInstance, CoInitializeEx, CLSCTX_INPROC_SERVER, COINIT_APARTMENTTHREADED,
};
use windows::Win32::UI::Accessibility::*;
use windows::Win32::UI::WindowsAndMessaging::{
    EnumChildWindows, GetForegroundWindow, GetWindowTextW,
};

pub struct UiaWindowsAdapter;

fn err(e: windows::core::Error) -> AdapterError {
    AdapterError::HelperFailed(e.message().to_string())
}

fn automation() -> Result<IUIAutomation, AdapterError> {
    unsafe {
        let _ = CoInitializeEx(None, COINIT_APARTMENTTHREADED);
        CoCreateInstance(&CUIAutomation, None, CLSCTX_INPROC_SERVER).map_err(err)
    }
}

#[allow(non_upper_case_globals)]
fn role_of(control_type: UIA_CONTROLTYPE_ID, is_password: bool) -> Option<Role> {
    if is_password {
        return Some(Role::PasswordField);
    }
    match control_type {
        UIA_ButtonControlTypeId => Some(Role::Button),
        UIA_HyperlinkControlTypeId => Some(Role::Link),
        UIA_EditControlTypeId => Some(Role::TextField),
        UIA_CheckBoxControlTypeId => Some(Role::Checkbox),
        UIA_RadioButtonControlTypeId => Some(Role::Radio),
        UIA_MenuItemControlTypeId => Some(Role::MenuItem),
        UIA_TabItemControlTypeId => Some(Role::Tab),
        UIA_ListItemControlTypeId => Some(Role::ListItem),
        _ => None,
    }
}

struct Collected {
    title: String,
    nodes: Vec<IUIAutomationElement>,
    elements: Vec<Element>,
}

fn collect() -> Result<Collected, AdapterError> {
    unsafe {
        let automation = automation()?;
        let hwnd: HWND = GetForegroundWindow();
        if hwnd.0.is_null() {
            return Err(AdapterError::WindowNotFound);
        }
        let mut title_buf = [0u16; 512];
        let title_len = GetWindowTextW(hwnd, &mut title_buf);
        let title = String::from_utf16_lossy(&title_buf[..title_len.max(0) as usize]);
        let root = automation.ElementFromHandle(hwnd).map_err(err)?;
        let root_rect = root.CurrentBoundingRectangle().unwrap_or_default();
        // WinForms controls are separate child HWNDs and do not appear as
        // UIA descendants of the main window (proven in CI 2026-12-19: only
        // the titlebar chrome was read). Read the main window plus all of
        // its child HWNDs.
        unsafe extern "system" fn enum_child(child: HWND, lparam: LPARAM) -> BOOL {
            let list = &mut *(lparam.0 as *mut Vec<HWND>);
            list.push(child);
            BOOL(1)
        }
        let mut child_hwnds: Vec<HWND> = Vec::new();
        let _ = EnumChildWindows(
            hwnd,
            Some(enum_child),
            LPARAM(&mut child_hwnds as *mut Vec<HWND> as isize),
        );
        let condition = automation.CreateTrueCondition().map_err(err)?;
        let mut all_nodes: Vec<IUIAutomationElement> = Vec::new();
        if let Ok(found) = root.FindAll(TreeScope_Descendants, &condition) {
            for index in 0..found.Length().unwrap_or(0).min(2000) {
                if let Ok(node) = found.GetElement(index) {
                    all_nodes.push(node);
                }
            }
        }
        for child in child_hwnds.iter().take(500) {
            if let Ok(element) = automation.ElementFromHandle(*child) {
                all_nodes.push(element.clone());
                if let Ok(found) = element.FindAll(TreeScope_Descendants, &condition) {
                    for index in 0..found.Length().unwrap_or(0).min(200) {
                        if let Ok(node) = found.GetElement(index) {
                            all_nodes.push(node);
                        }
                    }
                }
            }
        }

        let mut nodes = Vec::new();
        let mut elements = Vec::new();
        let mut seen: Vec<(String, i32, i32, i32, i32)> = Vec::new();
        for node in all_nodes {
            // Dedupe elements read from two roots.
            let rect = node.CurrentBoundingRectangle().unwrap_or_default();
            let name = node.CurrentName().map(|b| b.to_string()).unwrap_or_default();
            let key = (name, rect.left, rect.top, rect.right, rect.bottom);
            if seen.contains(&key) {
                continue;
            }
            seen.push(key);

            let Ok(control_type) = node.CurrentControlType() else { continue };
            let is_password = node.CurrentIsPassword().map(|b| b.as_bool()).unwrap_or(false);
            let Some(role) = role_of(control_type, is_password) else { continue };
            let label = node.CurrentName().map(|b| b.to_string()).unwrap_or_default();
            let enabled = node.CurrentIsEnabled().map(|b| b.as_bool()).unwrap_or(false);
            let selected = node
                .GetCurrentPattern(UIA_SelectionItemPatternId)
                .ok()
                .and_then(|p| p.cast::<IUIAutomationSelectionItemPattern>().ok())
                .and_then(|p| p.CurrentIsSelected().ok())
                .map(|b| b.as_bool())
                .unwrap_or(false);
            let value = if role == Role::TextField {
                node.GetCurrentPattern(UIA_ValuePatternId)
                    .ok()
                    .and_then(|p| p.cast::<IUIAutomationValuePattern>().ok())
                    .and_then(|p| p.CurrentValue().ok())
                    .map(|b| b.to_string())
                    .filter(|v| !v.is_empty())
            } else {
                None // password values are never read
            };
            let (x, y) = match node.CurrentBoundingRectangle() {
                Ok(rect) if root_rect.right > root_rect.left && root_rect.bottom > root_rect.top => {
                    let cx = (rect.left + rect.right) as f32 / 2.0;
                    let cy = (rect.top + rect.bottom) as f32 / 2.0;
                    (
                        ((cx - root_rect.left as f32)
                            / (root_rect.right - root_rect.left) as f32)
                            .clamp(0.0, 1.0),
                        ((cy - root_rect.top as f32)
                            / (root_rect.bottom - root_rect.top) as f32)
                            .clamp(0.0, 1.0),
                    )
                }
                _ => (0.0, 0.0),
            };
            elements.push(Element {
                id: (elements.len() + 1) as u32,
                role,
                label,
                value,
                enabled,
                selected,
                x,
                y,
            });
            nodes.push(node);
        }
        Ok(Collected { title, nodes, elements })
    }
}

fn find(element_id: u32) -> Result<IUIAutomationElement, AdapterError> {
    let collected = collect()?;
    collected
        .elements
        .iter()
        .position(|e| e.id == element_id)
        .map(|i| collected.nodes[i].clone())
        .ok_or(AdapterError::ElementNotFound(element_id))
}

impl UiaWindowsAdapter {
    fn execute_type_inner(&self, element: &Element, text: &str) -> Result<(), AdapterError> {
        if element.role == Role::PasswordField {
            return Err(AdapterError::HelperFailed("password_forbidden".into()));
        }
        unsafe {
            let node = find(element.id)?;
            if node.CurrentIsPassword().map(|b| b.as_bool()).unwrap_or(false) {
                return Err(AdapterError::HelperFailed("password_forbidden".into()));
            }
            let pattern = node
                .GetCurrentPattern(UIA_ValuePatternId)
                .map_err(err)?
                .cast::<IUIAutomationValuePattern>()
                .map_err(err)?;
            pattern.SetValue(&BSTR::from(text)).map_err(err)
        }
    }
}

impl WindowsAdapter for UiaWindowsAdapter {
    fn execute_type(&self, element: &Element, text: &str) -> Result<(), AdapterError> {
        self.execute_type_inner(element, text)
    }

    fn observe(&self, command: &str, command_locale: &str) -> Result<Observation, AdapterError> {
        let collected = collect()?;
        Ok(Observation {
            command: command.to_string(),
            command_locale: command_locale.to_string(),
            ui_locale: None,
            app: collected.title.clone(),
            window_title: collected.title,
            elements: collected.elements,
            history: Vec::new(),
        })
    }

    fn execute_click(&self, element: &Element) -> Result<(), AdapterError> {
        if element.role == Role::PasswordField {
            return Err(AdapterError::HelperFailed("password_forbidden".into()));
        }
        unsafe {
            let node = find(element.id)?;
            if let Ok(pattern) = node
                .GetCurrentPattern(UIA_InvokePatternId)
                .and_then(|p| p.cast::<IUIAutomationInvokePattern>())
            {
                return pattern.Invoke().map_err(err);
            }
            if let Ok(pattern) = node
                .GetCurrentPattern(UIA_SelectionItemPatternId)
                .and_then(|p| p.cast::<IUIAutomationSelectionItemPattern>())
            {
                return pattern.Select().map_err(err);
            }
            if let Ok(pattern) = node
                .GetCurrentPattern(UIA_LegacyIAccessiblePatternId)
                .and_then(|p| p.cast::<IUIAutomationLegacyIAccessiblePattern>())
            {
                return pattern.DoDefaultAction().map_err(err);
            }
            Err(AdapterError::HelperFailed(
                "element does not support Invoke/Select/DefaultAction".into(),
            ))
        }
    }
}
