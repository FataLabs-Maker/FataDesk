//! FataDesk Windows adapter.
//!
//! The real UI Automation click/type adapter lives in `uia.rs` (Windows
//! target only): foreground-window observation, Invoke/Select/DefaultAction
//! for clicks, ValuePattern for typing, password values are never read.
//! On the Linux VM this code is only cross-compiled; real clicks must be
//! tested on a real Windows PC before being claimed to work.

use fatadesk_core::{Element, Observation, Role};

#[cfg(windows)]
pub mod uia;
#[cfg(windows)]
pub use uia::UiaWindowsAdapter;

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum AdapterError {
    NotImplementedOnThisPlatform,
    WindowNotFound,
    ElementNotFound(u32),
    HelperFailed(String),
}

pub trait WindowsAdapter {
    fn observe(&self, command: &str, command_locale: &str) -> Result<Observation, AdapterError>;
    fn execute_click(&self, element: &Element) -> Result<(), AdapterError>;
}

/// Mapping from UI Automation ControlType names to FataDesk contract roles.
pub fn role_from_uia_control_type(control_type: &str) -> Role {
    match control_type {
        "Button" => Role::Button,
        "Hyperlink" => Role::Link,
        "Edit" => Role::TextField,
        "CheckBox" => Role::Checkbox,
        "RadioButton" => Role::Radio,
        "MenuItem" => Role::MenuItem,
        "TabItem" => Role::Tab,
        "ListItem" => Role::ListItem,
        "Window" => Role::Window,
        _ => Role::Other,
    }
}

pub struct UnavailableWindowsAdapter;

impl WindowsAdapter for UnavailableWindowsAdapter {
    fn observe(&self, _command: &str, _command_locale: &str) -> Result<Observation, AdapterError> {
        Err(AdapterError::NotImplementedOnThisPlatform)
    }

    fn execute_click(&self, _element: &Element) -> Result<(), AdapterError> {
        Err(AdapterError::NotImplementedOnThisPlatform)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn maps_uia_roles() {
        assert_eq!(role_from_uia_control_type("Button"), Role::Button);
        assert_eq!(role_from_uia_control_type("Edit"), Role::TextField);
        assert_eq!(role_from_uia_control_type("Unknown"), Role::Other);
    }
}
