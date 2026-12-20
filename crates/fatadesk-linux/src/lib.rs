//! FataDesk Linux adapter.
//!
//! Real click/type via AT-SPI (`tools/linux_atspi_adapter.py`), proven in
//! the VM on a GTK app under headless Xvfb: element observation, typing
//! into a text field, button clicks, password values are never read.
//! A real graphical desktop and Wayland per compositor still must be
//! tested. The Python helper is a temporary bridge; the end goal is a
//! native Rust AT-SPI D-Bus client so the final app does not depend on
//! Python.

use fatadesk_agent::DesktopAdapter;
use fatadesk_core::{Element, Observation, Role};
use std::fmt;
use std::path::PathBuf;
use std::process::Command;

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum AdapterError {
    NotImplementedOnThisPlatform,
    WindowNotFound,
    ElementNotFound(u32),
    HelperFailed(String),
}

pub trait LinuxAdapter {
    fn observe(&self, command: &str, command_locale: &str) -> Result<Observation, AdapterError>;
    fn execute_click(&self, element: &Element) -> Result<(), AdapterError>;
    fn execute_type(&self, element: &Element, text: &str) -> Result<(), AdapterError>;
}

impl fmt::Display for AdapterError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::NotImplementedOnThisPlatform => write!(f, "not implemented on this platform"),
            Self::WindowNotFound => write!(f, "window not found"),
            Self::ElementNotFound(id) => write!(f, "element {id} not found"),
            Self::HelperFailed(message) => write!(f, "AT-SPI helper failed: {message}"),
        }
    }
}

impl std::error::Error for AdapterError {}

/// Mapping from AT-SPI role names to FataDesk contract roles.
pub fn role_from_atspi(role: &str) -> Role {
    match role {
        "push button" | "toggle button" => Role::Button,
        "link" => Role::Link,
        "text" | "entry" => Role::TextField,
        "password text" => Role::PasswordField,
        "check box" => Role::Checkbox,
        "radio button" => Role::Radio,
        "menu item" => Role::MenuItem,
        "page tab" => Role::Tab,
        "list item" => Role::ListItem,
        "frame" | "window" => Role::Window,
        _ => Role::Other,
    }
}

/// Real AT-SPI adapter via the Python helper.
pub struct AtspiLinuxAdapter {
    pub helper: PathBuf,
    pub python: String,
}

impl Default for AtspiLinuxAdapter {
    fn default() -> Self {
        let helper = std::env::var("FATADESK_ATSPI_HELPER")
            .map(PathBuf::from)
            .unwrap_or_else(|_| PathBuf::from("tools/linux_atspi_adapter.py"));
        Self { helper, python: "python3".to_string() }
    }
}

impl AtspiLinuxAdapter {
    fn run(&self, args: &[&str]) -> Result<String, AdapterError> {
        let output = Command::new(&self.python)
            .arg(&self.helper)
            .args(args)
            .output()
            .map_err(|e| AdapterError::HelperFailed(e.to_string()))?;
        if !output.status.success() {
            return Err(AdapterError::HelperFailed(
                String::from_utf8_lossy(&output.stdout).trim().to_string(),
            ));
        }
        Ok(String::from_utf8_lossy(&output.stdout).to_string())
    }

    fn execute_type_inner(&self, element: &Element, text: &str) -> Result<(), AdapterError> {
        if element.role == Role::PasswordField {
            return Err(AdapterError::HelperFailed("password_forbidden".into()));
        }
        let id = element.id.to_string();
        self.run(&["type", "--element-id", &id, "--text", text])?;
        Ok(())
    }
}

impl LinuxAdapter for AtspiLinuxAdapter {
    fn observe(&self, command: &str, command_locale: &str) -> Result<Observation, AdapterError> {
        let stdout = self.run(&["observe", "--command", command, "--locale", command_locale])?;
        serde_json::from_str(&stdout)
            .map_err(|e| AdapterError::HelperFailed(e.to_string()))
    }

    fn execute_type(&self, element: &Element, text: &str) -> Result<(), AdapterError> {
        self.execute_type_inner(element, text)
    }

    fn execute_click(&self, element: &Element) -> Result<(), AdapterError> {
        if element.role == Role::PasswordField {
            return Err(AdapterError::HelperFailed("password_forbidden".into()));
        }
        let id = element.id.to_string();
        self.run(&["click", "--element-id", &id])?;
        Ok(())
    }
}

pub struct UnavailableLinuxAdapter;

impl LinuxAdapter for UnavailableLinuxAdapter {
    fn observe(&self, _command: &str, _command_locale: &str) -> Result<Observation, AdapterError> {
        Err(AdapterError::NotImplementedOnThisPlatform)
    }

    fn execute_click(&self, _element: &Element) -> Result<(), AdapterError> {
        Err(AdapterError::NotImplementedOnThisPlatform)
    }

    fn execute_type(&self, _element: &Element, _text: &str) -> Result<(), AdapterError> {
        Err(AdapterError::NotImplementedOnThisPlatform)
    }
}

/// The agent loop drives this adapter through the shared interface.
impl DesktopAdapter for AtspiLinuxAdapter {
    type Error = AdapterError;

    fn observe(&self, command: &str, command_locale: &str) -> Result<Observation, AdapterError> {
        LinuxAdapter::observe(self, command, command_locale)
    }

    fn execute_click(&self, element: &Element) -> Result<(), AdapterError> {
        LinuxAdapter::execute_click(self, element)
    }

    fn execute_type(&self, element: &Element, text: &str) -> Result<(), AdapterError> {
        LinuxAdapter::execute_type(self, element, text)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn maps_atspi_roles() {
        assert_eq!(role_from_atspi("push button"), Role::Button);
        assert_eq!(role_from_atspi("password text"), Role::PasswordField);
        assert_eq!(role_from_atspi("unknown"), Role::Other);
    }
}
