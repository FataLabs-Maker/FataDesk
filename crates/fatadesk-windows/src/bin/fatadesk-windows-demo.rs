//! Windows adapter test demo on a real Windows PC.
//!
//! Usage: fatadesk-windows-demo.exe observe
//!        fatadesk-windows-demo.exe click Simpan
//!        fatadesk-windows-demo.exe type Judul "Halo FataDesk"
//! Dangerous actions must still go through the FataDesk safety guard; this
//! demo is only for developer verification of the adapter.

#[cfg(windows)]
fn main() {
    use fatadesk_windows::{UiaWindowsAdapter, WindowsAdapter};

    let args: Vec<String> = std::env::args().collect();
    let adapter = UiaWindowsAdapter;
    let observation = match adapter.observe("", "id") {
        Ok(obs) => obs,
        Err(e) => {
            eprintln!("observe failed: {e:?}");
            std::process::exit(1);
        }
    };
    match args.get(1).map(String::as_str) {
        Some("click") => {
            let label = args.get(2).map(String::as_str).unwrap_or("");
            let Some(element) = observation.elements.iter().find(|e| e.label == label) else {
                eprintln!("element '{label}' not found");
                std::process::exit(1);
            };
            match adapter.execute_click(element) {
                Ok(()) => println!("click '{label}' sent"),
                Err(e) => {
                    eprintln!("click failed: {e:?}");
                    std::process::exit(1);
                }
            }
        }
        Some("type") => {
            let label = args.get(2).map(String::as_str).unwrap_or("");
            let text = args.get(3).map(String::as_str).unwrap_or("");
            let Some(element) = observation.elements.iter().find(|e| e.label == label) else {
                eprintln!("element '{label}' not found");
                std::process::exit(1);
            };
            match adapter.execute_type(element, text) {
                Ok(()) => println!("ketik ke '{label}' terkirim"),
                Err(e) => {
                    eprintln!("type failed: {e:?}");
                    std::process::exit(1);
                }
            }
        }
        _ => {
            println!("window: {}", observation.window_title);
            for element in &observation.elements {
                println!(
                    "[{}] {:?} '{}' enabled={} selected={}",
                    element.id, element.role, element.label, element.enabled, element.selected
                );
            }
        }
    }
}

#[cfg(not(windows))]
fn main() {
    eprintln!("this demo is Windows-only");
    std::process::exit(1);
}
