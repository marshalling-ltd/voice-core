//! Where saved files live on this machine, and how the private ones are written.

use std::path::{Path, PathBuf};

/// Where the config file of the app whose folder is `folder` lives: `$XDG_CONFIG_HOME` or
/// `~/.config` on Linux, and `~/Library/Application Support` on macOS.
#[must_use]
pub fn path_from(
    folder: &str,
    xdg: Option<&str>,
    home: Option<&str>,
    macos: bool,
) -> Option<PathBuf> {
    let base = if macos {
        PathBuf::from(home?).join("Library/Application Support")
    } else if let Some(xdg) = xdg.filter(|x| !x.is_empty()) {
        PathBuf::from(xdg)
    } else {
        PathBuf::from(home?).join(".config")
    };
    Some(base.join(folder).join("config.toml"))
}

/// The config file path of this app (see [`crate::app`]) on this machine. Other saved files, such
/// as the admin lock's enrolment, sit next to it.
#[must_use]
pub fn config_path() -> Option<PathBuf> {
    path_from(
        crate::app::current().config_folder,
        std::env::var("XDG_CONFIG_HOME").ok().as_deref(),
        std::env::var("HOME").ok().as_deref(),
        cfg!(target_os = "macos"),
    )
}

/// Write `text` to `path` so that only the owner can read it (on systems that have owners).
///
/// # Errors
///
/// Returns an error if the file cannot be opened, restricted or written.
pub fn write_private(path: &Path, text: &str) -> std::io::Result<()> {
    write_private_bytes(path, text.as_bytes())
}

/// Write `bytes` to `path` so that only the owner can read it (on systems that have owners).
///
/// # Errors
///
/// Returns an error if the file cannot be opened, restricted or written.
pub fn write_private_bytes(path: &Path, bytes: &[u8]) -> std::io::Result<()> {
    use std::io::Write;
    let mut options = std::fs::OpenOptions::new();
    // No truncate here: the old contents are cut only after the permissions are tightened.
    options.write(true).create(true).truncate(false);
    #[cfg(unix)]
    std::os::unix::fs::OpenOptionsExt::mode(&mut options, 0o600);
    let mut file = options.open(path)?;
    #[cfg(unix)]
    std::fs::set_permissions(path, std::os::unix::fs::PermissionsExt::from_mode(0o600))?;
    file.set_len(0)?;
    file.write_all(bytes)
}
